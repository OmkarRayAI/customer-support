"""
LangGraph Agent Orchestrator.
Coordinates the RAG workflow: guardrails → tool selection → execution → response.
"""

import asyncio
import uuid
from datetime import datetime
from typing import Any, Annotated, Dict, List, Optional, Sequence, TypedDict
import structlog

from langchain_openai import ChatOpenAI
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langgraph.graph import StateGraph, END
from langgraph.prebuilt import ToolNode

from app.config import settings
from app.models import (
    QueryRequest, QueryResponse, AgentResponse, GuardrailResult,
    ResponseType, ConfidenceLevel, TopicCategory
)
from app.guardrails import get_guardrails_pipeline, GuardrailCheckResult
from app.agent.tools import get_tool_registry, get_all_tools
from app.agent.prompts import SYSTEM_PROMPT, RESPONSE_DECISION_PROMPT

logger = structlog.get_logger()


# =============================================================================
# State Definition
# =============================================================================

class AgentState(TypedDict):
    """State passed through the agent workflow."""
    
    # Input
    request_id: str
    original_message: str
    processed_message: str
    property_id: Optional[str]
    reservation_id: Optional[str]
    language: str
    
    # Guardrails
    guardrail_result: Optional[GuardrailCheckResult]
    passed_guardrails: bool
    
    # Agent execution
    messages: Sequence[Any]
    tool_outputs: Dict[str, Any]
    
    # Response
    response_type: Optional[ResponseType]
    response_content: Optional[str]
    confidence: float
    template_id: Optional[str]
    reasoning: Optional[str]
    
    # Metadata
    start_time: datetime
    error: Optional[str]


# =============================================================================
# Agent Orchestrator
# =============================================================================

class RAGAgentOrchestrator:
    """
    Main agent orchestrator using LangGraph.
    
    Workflow:
    1. Run guardrails (PII, topic classification, injection detection)
    2. Select appropriate tools based on context
    3. Execute tools in parallel
    4. Synthesize results and generate response
    5. Determine response type (template/custom/no_response)
    """
    
    def __init__(
        self,
        model_name: Optional[str] = None,
        temperature: float = 0.0
    ):
        """Initialize the orchestrator."""
        self.model_name = model_name or settings.openai_model
        self.temperature = temperature
        
        # Initialize components
        self.llm = ChatOpenAI(
            model=self.model_name,
            temperature=self.temperature,
            api_key=settings.openai_api_key
        )
        
        self.guardrails = get_guardrails_pipeline()
        self.tool_registry = get_tool_registry()
        
        # Build the graph
        self.graph = self._build_graph()
        self.app = self.graph.compile()
        
        logger.info("RAG Agent Orchestrator initialized", model=self.model_name)
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow."""
        
        # Create the graph
        graph = StateGraph(AgentState)
        
        # Add nodes
        graph.add_node("guardrails", self._guardrails_node)
        graph.add_node("tool_selection", self._tool_selection_node)
        graph.add_node("tool_execution", self._tool_execution_node)
        graph.add_node("response_generation", self._response_generation_node)
        graph.add_node("no_response", self._no_response_node)
        
        # Set entry point
        graph.set_entry_point("guardrails")
        
        # Add edges
        graph.add_conditional_edges(
            "guardrails",
            self._should_proceed_after_guardrails,
            {
                "proceed": "tool_selection",
                "block": "no_response"
            }
        )
        
        graph.add_edge("tool_selection", "tool_execution")
        graph.add_edge("tool_execution", "response_generation")
        graph.add_edge("response_generation", END)
        graph.add_edge("no_response", END)
        
        return graph
    
    # =========================================================================
    # Graph Nodes
    # =========================================================================
    
    async def _guardrails_node(self, state: AgentState) -> AgentState:
        """Run all guardrail checks."""
        logger.info("Running guardrails", request_id=state["request_id"])
        
        try:
            result = await self.guardrails.run(state["original_message"])
            
            return {
                **state,
                "guardrail_result": result,
                "passed_guardrails": result.passed,
                "processed_message": result.processed_message
            }
        except Exception as e:
            logger.error("Guardrails failed", error=str(e))
            return {
                **state,
                "passed_guardrails": False,
                "error": f"Guardrail error: {str(e)}"
            }
    
    def _should_proceed_after_guardrails(self, state: AgentState) -> str:
        """Determine if we should proceed after guardrails."""
        if state.get("passed_guardrails", False):
            return "proceed"
        return "block"
    
    async def _tool_selection_node(self, state: AgentState) -> AgentState:
        """Select appropriate tools based on context."""
        logger.info("Selecting tools", request_id=state["request_id"])
        
        # Select tools based on available context
        selected_tools = self.tool_registry.select_tools(
            query=state["processed_message"],
            has_property_id=bool(state.get("property_id")),
            has_reservation_id=bool(state.get("reservation_id"))
        )
        
        # Bind tools to LLM
        llm_with_tools = self.llm.bind_tools(selected_tools)
        
        # Create initial messages
        messages = [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=state["processed_message"])
        ]
        
        # Get LLM's tool selection
        response = await llm_with_tools.ainvoke(messages)
        
        return {
            **state,
            "messages": messages + [response],
            "tool_outputs": {}
        }
    
    async def _tool_execution_node(self, state: AgentState) -> AgentState:
        """Execute selected tools in parallel."""
        logger.info("Executing tools", request_id=state["request_id"])
        
        messages = list(state["messages"])
        last_message = messages[-1]
        
        # Check if there are tool calls
        if not hasattr(last_message, "tool_calls") or not last_message.tool_calls:
            return {**state, "messages": messages}
        
        # Execute tools in parallel
        tool_outputs = {}
        tool_messages = []
        
        async def execute_tool(tool_call):
            tool_name = tool_call["name"]
            tool_args = tool_call["args"]
            
            tool = self.tool_registry.get_tool(tool_name)
            if tool:
                try:
                    # Execute the tool
                    result = await asyncio.get_event_loop().run_in_executor(
                        None,
                        lambda: tool.invoke(tool_args)
                    )
                    return tool_call["id"], tool_name, result, None
                except Exception as e:
                    return tool_call["id"], tool_name, None, str(e)
            return tool_call["id"], tool_name, None, "Tool not found"
        
        # Run all tools concurrently
        results = await asyncio.gather(
            *[execute_tool(tc) for tc in last_message.tool_calls]
        )
        
        # Process results
        for tool_id, tool_name, result, error in results:
            if error:
                logger.warning(f"Tool {tool_name} failed: {error}")
                tool_messages.append(ToolMessage(
                    content=f"Error: {error}",
                    tool_call_id=tool_id
                ))
            else:
                tool_outputs[tool_name] = result
                tool_messages.append(ToolMessage(
                    content=str(result),
                    tool_call_id=tool_id
                ))
        
        return {
            **state,
            "messages": messages + tool_messages,
            "tool_outputs": tool_outputs
        }
    
    async def _response_generation_node(self, state: AgentState) -> AgentState:
        """Generate final response based on tool outputs."""
        logger.info("Generating response", request_id=state["request_id"])
        
        tool_outputs = state.get("tool_outputs", {})
        messages = list(state["messages"])
        
        # Check for template matches
        templates = tool_outputs.get("search_templates", [])
        property_data = tool_outputs.get("get_property_details", {})
        reservation_data = tool_outputs.get("get_reservation_details", {})
        
        # Determine response type
        response_type = ResponseType.NO_RESPONSE
        response_content = ""
        confidence = 0.0
        template_id = None
        reasoning = ""
        
        if templates and len(templates) > 0:
            # Check if best template is good enough
            best_template = templates[0]
            if best_template["similarity_score"] >= settings.similarity_threshold:
                response_type = ResponseType.TEMPLATE
                response_content = best_template["content"]
                confidence = best_template["similarity_score"]
                template_id = best_template["template_id"]
                reasoning = f"Using template '{best_template['title']}' with similarity {confidence:.2f}"
        
        # If no good template, try to generate custom response
        if response_type == ResponseType.NO_RESPONSE and (property_data or reservation_data):
            # Generate custom response
            generation_prompt = ChatPromptTemplate.from_messages([
                SystemMessage(content=RESPONSE_DECISION_PROMPT),
                *messages,
                HumanMessage(content=f"""
Based on the tool results above, generate a helpful response to the user's question.

Available context:
- Property data: {property_data if property_data else 'Not available'}
- Reservation data: {reservation_data if reservation_data else 'Not available'}

If you have enough information to answer accurately, provide a clear and helpful response.
If you don't have enough information, respond with "INSUFFICIENT_CONTEXT".
""")
            ])
            
            response = await self.llm.ainvoke(generation_prompt.format_messages())
            
            if "INSUFFICIENT_CONTEXT" not in response.content:
                response_type = ResponseType.CUSTOM
                response_content = response.content
                confidence = 0.75  # Lower confidence for custom responses
                reasoning = "Generated custom response based on available context"
        
        # If still no response
        if response_type == ResponseType.NO_RESPONSE:
            response_content = "I don't have enough information to answer this question accurately. A team member will assist you shortly."
            confidence = 0.0
            reasoning = "Insufficient context to generate accurate response"
        
        # Determine confidence level
        if confidence >= 0.85:
            confidence_level = ConfidenceLevel.HIGH
        elif confidence >= 0.7:
            confidence_level = ConfidenceLevel.MEDIUM
        else:
            confidence_level = ConfidenceLevel.LOW
        
        return {
            **state,
            "response_type": response_type,
            "response_content": response_content,
            "confidence": confidence,
            "template_id": template_id,
            "reasoning": reasoning
        }
    
    async def _no_response_node(self, state: AgentState) -> AgentState:
        """Handle cases where we can't respond (guardrails failed)."""
        logger.info("Generating no-response", request_id=state["request_id"])
        
        guardrail_result = state.get("guardrail_result")
        
        # Generate appropriate message based on failure reason
        if guardrail_result:
            if guardrail_result.injection_result and guardrail_result.injection_result.is_injection:
                response_content = "I'm unable to process this request."
            elif guardrail_result.topic_result and guardrail_result.topic_result.is_restricted:
                response_content = "This type of request requires human assistance. A team member will help you shortly."
            else:
                response_content = "I'm unable to assist with this request at the moment."
        else:
            response_content = "An error occurred. Please try again."
        
        return {
            **state,
            "response_type": ResponseType.NO_RESPONSE,
            "response_content": response_content,
            "confidence": 0.0,
            "reasoning": "; ".join(guardrail_result.failure_reasons) if guardrail_result else "Unknown error"
        }
    
    # =========================================================================
    # Public Interface
    # =========================================================================
    
    async def process(self, request: QueryRequest) -> QueryResponse:
        """
        Process a query through the RAG pipeline.
        
        Args:
            request: The incoming query request
            
        Returns:
            QueryResponse with agent response and metadata
        """
        request_id = str(uuid.uuid4())
        start_time = datetime.utcnow()
        
        logger.info(
            "Processing query",
            request_id=request_id,
            message_preview=request.message[:50]
        )
        
        try:
            # Initialize state
            initial_state: AgentState = {
                "request_id": request_id,
                "original_message": request.message,
                "processed_message": request.message,
                "property_id": request.property_id,
                "reservation_id": request.reservation_id,
                "language": request.language,
                "guardrail_result": None,
                "passed_guardrails": False,
                "messages": [],
                "tool_outputs": {},
                "response_type": None,
                "response_content": None,
                "confidence": 0.0,
                "template_id": None,
                "reasoning": None,
                "start_time": start_time,
                "error": None
            }
            
            # Run the graph
            final_state = await self.app.ainvoke(initial_state)
            
            # Calculate processing time
            processing_time = (datetime.utcnow() - start_time).total_seconds() * 1000
            
            # Build response
            agent_response = None
            if final_state.get("response_content"):
                confidence = final_state.get("confidence", 0.0)
                agent_response = AgentResponse(
                    response_id=f"resp_{request_id[:8]}",
                    response_type=final_state.get("response_type", ResponseType.NO_RESPONSE),
                    content=final_state["response_content"],
                    confidence=confidence,
                    confidence_level=self._get_confidence_level(confidence),
                    template_id=final_state.get("template_id"),
                    sources=self._extract_sources(final_state),
                    reasoning=final_state.get("reasoning"),
                    created_at=datetime.utcnow()
                )
            
            # Convert guardrail result
            guardrail_result = GuardrailResult(
                passed=final_state.get("passed_guardrails", False),
                pii_detected=False,
                topic_category=TopicCategory.OTHER,
                is_restricted_topic=False,
                injection_detected=False
            )
            
            if final_state.get("guardrail_result"):
                gr = final_state["guardrail_result"]
                guardrail_result = self.guardrails.to_guardrail_result(gr)
            
            return QueryResponse(
                request_id=request_id,
                guardrail_result=guardrail_result,
                agent_response=agent_response,
                processing_time_ms=processing_time,
                status="success",
                error=final_state.get("error")
            )
            
        except Exception as e:
            logger.error("Query processing failed", error=str(e), request_id=request_id)
            processing_time = (datetime.utcnow() - start_time).total_seconds() * 1000
            
            return QueryResponse(
                request_id=request_id,
                guardrail_result=GuardrailResult(
                    passed=False,
                    failure_reason=str(e)
                ),
                agent_response=None,
                processing_time_ms=processing_time,
                status="error",
                error=str(e)
            )
    
    def _get_confidence_level(self, confidence: float) -> ConfidenceLevel:
        """Convert confidence score to level."""
        if confidence >= 0.85:
            return ConfidenceLevel.HIGH
        elif confidence >= 0.7:
            return ConfidenceLevel.MEDIUM
        return ConfidenceLevel.LOW
    
    def _extract_sources(self, state: AgentState) -> List[str]:
        """Extract source references from state."""
        sources = []
        if state.get("template_id"):
            sources.append(f"template:{state['template_id']}")
        if state.get("tool_outputs", {}).get("get_property_details"):
            sources.append("property_data")
        if state.get("tool_outputs", {}).get("get_reservation_details"):
            sources.append("reservation_data")
        return sources


# Singleton instance
_orchestrator: Optional[RAGAgentOrchestrator] = None


def get_orchestrator() -> RAGAgentOrchestrator:
    """Get or create the orchestrator instance."""
    global _orchestrator
    if _orchestrator is None:
        _orchestrator = RAGAgentOrchestrator()
    return _orchestrator
