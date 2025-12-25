"""
Agent tools for the RAG system.
Defines all tools available to the agent for information retrieval.
"""

from typing import Any, Dict, List, Optional
from dataclasses import dataclass
import structlog

from langchain_core.tools import tool, StructuredTool
from langchain_core.pydantic_v1 import BaseModel, Field

from app.config import settings
from app.retrieval.vector_store import get_vector_store, SearchResult
from app.models import Template, TemplateMatch

logger = structlog.get_logger()


# =============================================================================
# Tool Input Schemas
# =============================================================================

class TemplateSearchInput(BaseModel):
    """Input schema for template search tool."""
    
    query: str = Field(description="The search query to find relevant templates")
    top_k: int = Field(default=8, description="Number of templates to retrieve")
    category: Optional[str] = Field(default=None, description="Filter by category")
    language: Optional[str] = Field(default="en", description="Language code")


class PropertyDetailsInput(BaseModel):
    """Input schema for property details tool."""
    
    property_id: str = Field(description="The property ID to look up")
    fields: Optional[List[str]] = Field(
        default=None,
        description="Specific fields to retrieve (e.g., check_in_time, parking)"
    )


class ReservationDetailsInput(BaseModel):
    """Input schema for reservation details tool."""
    
    reservation_id: str = Field(description="The reservation ID to look up")


# =============================================================================
# Tool Functions
# =============================================================================

@tool(args_schema=TemplateSearchInput)
def search_templates(
    query: str,
    top_k: int = 8,
    category: Optional[str] = None,
    language: Optional[str] = "en"
) -> List[Dict[str, Any]]:
    """
    Search for response templates that match the query.
    
    Use this tool to find pre-written response templates that can answer
    the user's question. Templates are preferred over custom responses
    as they maintain consistent tone and style.
    
    Args:
        query: The search query
        top_k: Number of results to return (default 8)
        category: Optional category filter
        language: Language code (default "en")
    
    Returns:
        List of matching templates with scores
    """
    try:
        vector_store = get_vector_store()
        
        results = vector_store.search(
            query=query,
            top_k=top_k,
            similarity_threshold=settings.similarity_threshold,
            language=language,
            category=category
        )
        
        # Convert to serializable format
        templates = []
        for result in results:
            templates.append({
                "template_id": result.id,
                "content": result.content,
                "title": result.metadata.get("title", ""),
                "category": result.metadata.get("category", ""),
                "similarity_score": result.score,
                "rank": result.rank
            })
        
        logger.info(
            "Template search completed",
            query_preview=query[:50],
            num_results=len(templates)
        )
        
        return templates
        
    except Exception as e:
        logger.error("Template search failed", error=str(e))
        return []


@tool(args_schema=PropertyDetailsInput)
def get_property_details(
    property_id: str,
    fields: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Retrieve property details like check-in time, amenities, and policies.
    
    Use this tool when you need specific information about a property
    to answer the user's question accurately.
    
    Args:
        property_id: The property identifier
        fields: Optional list of specific fields to retrieve
    
    Returns:
        Property details dictionary
    """
    # In production, this would call your backend API via GraphQL
    logger.info("Fetching property details", property_id=property_id)
    
    # Mock property data (replace with actual API call)
    mock_property = {
        "property_id": property_id,
        "name": "Sample Hotel",
        "check_in_time": "15:00",
        "check_out_time": "11:00",
        "early_check_in_available": True,
        "late_check_out_available": True,
        "parking": {
            "available": True,
            "type": "on-site",
            "cost": "15 USD per day",
            "reservation_required": False
        },
        "amenities": ["wifi", "pool", "gym", "breakfast", "room_service"],
        "wifi": {"available": True, "free": True, "speed": "high-speed"},
        "pet_policy": "Pets allowed with deposit",
        "cancellation_policy": "Free cancellation up to 24 hours before check-in"
    }
    
    if fields:
        return {k: v for k, v in mock_property.items() if k in fields or k == "property_id"}
    return mock_property


@tool(args_schema=ReservationDetailsInput)
def get_reservation_details(reservation_id: str) -> Dict[str, Any]:
    """
    Retrieve reservation details like dates, room type, and guest information.
    
    Use this tool when you need context about a specific reservation
    to provide accurate and personalized responses.
    
    Args:
        reservation_id: The reservation identifier
    
    Returns:
        Reservation details dictionary
    """
    logger.info("Fetching reservation details", reservation_id=reservation_id)
    
    # Mock reservation data (replace with actual API call)
    return {
        "reservation_id": reservation_id,
        "status": "confirmed",
        "check_in_date": "2024-02-15",
        "check_out_date": "2024-02-18",
        "room_type": "Deluxe King",
        "num_guests": 2,
        "num_rooms": 1,
        "special_requests": ["High floor", "Extra pillows"],
        "total_price": {"amount": 450.00, "currency": "USD"},
        "payment_status": "paid",
        "guest_name": "John Doe"
    }


# =============================================================================
# Tool Registry
# =============================================================================

@dataclass
class ToolInfo:
    """Information about a tool."""
    name: str
    description: str
    tool: StructuredTool
    category: str


class ToolRegistry:
    """Registry of all available tools."""
    
    def __init__(self):
        self.tools: Dict[str, ToolInfo] = {}
        self._register_default_tools()
    
    def _register_default_tools(self):
        self.register("search_templates", "Search for response templates", search_templates, "retrieval")
        self.register("get_property_details", "Get property information", get_property_details, "data")
        self.register("get_reservation_details", "Get reservation information", get_reservation_details, "data")
    
    def register(self, name: str, description: str, tool: StructuredTool, category: str):
        self.tools[name] = ToolInfo(name=name, description=description, tool=tool, category=category)
    
    def get_tool(self, name: str) -> Optional[StructuredTool]:
        info = self.tools.get(name)
        return info.tool if info else None
    
    def get_all_tools(self) -> List[StructuredTool]:
        return [info.tool for info in self.tools.values()]
    
    def select_tools(self, query: str, has_property_id: bool = False, has_reservation_id: bool = False) -> List[StructuredTool]:
        """Select appropriate tools based on query context."""
        selected = [self.get_tool("search_templates")]
        if has_property_id:
            selected.append(self.get_tool("get_property_details"))
        if has_reservation_id:
            selected.append(self.get_tool("get_reservation_details"))
        return [t for t in selected if t is not None]


_tool_registry: Optional[ToolRegistry] = None

def get_tool_registry() -> ToolRegistry:
    global _tool_registry
    if _tool_registry is None:
        _tool_registry = ToolRegistry()
    return _tool_registry

def get_all_tools() -> List[StructuredTool]:
    return get_tool_registry().get_all_tools()
