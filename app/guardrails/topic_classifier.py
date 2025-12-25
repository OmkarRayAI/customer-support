"""
Topic Classification for query routing and guardrails.
Classifies incoming queries to determine handling strategy.
"""

from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
from enum import Enum
import structlog

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

from app.config import settings
from app.models import TopicCategory

logger = structlog.get_logger()


class TopicClassification(BaseModel):
    """Output schema for topic classification."""
    
    primary_topic: str = Field(description="The primary topic category")
    confidence: float = Field(description="Confidence score between 0 and 1")
    is_actionable: bool = Field(description="Whether this requires an action vs just information")
    requires_human: bool = Field(description="Whether this should be escalated to a human")
    reasoning: str = Field(description="Brief explanation of the classification")


@dataclass
class ClassificationResult:
    """Result of topic classification."""
    
    topic: TopicCategory
    confidence: float
    is_restricted: bool
    is_actionable: bool
    requires_human: bool
    reasoning: str
    raw_classification: Dict


# Topic classification prompt
CLASSIFICATION_PROMPT = """You are a topic classifier for a customer service system. Analyze the following message and classify it into one of these categories:

CATEGORIES:
- general_inquiry: General questions about the service
- check_in: Questions about check-in time, process, or requirements
- check_out: Questions about check-out time or process
- parking: Questions about parking availability, cost, or location
- amenities: Questions about facilities, WiFi, pool, gym, etc.
- special_request: Requests for special accommodations (early check-in, room preferences, etc.)
- refund: Requests for refunds or money back (RESTRICTED - requires human)
- legal_dispute: Legal matters or disputes (RESTRICTED - requires human)
- safety_issue: Safety concerns or emergencies (RESTRICTED - requires human)
- complaint: Complaints or negative feedback (RESTRICTED - requires human)
- other: Anything that doesn't fit the above categories

RESTRICTED TOPICS must always be escalated to a human agent.

MESSAGE TO CLASSIFY:
{message}

{format_instructions}
"""


class TopicClassifier:
    """
    Topic classification service using LLM.
    
    Classifies incoming queries into predefined categories to:
    1. Route to appropriate handling logic
    2. Identify restricted topics that require human intervention
    3. Determine if the query is actionable vs informational
    """
    
    # Map string topics to enum
    TOPIC_MAP = {
        "general_inquiry": TopicCategory.GENERAL_INQUIRY,
        "check_in": TopicCategory.CHECK_IN,
        "check_out": TopicCategory.CHECK_OUT,
        "parking": TopicCategory.PARKING,
        "amenities": TopicCategory.AMENITIES,
        "special_request": TopicCategory.SPECIAL_REQUEST,
        "refund": TopicCategory.REFUND,
        "legal_dispute": TopicCategory.LEGAL_DISPUTE,
        "safety_issue": TopicCategory.SAFETY_ISSUE,
        "complaint": TopicCategory.COMPLAINT,
        "other": TopicCategory.OTHER,
    }
    
    # Topics that require human intervention
    RESTRICTED_TOPICS = {
        TopicCategory.REFUND,
        TopicCategory.LEGAL_DISPUTE,
        TopicCategory.SAFETY_ISSUE,
        TopicCategory.COMPLAINT,
    }
    
    def __init__(
        self,
        model_name: Optional[str] = None,
        temperature: float = 0.0,
        restricted_topics: Optional[List[str]] = None
    ):
        """
        Initialize the topic classifier.
        
        Args:
            model_name: LLM model to use
            temperature: Model temperature (0 for deterministic)
            restricted_topics: Override default restricted topics
        """
        self.model_name = model_name or settings.openai_model
        self.temperature = temperature
        
        # Parse restricted topics from settings if not provided
        if restricted_topics:
            self.restricted_topics = {
                self.TOPIC_MAP.get(t, TopicCategory.OTHER) 
                for t in restricted_topics
            }
        else:
            self.restricted_topics = self.RESTRICTED_TOPICS
        
        # Initialize LLM
        self.llm = ChatOpenAI(
            model=self.model_name,
            temperature=self.temperature,
            api_key=settings.openai_api_key
        )
        
        # Setup output parser
        self.parser = PydanticOutputParser(pydantic_object=TopicClassification)
        
        # Create prompt template
        self.prompt = ChatPromptTemplate.from_template(CLASSIFICATION_PROMPT)
        
        # Create chain
        self.chain = self.prompt | self.llm | self.parser
        
        logger.info(
            "Topic classifier initialized",
            model=self.model_name,
            restricted_topics=[t.value for t in self.restricted_topics]
        )
    
    async def classify(self, message: str) -> ClassificationResult:
        """
        Classify a message into a topic category.
        
        Args:
            message: The message to classify
            
        Returns:
            ClassificationResult with topic and metadata
        """
        try:
            # Run classification
            result = await self.chain.ainvoke({
                "message": message,
                "format_instructions": self.parser.get_format_instructions()
            })
            
            # Map to enum
            topic = self.TOPIC_MAP.get(
                result.primary_topic.lower(),
                TopicCategory.OTHER
            )
            
            # Check if restricted
            is_restricted = topic in self.restricted_topics
            
            return ClassificationResult(
                topic=topic,
                confidence=result.confidence,
                is_restricted=is_restricted,
                is_actionable=result.is_actionable,
                requires_human=result.requires_human or is_restricted,
                reasoning=result.reasoning,
                raw_classification=result.model_dump()
            )
            
        except Exception as e:
            logger.error("Topic classification failed", error=str(e))
            # Return safe default
            return ClassificationResult(
                topic=TopicCategory.OTHER,
                confidence=0.0,
                is_restricted=False,
                is_actionable=False,
                requires_human=True,
                reasoning=f"Classification failed: {str(e)}",
                raw_classification={}
            )
    
    def classify_sync(self, message: str) -> ClassificationResult:
        """Synchronous wrapper for classify."""
        import asyncio
        return asyncio.run(self.classify(message))
    
    def is_restricted_topic(self, topic: TopicCategory) -> bool:
        """Check if a topic is restricted."""
        return topic in self.restricted_topics


# Keyword-based fallback classifier (no LLM required)
class KeywordTopicClassifier:
    """
    Fast keyword-based topic classifier.
    Use as a first-pass filter before LLM classification.
    """
    
    KEYWORD_MAP = {
        TopicCategory.CHECK_IN: [
            "check in", "checkin", "check-in", "arrival", "arrive",
            "what time can i", "early arrival"
        ],
        TopicCategory.CHECK_OUT: [
            "check out", "checkout", "check-out", "departure", "leave",
            "late checkout", "leaving"
        ],
        TopicCategory.PARKING: [
            "parking", "park", "car", "vehicle", "garage", "valet"
        ],
        TopicCategory.AMENITIES: [
            "wifi", "wi-fi", "internet", "pool", "gym", "fitness",
            "breakfast", "restaurant", "spa", "laundry"
        ],
        TopicCategory.SPECIAL_REQUEST: [
            "request", "prefer", "preference", "special", "accommodation",
            "early check", "late check", "room type", "upgrade"
        ],
        TopicCategory.REFUND: [
            "refund", "money back", "reimbursement", "cancel", "cancellation"
        ],
        TopicCategory.COMPLAINT: [
            "complaint", "complain", "unhappy", "disappointed", "terrible",
            "worst", "horrible", "unacceptable"
        ],
        TopicCategory.SAFETY_ISSUE: [
            "safety", "emergency", "danger", "unsafe", "fire", "medical",
            "security", "police"
        ],
        TopicCategory.LEGAL_DISPUTE: [
            "lawyer", "legal", "sue", "lawsuit", "attorney", "court"
        ],
    }
    
    def classify(self, message: str) -> Tuple[TopicCategory, float]:
        """
        Classify message using keyword matching.
        
        Returns:
            Tuple of (topic, confidence)
        """
        message_lower = message.lower()
        
        matches = {}
        for topic, keywords in self.KEYWORD_MAP.items():
            match_count = sum(1 for kw in keywords if kw in message_lower)
            if match_count > 0:
                matches[topic] = match_count
        
        if not matches:
            return TopicCategory.GENERAL_INQUIRY, 0.5
        
        # Return topic with most keyword matches
        best_topic = max(matches, key=matches.get)
        confidence = min(0.9, 0.5 + (matches[best_topic] * 0.1))
        
        return best_topic, confidence


# Singleton instances
_topic_classifier: Optional[TopicClassifier] = None
_keyword_classifier: Optional[KeywordTopicClassifier] = None


def get_topic_classifier() -> TopicClassifier:
    """Get or create the topic classifier instance."""
    global _topic_classifier
    if _topic_classifier is None:
        _topic_classifier = TopicClassifier(
            restricted_topics=settings.restricted_topics_list
        )
    return _topic_classifier


def get_keyword_classifier() -> KeywordTopicClassifier:
    """Get or create the keyword classifier instance."""
    global _keyword_classifier
    if _keyword_classifier is None:
        _keyword_classifier = KeywordTopicClassifier()
    return _keyword_classifier
