"""
Guardrails module for input safety and validation.

Provides a unified interface for:
- PII detection and redaction
- Topic classification
- Prompt injection detection
"""

from typing import Optional
from dataclasses import dataclass
import structlog

from app.models import GuardrailResult, TopicCategory
from app.guardrails.pii_redactor import PIIRedactor, get_pii_redactor, PIIDetectionResult
from app.guardrails.topic_classifier import (
    TopicClassifier,
    KeywordTopicClassifier,
    ClassificationResult,
    get_topic_classifier,
    get_keyword_classifier
)
from app.guardrails.injection_detector import (
    PromptInjectionDetector,
    InjectionDetectionResult,
    get_injection_detector
)
from app.config import settings

logger = structlog.get_logger()


@dataclass
class GuardrailCheckResult:
    """Combined result from all guardrail checks."""
    
    passed: bool
    pii_result: Optional[PIIDetectionResult]
    topic_result: Optional[ClassificationResult]
    injection_result: Optional[InjectionDetectionResult]
    processed_message: str
    failure_reasons: list


class GuardrailsPipeline:
    """
    Unified guardrails pipeline that runs all safety checks.
    
    Pipeline order:
    1. PII Redaction (always first to protect sensitive data)
    2. Prompt Injection Detection
    3. Topic Classification
    
    The pipeline can be configured to skip certain checks based on settings.
    """
    
    def __init__(
        self,
        enable_pii: bool = True,
        enable_topic: bool = True,
        enable_injection: bool = True,
        use_keyword_classifier: bool = True
    ):
        """
        Initialize the guardrails pipeline.
        
        Args:
            enable_pii: Enable PII redaction
            enable_topic: Enable topic classification
            enable_injection: Enable injection detection
            use_keyword_classifier: Use fast keyword classifier before LLM
        """
        self.enable_pii = enable_pii and settings.enable_pii_redaction
        self.enable_topic = enable_topic and settings.enable_topic_classification
        self.enable_injection = enable_injection and settings.enable_injection_detection
        self.use_keyword_classifier = use_keyword_classifier
        
        # Initialize components lazily
        self._pii_redactor: Optional[PIIRedactor] = None
        self._topic_classifier: Optional[TopicClassifier] = None
        self._keyword_classifier: Optional[KeywordTopicClassifier] = None
        self._injection_detector: Optional[PromptInjectionDetector] = None
        
        logger.info(
            "Guardrails pipeline initialized",
            pii=self.enable_pii,
            topic=self.enable_topic,
            injection=self.enable_injection
        )
    
    @property
    def pii_redactor(self) -> PIIRedactor:
        if self._pii_redactor is None:
            self._pii_redactor = get_pii_redactor()
        return self._pii_redactor
    
    @property
    def topic_classifier(self) -> TopicClassifier:
        if self._topic_classifier is None:
            self._topic_classifier = get_topic_classifier()
        return self._topic_classifier
    
    @property
    def keyword_classifier(self) -> KeywordTopicClassifier:
        if self._keyword_classifier is None:
            self._keyword_classifier = get_keyword_classifier()
        return self._keyword_classifier
    
    @property
    def injection_detector(self) -> PromptInjectionDetector:
        if self._injection_detector is None:
            self._injection_detector = get_injection_detector()
        return self._injection_detector
    
    async def run(self, message: str) -> GuardrailCheckResult:
        """
        Run all guardrail checks on a message.
        
        Args:
            message: The user message to check
            
        Returns:
            GuardrailCheckResult with all check results
        """
        failure_reasons = []
        processed_message = message
        
        pii_result = None
        topic_result = None
        injection_result = None
        
        # Step 1: PII Redaction
        if self.enable_pii:
            pii_result = self.pii_redactor.redact(message)
            processed_message = pii_result.redacted_text
            
            if pii_result.pii_detected:
                logger.info(
                    "PII detected and redacted",
                    entity_count=pii_result.entity_count
                )
        
        # Step 2: Prompt Injection Detection
        if self.enable_injection:
            injection_result = await self.injection_detector.detect(processed_message)
            
            if injection_result.is_injection:
                failure_reasons.append(
                    f"Prompt injection detected: {injection_result.injection_type}"
                )
                logger.warning(
                    "Prompt injection detected",
                    injection_type=injection_result.injection_type,
                    confidence=injection_result.confidence
                )
        
        # Step 3: Topic Classification
        if self.enable_topic:
            # Quick keyword check first
            if self.use_keyword_classifier:
                quick_topic, quick_confidence = self.keyword_classifier.classify(processed_message)
                
                # If high confidence restricted topic, no need for LLM
                if quick_topic in self.topic_classifier.restricted_topics and quick_confidence > 0.8:
                    topic_result = ClassificationResult(
                        topic=quick_topic,
                        confidence=quick_confidence,
                        is_restricted=True,
                        is_actionable=True,
                        requires_human=True,
                        reasoning="Keyword classifier detected restricted topic",
                        raw_classification={}
                    )
                else:
                    # Full LLM classification
                    topic_result = await self.topic_classifier.classify(processed_message)
            else:
                topic_result = await self.topic_classifier.classify(processed_message)
            
            if topic_result.is_restricted:
                failure_reasons.append(
                    f"Restricted topic detected: {topic_result.topic.value}"
                )
                logger.info(
                    "Restricted topic detected",
                    topic=topic_result.topic.value,
                    requires_human=topic_result.requires_human
                )
        
        # Determine overall pass/fail
        passed = len(failure_reasons) == 0
        
        return GuardrailCheckResult(
            passed=passed,
            pii_result=pii_result,
            topic_result=topic_result,
            injection_result=injection_result,
            processed_message=processed_message,
            failure_reasons=failure_reasons
        )
    
    def run_sync(self, message: str) -> GuardrailCheckResult:
        """Synchronous wrapper for run."""
        import asyncio
        return asyncio.run(self.run(message))
    
    def to_guardrail_result(self, check_result: GuardrailCheckResult) -> GuardrailResult:
        """Convert internal result to API response model."""
        return GuardrailResult(
            passed=check_result.passed,
            pii_detected=check_result.pii_result.pii_detected if check_result.pii_result else False,
            pii_redacted_message=check_result.processed_message if check_result.pii_result and check_result.pii_result.pii_detected else None,
            topic_category=check_result.topic_result.topic if check_result.topic_result else TopicCategory.OTHER,
            is_restricted_topic=check_result.topic_result.is_restricted if check_result.topic_result else False,
            injection_detected=check_result.injection_result.is_injection if check_result.injection_result else False,
            failure_reason="; ".join(check_result.failure_reasons) if check_result.failure_reasons else None
        )


# Singleton instance
_guardrails_pipeline: Optional[GuardrailsPipeline] = None


def get_guardrails_pipeline() -> GuardrailsPipeline:
    """Get or create the guardrails pipeline instance."""
    global _guardrails_pipeline
    if _guardrails_pipeline is None:
        _guardrails_pipeline = GuardrailsPipeline()
    return _guardrails_pipeline


__all__ = [
    "GuardrailsPipeline",
    "GuardrailCheckResult",
    "get_guardrails_pipeline",
    "PIIRedactor",
    "TopicClassifier",
    "PromptInjectionDetector",
]
