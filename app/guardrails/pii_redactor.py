"""
PII Detection and Redaction using Microsoft Presidio.
Strips personally identifiable information before messages reach the LLM.
"""

import re
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass
import structlog

try:
    from presidio_analyzer import AnalyzerEngine, RecognizerResult
    from presidio_anonymizer import AnonymizerEngine
    from presidio_anonymizer.entities import OperatorConfig
    PRESIDIO_AVAILABLE = True
except ImportError:
    PRESIDIO_AVAILABLE = False

logger = structlog.get_logger()


@dataclass
class PIIDetectionResult:
    """Result of PII detection."""
    pii_detected: bool
    original_text: str
    redacted_text: str
    detected_entities: List[Dict[str, any]]
    entity_count: int


class PIIRedactor:
    """
    PII detection and redaction service.
    
    Uses Microsoft Presidio for comprehensive PII detection with fallback
    to regex patterns if Presidio is not available.
    """
    
    # Entity types to detect
    DEFAULT_ENTITIES = [
        "PERSON",
        "EMAIL_ADDRESS", 
        "PHONE_NUMBER",
        "CREDIT_CARD",
        "IBAN_CODE",
        "IP_ADDRESS",
        "LOCATION",
        "DATE_TIME",
        "NRP",  # National Registration Number
        "MEDICAL_LICENSE",
        "URL",
    ]
    
    # Fallback regex patterns
    REGEX_PATTERNS = {
        "email": r'\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b',
        "phone": r'(\+?1?[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}',
        "credit_card": r'\b(?:\d{4}[-\s]?){3}\d{4}\b',
        "ssn": r'\b\d{3}[-\s]?\d{2}[-\s]?\d{4}\b',
        "ip_address": r'\b(?:\d{1,3}\.){3}\d{1,3}\b',
    }
    
    def __init__(
        self,
        entities: Optional[List[str]] = None,
        language: str = "en",
        score_threshold: float = 0.5
    ):
        """
        Initialize the PII redactor.
        
        Args:
            entities: List of entity types to detect
            language: Language code for detection
            score_threshold: Minimum confidence score for detection
        """
        self.entities = entities or self.DEFAULT_ENTITIES
        self.language = language
        self.score_threshold = score_threshold
        
        # Initialize Presidio if available
        if PRESIDIO_AVAILABLE:
            self.analyzer = AnalyzerEngine()
            self.anonymizer = AnonymizerEngine()
            logger.info("PII Redactor initialized with Presidio")
        else:
            self.analyzer = None
            self.anonymizer = None
            logger.warning("Presidio not available, using regex fallback")
    
    def detect(self, text: str) -> List[Dict[str, any]]:
        """
        Detect PII entities in text.
        
        Args:
            text: Text to analyze
            
        Returns:
            List of detected entities with type, value, and confidence
        """
        if not text:
            return []
        
        detected_entities = []
        
        if PRESIDIO_AVAILABLE and self.analyzer:
            # Use Presidio for comprehensive detection
            results = self.analyzer.analyze(
                text=text,
                entities=self.entities,
                language=self.language,
                score_threshold=self.score_threshold
            )
            
            for result in results:
                detected_entities.append({
                    "type": result.entity_type,
                    "start": result.start,
                    "end": result.end,
                    "value": text[result.start:result.end],
                    "confidence": result.score,
                    "source": "presidio"
                })
        else:
            # Fallback to regex patterns
            detected_entities = self._detect_with_regex(text)
        
        return detected_entities
    
    def _detect_with_regex(self, text: str) -> List[Dict[str, any]]:
        """Detect PII using regex patterns as fallback."""
        detected = []
        
        for entity_type, pattern in self.REGEX_PATTERNS.items():
            for match in re.finditer(pattern, text, re.IGNORECASE):
                detected.append({
                    "type": entity_type.upper(),
                    "start": match.start(),
                    "end": match.end(),
                    "value": match.group(),
                    "confidence": 0.8,  # Fixed confidence for regex
                    "source": "regex"
                })
        
        return detected
    
    def redact(
        self,
        text: str,
        replacement_strategy: str = "mask"
    ) -> PIIDetectionResult:
        """
        Detect and redact PII from text.
        
        Args:
            text: Text to redact
            replacement_strategy: How to replace PII
                - "mask": Replace with entity type (e.g., <EMAIL_ADDRESS>)
                - "hash": Replace with hash of value
                - "redact": Replace with [REDACTED]
                
        Returns:
            PIIDetectionResult with original and redacted text
        """
        if not text:
            return PIIDetectionResult(
                pii_detected=False,
                original_text=text,
                redacted_text=text,
                detected_entities=[],
                entity_count=0
            )
        
        detected_entities = self.detect(text)
        
        if not detected_entities:
            return PIIDetectionResult(
                pii_detected=False,
                original_text=text,
                redacted_text=text,
                detected_entities=[],
                entity_count=0
            )
        
        # Redact using Presidio if available
        if PRESIDIO_AVAILABLE and self.anonymizer:
            redacted_text = self._redact_with_presidio(text, replacement_strategy)
        else:
            redacted_text = self._redact_with_replacement(text, detected_entities, replacement_strategy)
        
        return PIIDetectionResult(
            pii_detected=True,
            original_text=text,
            redacted_text=redacted_text,
            detected_entities=detected_entities,
            entity_count=len(detected_entities)
        )
    
    def _redact_with_presidio(self, text: str, strategy: str) -> str:
        """Redact using Presidio anonymizer."""
        # Analyze first
        results = self.analyzer.analyze(
            text=text,
            entities=self.entities,
            language=self.language,
            score_threshold=self.score_threshold
        )
        
        if not results:
            return text
        
        # Configure operator based on strategy
        if strategy == "mask":
            operators = {"DEFAULT": OperatorConfig("replace", {"new_value": "<{entity_type}>"})}
        elif strategy == "hash":
            operators = {"DEFAULT": OperatorConfig("hash")}
        else:  # redact
            operators = {"DEFAULT": OperatorConfig("replace", {"new_value": "[REDACTED]"})}
        
        # Anonymize
        result = self.anonymizer.anonymize(
            text=text,
            analyzer_results=results,
            operators=operators
        )
        
        return result.text
    
    def _redact_with_replacement(
        self,
        text: str,
        entities: List[Dict],
        strategy: str
    ) -> str:
        """Redact using simple string replacement (fallback)."""
        # Sort by position descending to replace from end
        sorted_entities = sorted(entities, key=lambda x: x["start"], reverse=True)
        
        redacted = text
        for entity in sorted_entities:
            if strategy == "mask":
                replacement = f"<{entity['type']}>"
            elif strategy == "hash":
                import hashlib
                replacement = hashlib.md5(entity["value"].encode()).hexdigest()[:8]
            else:
                replacement = "[REDACTED]"
            
            redacted = redacted[:entity["start"]] + replacement + redacted[entity["end"]:]
        
        return redacted
    
    def is_safe(self, text: str) -> Tuple[bool, List[str]]:
        """
        Check if text is safe (no PII detected).
        
        Returns:
            Tuple of (is_safe, list of detected entity types)
        """
        entities = self.detect(text)
        entity_types = list(set(e["type"] for e in entities))
        return len(entities) == 0, entity_types


# Singleton instance
_pii_redactor: Optional[PIIRedactor] = None


def get_pii_redactor() -> PIIRedactor:
    """Get or create the singleton PII redactor instance."""
    global _pii_redactor
    if _pii_redactor is None:
        _pii_redactor = PIIRedactor()
    return _pii_redactor
