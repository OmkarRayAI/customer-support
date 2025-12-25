"""
Configuration management for Production RAG Application.
Uses pydantic-settings for type-safe configuration with environment variables.
"""

from functools import lru_cache
from typing import List, Optional
from pydantic_settings import BaseSettings, SettingsConfigDict
from pydantic import Field


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""
    
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
    )
    
    # ==========================================================================
    # LLM Configuration
    # ==========================================================================
    openai_api_key: str = Field(..., description="OpenAI API key")
    openai_model: str = Field(default="gpt-4o-mini", description="OpenAI model for generation")
    openai_embedding_model: str = Field(default="text-embedding-3-small", description="OpenAI embedding model")
    
    # ==========================================================================
    # Vector Database
    # ==========================================================================
    weaviate_url: str = Field(default="http://localhost:8080", description="Weaviate URL")
    weaviate_api_key: Optional[str] = Field(default=None, description="Weaviate API key")
    
    # ==========================================================================
    # Embedding Configuration
    # ==========================================================================
    default_embedding_model: str = Field(default="minilm", description="Default embedding model")
    embedding_dimension: int = Field(default=384, description="Embedding dimension")
    
    # ==========================================================================
    # Retrieval Configuration
    # ==========================================================================
    retrieval_top_k: int = Field(default=8, description="Number of results to retrieve")
    similarity_threshold: float = Field(default=0.7, description="Minimum similarity score")
    
    # ==========================================================================
    # Guardrails Configuration
    # ==========================================================================
    enable_pii_redaction: bool = Field(default=True, description="Enable PII redaction")
    enable_topic_classification: bool = Field(default=True, description="Enable topic classification")
    enable_injection_detection: bool = Field(default=True, description="Enable injection detection")
    restricted_topics: str = Field(
        default="refund,legal_dispute,safety_issue,complaint",
        description="Comma-separated restricted topics"
    )
    
    @property
    def restricted_topics_list(self) -> List[str]:
        """Parse restricted topics into a list."""
        return [t.strip() for t in self.restricted_topics.split(",")]
    
    # ==========================================================================
    # Kafka Configuration
    # ==========================================================================
    kafka_bootstrap_servers: str = Field(default="localhost:9092", description="Kafka servers")
    kafka_template_topic: str = Field(default="template-updates", description="Template updates topic")
    kafka_consumer_group: str = Field(default="rag-agent", description="Consumer group")
    
    # ==========================================================================
    # Redis Configuration
    # ==========================================================================
    redis_url: str = Field(default="redis://localhost:6379/0", description="Redis URL")
    cache_ttl_seconds: int = Field(default=3600, description="Cache TTL in seconds")
    
    # ==========================================================================
    # Observability
    # ==========================================================================
    arize_api_key: Optional[str] = Field(default=None, description="Arize API key")
    arize_space_key: Optional[str] = Field(default=None, description="Arize space key")
    enable_tracing: bool = Field(default=True, description="Enable tracing")
    log_level: str = Field(default="INFO", description="Log level")
    
    # ==========================================================================
    # Application Settings
    # ==========================================================================
    app_name: str = Field(default="production-rag", description="Application name")
    app_env: str = Field(default="development", description="Environment")
    debug: bool = Field(default=False, description="Debug mode")
    api_host: str = Field(default="0.0.0.0", description="API host")
    api_port: int = Field(default=8000, description="API port")
    
    # Human-in-the-loop settings
    default_response_mode: str = Field(default="suggest", description="Response mode: suggest or auto")
    confidence_threshold: float = Field(default=0.85, description="Confidence threshold for auto-response")


@lru_cache()
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()


# Convenience export
settings = get_settings()
