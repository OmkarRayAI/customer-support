"""
Embedding service with multilingual support.
Supports multiple embedding models with automatic language detection.
"""

from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Union
import numpy as np
import structlog

from app.config import settings

logger = structlog.get_logger()


class BaseEmbedder(ABC):
    """Abstract base class for embedding models."""
    
    @abstractmethod
    def embed(self, texts: Union[str, List[str]]) -> np.ndarray:
        """Generate embeddings for text(s)."""
        pass
    
    @abstractmethod
    def embed_query(self, query: str) -> np.ndarray:
        """Generate embedding for a query (may differ from document embedding)."""
        pass
    
    @property
    @abstractmethod
    def dimension(self) -> int:
        """Return embedding dimension."""
        pass


class SentenceTransformerEmbedder(BaseEmbedder):
    """
    Embedding using sentence-transformers models.
    
    Supported models:
    - minilm: all-MiniLM-L6-v2 (fast, good for English)
    - e5-small: intfloat/e5-small-v2 (better multilingual)
    - bge-small: BAAI/bge-small-en-v1.5 (high quality English)
    """
    
    MODEL_MAP = {
        "minilm": "all-MiniLM-L6-v2",
        "e5-small": "intfloat/e5-small-v2",
        "e5-base": "intfloat/e5-base-v2",
        "bge-small": "BAAI/bge-small-en-v1.5",
        "bge-base": "BAAI/bge-base-en-v1.5",
    }
    
    DIMENSIONS = {
        "minilm": 384,
        "e5-small": 384,
        "e5-base": 768,
        "bge-small": 384,
        "bge-base": 768,
    }
    
    def __init__(self, model_name: str = "minilm"):
        """
        Initialize the embedder.
        
        Args:
            model_name: Short name of the model (minilm, e5-small, bge-small)
        """
        self.model_name = model_name
        self._model = None
        self._dimension = self.DIMENSIONS.get(model_name, 384)
        
        # E5 models require special prefix
        self.is_e5 = model_name.startswith("e5")
        
        logger.info(f"Initialized {model_name} embedder", dimension=self._dimension)
    
    @property
    def model(self):
        """Lazy load the model."""
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            model_path = self.MODEL_MAP.get(self.model_name, self.model_name)
            self._model = SentenceTransformer(model_path)
            logger.info(f"Loaded embedding model: {model_path}")
        return self._model
    
    @property
    def dimension(self) -> int:
        return self._dimension
    
    def _prepare_texts(self, texts: List[str], is_query: bool = False) -> List[str]:
        """Prepare texts for embedding (add prefixes if needed)."""
        if self.is_e5:
            prefix = "query: " if is_query else "passage: "
            return [prefix + t for t in texts]
        return texts
    
    def embed(self, texts: Union[str, List[str]]) -> np.ndarray:
        """Generate embeddings for documents."""
        if isinstance(texts, str):
            texts = [texts]
        
        prepared = self._prepare_texts(texts, is_query=False)
        embeddings = self.model.encode(prepared, convert_to_numpy=True)
        return embeddings
    
    def embed_query(self, query: str) -> np.ndarray:
        """Generate embedding for a query."""
        prepared = self._prepare_texts([query], is_query=True)
        embedding = self.model.encode(prepared, convert_to_numpy=True)
        return embedding[0]


class OpenAIEmbedder(BaseEmbedder):
    """Embedding using OpenAI's embedding models."""
    
    DIMENSIONS = {
        "text-embedding-3-small": 1536,
        "text-embedding-3-large": 3072,
        "text-embedding-ada-002": 1536,
    }
    
    def __init__(self, model_name: str = "text-embedding-3-small"):
        """Initialize OpenAI embedder."""
        from openai import OpenAI
        
        self.model_name = model_name
        self._dimension = self.DIMENSIONS.get(model_name, 1536)
        self.client = OpenAI(api_key=settings.openai_api_key)
        
        logger.info(f"Initialized OpenAI embedder: {model_name}")
    
    @property
    def dimension(self) -> int:
        return self._dimension
    
    def embed(self, texts: Union[str, List[str]]) -> np.ndarray:
        """Generate embeddings for documents."""
        if isinstance(texts, str):
            texts = [texts]
        
        response = self.client.embeddings.create(
            model=self.model_name,
            input=texts
        )
        
        embeddings = [item.embedding for item in response.data]
        return np.array(embeddings)
    
    def embed_query(self, query: str) -> np.ndarray:
        """Generate embedding for a query."""
        return self.embed(query)[0]


class MultilingualEmbedder:
    """
    Embedder that selects the best model based on language.
    
    Strategy:
    - English: Use MiniLM (faster, optimized for English)
    - Other languages: Use E5-small (better multilingual support)
    """
    
    def __init__(self):
        """Initialize with multiple embedding models."""
        self._english_embedder: Optional[BaseEmbedder] = None
        self._multilingual_embedder: Optional[BaseEmbedder] = None
        self._language_detector = None
        
        logger.info("Initialized multilingual embedder")
    
    @property
    def english_embedder(self) -> BaseEmbedder:
        if self._english_embedder is None:
            self._english_embedder = SentenceTransformerEmbedder("minilm")
        return self._english_embedder
    
    @property
    def multilingual_embedder(self) -> BaseEmbedder:
        if self._multilingual_embedder is None:
            self._multilingual_embedder = SentenceTransformerEmbedder("e5-small")
        return self._multilingual_embedder
    
    def detect_language(self, text: str) -> str:
        """Detect the language of text."""
        try:
            # Lazy import
            if self._language_detector is None:
                from langdetect import detect
                self._language_detector = detect
            
            return self._language_detector(text)
        except Exception:
            return "en"  # Default to English
    
    def get_embedder(self, language: Optional[str] = None, text: Optional[str] = None) -> BaseEmbedder:
        """Get the appropriate embedder for the language."""
        if language is None and text is not None:
            language = self.detect_language(text)
        
        if language == "en" or language is None:
            return self.english_embedder
        else:
            return self.multilingual_embedder
    
    def embed(
        self,
        texts: Union[str, List[str]],
        language: Optional[str] = None
    ) -> np.ndarray:
        """Generate embeddings, auto-selecting model based on language."""
        sample_text = texts if isinstance(texts, str) else texts[0]
        embedder = self.get_embedder(language=language, text=sample_text)
        return embedder.embed(texts)
    
    def embed_query(self, query: str, language: Optional[str] = None) -> np.ndarray:
        """Generate query embedding, auto-selecting model."""
        embedder = self.get_embedder(language=language, text=query)
        return embedder.embed_query(query)


class EmbeddingService:
    """
    Main embedding service with caching and batching support.
    """
    
    def __init__(
        self,
        model_type: str = "sentence_transformer",
        model_name: Optional[str] = None,
        enable_cache: bool = True,
        batch_size: int = 32
    ):
        """
        Initialize the embedding service.
        
        Args:
            model_type: Type of embedder (sentence_transformer, openai, multilingual)
            model_name: Specific model name
            enable_cache: Enable embedding cache
            batch_size: Batch size for bulk embedding
        """
        self.model_type = model_type
        self.model_name = model_name or settings.default_embedding_model
        self.batch_size = batch_size
        self.enable_cache = enable_cache
        
        # Initialize embedder
        if model_type == "multilingual":
            self.embedder = MultilingualEmbedder()
        elif model_type == "openai":
            self.embedder = OpenAIEmbedder(self.model_name)
        else:
            self.embedder = SentenceTransformerEmbedder(self.model_name)
        
        # Simple in-memory cache
        self._cache: Dict[str, np.ndarray] = {}
        
        logger.info(
            "Embedding service initialized",
            model_type=model_type,
            model_name=self.model_name
        )
    
    @property
    def dimension(self) -> int:
        """Get embedding dimension."""
        if isinstance(self.embedder, MultilingualEmbedder):
            return self.embedder.english_embedder.dimension
        return self.embedder.dimension
    
    def _cache_key(self, text: str, is_query: bool = False) -> str:
        """Generate cache key for text."""
        import hashlib
        prefix = "q:" if is_query else "d:"
        return prefix + hashlib.md5(text.encode()).hexdigest()
    
    def embed(
        self,
        texts: Union[str, List[str]],
        language: Optional[str] = None
    ) -> np.ndarray:
        """
        Generate embeddings for texts.
        
        Args:
            texts: Single text or list of texts
            language: Optional language hint for multilingual embedder
            
        Returns:
            Numpy array of embeddings
        """
        if isinstance(texts, str):
            texts = [texts]
        
        # Check cache
        if self.enable_cache:
            results = []
            uncached_texts = []
            uncached_indices = []
            
            for i, text in enumerate(texts):
                key = self._cache_key(text)
                if key in self._cache:
                    results.append((i, self._cache[key]))
                else:
                    uncached_texts.append(text)
                    uncached_indices.append(i)
            
            # Embed uncached texts
            if uncached_texts:
                if isinstance(self.embedder, MultilingualEmbedder):
                    new_embeddings = self.embedder.embed(uncached_texts, language=language)
                else:
                    new_embeddings = self.embedder.embed(uncached_texts)
                
                # Cache and collect results
                for idx, text, emb in zip(uncached_indices, uncached_texts, new_embeddings):
                    key = self._cache_key(text)
                    self._cache[key] = emb
                    results.append((idx, emb))
            
            # Sort by original index and return
            results.sort(key=lambda x: x[0])
            return np.array([r[1] for r in results])
        
        # No caching
        if isinstance(self.embedder, MultilingualEmbedder):
            return self.embedder.embed(texts, language=language)
        return self.embedder.embed(texts)
    
    def embed_query(self, query: str, language: Optional[str] = None) -> np.ndarray:
        """
        Generate embedding for a query.
        
        Args:
            query: Query text
            language: Optional language hint
            
        Returns:
            Numpy array of embedding
        """
        if self.enable_cache:
            key = self._cache_key(query, is_query=True)
            if key in self._cache:
                return self._cache[key]
        
        if isinstance(self.embedder, MultilingualEmbedder):
            embedding = self.embedder.embed_query(query, language=language)
        else:
            embedding = self.embedder.embed_query(query)
        
        if self.enable_cache:
            self._cache[key] = embedding
        
        return embedding
    
    def clear_cache(self):
        """Clear the embedding cache."""
        self._cache.clear()
        logger.info("Embedding cache cleared")


# Singleton instance
_embedding_service: Optional[EmbeddingService] = None


def get_embedding_service() -> EmbeddingService:
    """Get or create the embedding service instance."""
    global _embedding_service
    if _embedding_service is None:
        _embedding_service = EmbeddingService(
            model_type="sentence_transformer",
            model_name=settings.default_embedding_model
        )
    return _embedding_service
