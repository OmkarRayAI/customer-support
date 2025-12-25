"""
Weaviate vector database integration.
Provides semantic search with real-time index updates.
"""

from typing import Any, Dict, List, Optional
from dataclasses import dataclass
import structlog

import weaviate
from weaviate.classes.config import Configure, Property, DataType
from weaviate.classes.query import MetadataQuery

from app.config import settings
from app.retrieval.embeddings import get_embedding_service

logger = structlog.get_logger()


@dataclass
class SearchResult:
    """A single search result."""
    
    id: str
    content: str
    metadata: Dict[str, Any]
    score: float
    rank: int


class WeaviateVectorStore:
    """
    Weaviate vector store for semantic search.
    
    Features:
    - Semantic search with configurable similarity threshold
    - Real-time index updates
    - Hybrid search (BM25 + vector)
    - Multi-tenancy support
    """
    
    # Collection configuration
    DEFAULT_COLLECTION = "Templates"
    
    COLLECTION_SCHEMA = {
        "name": "Templates",
        "description": "Response templates for RAG",
        "properties": [
            {"name": "template_id", "dataType": ["text"]},
            {"name": "title", "dataType": ["text"]},
            {"name": "content", "dataType": ["text"]},
            {"name": "category", "dataType": ["text"]},
            {"name": "language", "dataType": ["text"]},
            {"name": "tags", "dataType": ["text[]"]},
        ]
    }
    
    def __init__(
        self,
        url: Optional[str] = None,
        api_key: Optional[str] = None,
        collection_name: str = DEFAULT_COLLECTION
    ):
        """
        Initialize Weaviate connection.
        
        Args:
            url: Weaviate URL
            api_key: API key for authentication
            collection_name: Name of the collection to use
        """
        self.url = url or settings.weaviate_url
        self.api_key = api_key or settings.weaviate_api_key
        self.collection_name = collection_name
        
        self._client: Optional[weaviate.WeaviateClient] = None
        self._collection = None
        self._embedding_service = None
        
        logger.info(
            "Weaviate store initialized",
            url=self.url,
            collection=collection_name
        )
    
    @property
    def client(self) -> weaviate.WeaviateClient:
        """Get or create Weaviate client."""
        if self._client is None:
            if self.api_key:
                self._client = weaviate.connect_to_wcs(
                    cluster_url=self.url,
                    auth_credentials=weaviate.auth.AuthApiKey(self.api_key)
                )
            else:
                self._client = weaviate.connect_to_local(
                    host=self.url.replace("http://", "").replace("https://", "").split(":")[0],
                    port=int(self.url.split(":")[-1]) if ":" in self.url else 8080
                )
            logger.info("Connected to Weaviate")
        return self._client
    
    @property
    def collection(self):
        """Get or create the collection."""
        if self._collection is None:
            try:
                self._collection = self.client.collections.get(self.collection_name)
            except Exception:
                self._create_collection()
                self._collection = self.client.collections.get(self.collection_name)
        return self._collection
    
    @property
    def embedding_service(self):
        """Get embedding service."""
        if self._embedding_service is None:
            self._embedding_service = get_embedding_service()
        return self._embedding_service
    
    def _create_collection(self):
        """Create the collection if it doesn't exist."""
        try:
            self.client.collections.create(
                name=self.collection_name,
                description="Response templates for RAG",
                vectorizer_config=Configure.Vectorizer.none(),  # We provide our own embeddings
                properties=[
                    Property(name="template_id", data_type=DataType.TEXT),
                    Property(name="title", data_type=DataType.TEXT),
                    Property(name="content", data_type=DataType.TEXT),
                    Property(name="category", data_type=DataType.TEXT),
                    Property(name="language", data_type=DataType.TEXT),
                    Property(name="tags", data_type=DataType.TEXT_ARRAY),
                ]
            )
            logger.info(f"Created collection: {self.collection_name}")
        except Exception as e:
            logger.warning(f"Collection may already exist: {e}")
    
    def add_document(
        self,
        template_id: str,
        title: str,
        content: str,
        category: str,
        language: str = "en",
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None
    ) -> str:
        """
        Add a document to the vector store.
        
        Args:
            template_id: Unique template identifier
            title: Template title
            content: Template content
            category: Template category
            language: Language code
            tags: Optional tags
            metadata: Additional metadata
            
        Returns:
            Document UUID
        """
        # Generate embedding
        embedding = self.embedding_service.embed(content)
        if len(embedding.shape) > 1:
            embedding = embedding[0]
        
        # Prepare properties
        properties = {
            "template_id": template_id,
            "title": title,
            "content": content,
            "category": category,
            "language": language,
            "tags": tags or [],
        }
        
        # Add to collection
        uuid = self.collection.data.insert(
            properties=properties,
            vector=embedding.tolist()
        )
        
        logger.debug(f"Added document: {template_id}", uuid=str(uuid))
        return str(uuid)
    
    def add_documents_batch(
        self,
        documents: List[Dict[str, Any]]
    ) -> List[str]:
        """
        Add multiple documents in batch.
        
        Args:
            documents: List of document dicts with required fields
            
        Returns:
            List of UUIDs
        """
        # Generate embeddings in batch
        contents = [doc["content"] for doc in documents]
        embeddings = self.embedding_service.embed(contents)
        
        uuids = []
        with self.collection.batch.dynamic() as batch:
            for doc, embedding in zip(documents, embeddings):
                properties = {
                    "template_id": doc["template_id"],
                    "title": doc["title"],
                    "content": doc["content"],
                    "category": doc["category"],
                    "language": doc.get("language", "en"),
                    "tags": doc.get("tags", []),
                }
                
                uuid = batch.add_object(
                    properties=properties,
                    vector=embedding.tolist()
                )
                uuids.append(str(uuid))
        
        logger.info(f"Added {len(uuids)} documents in batch")
        return uuids
    
    def search(
        self,
        query: str,
        top_k: int = 8,
        similarity_threshold: float = 0.7,
        language: Optional[str] = None,
        category: Optional[str] = None,
        return_metadata: bool = True
    ) -> List[SearchResult]:
        """
        Semantic search for similar documents.
        
        Args:
            query: Search query
            top_k: Number of results to return
            similarity_threshold: Minimum similarity score
            language: Filter by language
            category: Filter by category
            return_metadata: Include metadata in results
            
        Returns:
            List of SearchResult objects
        """
        # Generate query embedding
        query_embedding = self.embedding_service.embed_query(query, language=language)
        
        # Build query
        results = self.collection.query.near_vector(
            near_vector=query_embedding.tolist(),
            limit=top_k,
            return_metadata=MetadataQuery(distance=True) if return_metadata else None,
            return_properties=["template_id", "title", "content", "category", "language", "tags"]
        )
        
        # Process results
        search_results = []
        for rank, obj in enumerate(results.objects, 1):
            # Convert distance to similarity (Weaviate uses distance, not similarity)
            # For cosine distance: similarity = 1 - distance
            distance = obj.metadata.distance if obj.metadata else 0
            similarity = 1 - distance
            
            if similarity >= similarity_threshold:
                # Apply filters
                if language and obj.properties.get("language") != language:
                    continue
                if category and obj.properties.get("category") != category:
                    continue
                
                search_results.append(SearchResult(
                    id=obj.properties.get("template_id", str(obj.uuid)),
                    content=obj.properties.get("content", ""),
                    metadata={
                        "title": obj.properties.get("title"),
                        "category": obj.properties.get("category"),
                        "language": obj.properties.get("language"),
                        "tags": obj.properties.get("tags", []),
                        "uuid": str(obj.uuid)
                    },
                    score=similarity,
                    rank=rank
                ))
        
        logger.debug(
            f"Search returned {len(search_results)} results",
            query_preview=query[:50]
        )
        return search_results
    
    def hybrid_search(
        self,
        query: str,
        top_k: int = 8,
        alpha: float = 0.5,
        similarity_threshold: float = 0.7
    ) -> List[SearchResult]:
        """
        Hybrid search combining BM25 and vector search.
        
        Args:
            query: Search query
            top_k: Number of results
            alpha: Balance between BM25 (0) and vector (1)
            similarity_threshold: Minimum score
            
        Returns:
            List of SearchResult objects
        """
        # Generate query embedding
        query_embedding = self.embedding_service.embed_query(query)
        
        # Hybrid search
        results = self.collection.query.hybrid(
            query=query,
            vector=query_embedding.tolist(),
            alpha=alpha,
            limit=top_k,
            return_metadata=MetadataQuery(score=True),
            return_properties=["template_id", "title", "content", "category", "language", "tags"]
        )
        
        search_results = []
        for rank, obj in enumerate(results.objects, 1):
            score = obj.metadata.score if obj.metadata else 0
            
            if score >= similarity_threshold:
                search_results.append(SearchResult(
                    id=obj.properties.get("template_id", str(obj.uuid)),
                    content=obj.properties.get("content", ""),
                    metadata={
                        "title": obj.properties.get("title"),
                        "category": obj.properties.get("category"),
                        "language": obj.properties.get("language"),
                        "tags": obj.properties.get("tags", []),
                    },
                    score=score,
                    rank=rank
                ))
        
        return search_results
    
    def update_document(
        self,
        template_id: str,
        content: str,
        **kwargs
    ) -> bool:
        """
        Update an existing document.
        
        Args:
            template_id: Document ID to update
            content: New content
            **kwargs: Other fields to update
            
        Returns:
            True if successful
        """
        # Find the document
        results = self.collection.query.fetch_objects(
            filters=weaviate.classes.query.Filter.by_property("template_id").equal(template_id),
            limit=1
        )
        
        if not results.objects:
            logger.warning(f"Document not found for update: {template_id}")
            return False
        
        uuid = results.objects[0].uuid
        
        # Generate new embedding
        embedding = self.embedding_service.embed(content)
        if len(embedding.shape) > 1:
            embedding = embedding[0]
        
        # Update properties
        properties = {"content": content, **kwargs}
        
        self.collection.data.update(
            uuid=uuid,
            properties=properties,
            vector=embedding.tolist()
        )
        
        logger.debug(f"Updated document: {template_id}")
        return True
    
    def delete_document(self, template_id: str) -> bool:
        """Delete a document by template_id."""
        results = self.collection.query.fetch_objects(
            filters=weaviate.classes.query.Filter.by_property("template_id").equal(template_id),
            limit=1
        )
        
        if not results.objects:
            return False
        
        self.collection.data.delete_by_id(results.objects[0].uuid)
        logger.debug(f"Deleted document: {template_id}")
        return True
    
    def close(self):
        """Close the Weaviate connection."""
        if self._client:
            self._client.close()
            self._client = None
            logger.info("Weaviate connection closed")


# Singleton instance
_vector_store: Optional[WeaviateVectorStore] = None


def get_vector_store() -> WeaviateVectorStore:
    """Get or create the vector store instance."""
    global _vector_store
    if _vector_store is None:
        _vector_store = WeaviateVectorStore()
    return _vector_store
