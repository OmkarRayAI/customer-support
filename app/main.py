"""
FastAPI Application Entry Point.
Production-grade RAG API with health checks, metrics, and comprehensive endpoints.
"""

import time
from contextlib import asynccontextmanager
from datetime import datetime
from typing import Optional
import structlog

from fastapi import FastAPI, HTTPException, Request, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from app.config import settings
from app.models import (
    QueryRequest,
    QueryResponse,
    FeedbackRequest,
    HealthStatus,
    Template
)
from app.agent.orchestrator import get_orchestrator, RAGAgentOrchestrator
from app.retrieval.vector_store import get_vector_store

# Configure structured logging
structlog.configure(
    processors=[
        structlog.stdlib.filter_by_level,
        structlog.stdlib.add_logger_name,
        structlog.stdlib.add_log_level,
        structlog.processors.TimeStamper(fmt="iso"),
        structlog.processors.JSONRenderer()
    ],
    wrapper_class=structlog.stdlib.BoundLogger,
    context_class=dict,
    logger_factory=structlog.stdlib.LoggerFactory(),
)

logger = structlog.get_logger()


# =============================================================================
# Application Lifespan
# =============================================================================

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    # Startup
    logger.info("Starting RAG application", environment=settings.app_env)
    
    # Pre-initialize components
    try:
        get_orchestrator()
        logger.info("Orchestrator initialized")
    except Exception as e:
        logger.error("Failed to initialize orchestrator", error=str(e))
    
    yield
    
    # Shutdown
    logger.info("Shutting down RAG application")
    try:
        vector_store = get_vector_store()
        vector_store.close()
    except Exception:
        pass


# =============================================================================
# Create Application
# =============================================================================

app = FastAPI(
    title="Production RAG API",
    description="Production-grade Retrieval-Augmented Generation API",
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs" if settings.debug else None,
    redoc_url="/redoc" if settings.debug else None,
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure appropriately for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# =============================================================================
# Middleware
# =============================================================================

@app.middleware("http")
async def add_request_id(request: Request, call_next):
    """Add request ID and timing to all requests."""
    import uuid
    request_id = str(uuid.uuid4())
    start_time = time.time()
    
    # Add to request state
    request.state.request_id = request_id
    
    # Process request
    response = await call_next(request)
    
    # Add headers
    process_time = time.time() - start_time
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time"] = str(process_time)
    
    # Log request
    logger.info(
        "Request processed",
        request_id=request_id,
        method=request.method,
        path=request.url.path,
        status_code=response.status_code,
        process_time_ms=process_time * 1000
    )
    
    return response


# =============================================================================
# Dependencies
# =============================================================================

def get_agent() -> RAGAgentOrchestrator:
    """Dependency to get the agent orchestrator."""
    return get_orchestrator()


# =============================================================================
# Endpoints
# =============================================================================

@app.get("/health", response_model=HealthStatus)
async def health_check():
    """
    Health check endpoint.
    Returns status of all components.
    """
    components = {
        "api": True,
        "llm": False,
        "vector_store": False,
        "guardrails": False
    }
    
    # Check LLM
    try:
        from langchain_openai import ChatOpenAI
        llm = ChatOpenAI(model=settings.openai_model, api_key=settings.openai_api_key)
        await llm.ainvoke("test")
        components["llm"] = True
    except Exception:
        pass
    
    # Check vector store
    try:
        vs = get_vector_store()
        components["vector_store"] = vs.client.is_ready()
    except Exception:
        pass
    
    # Check guardrails
    try:
        from app.guardrails import get_guardrails_pipeline
        get_guardrails_pipeline()
        components["guardrails"] = True
    except Exception:
        pass
    
    overall_status = "healthy" if all(components.values()) else "degraded"
    
    return HealthStatus(
        status=overall_status,
        version="1.0.0",
        components=components,
        timestamp=datetime.utcnow()
    )


@app.post("/query", response_model=QueryResponse)
async def process_query(
    request: QueryRequest,
    agent: RAGAgentOrchestrator = Depends(get_agent)
):
    """
    Process a user query through the RAG pipeline.
    
    This is the main endpoint that:
    1. Runs guardrails (PII, topic classification, injection detection)
    2. Retrieves relevant templates and context
    3. Generates a response (template, custom, or no_response)
    
    Returns:
        QueryResponse with the agent's response and metadata
    """
    try:
        response = await agent.process(request)
        return response
    except Exception as e:
        logger.error("Query processing failed", error=str(e))
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/feedback")
async def submit_feedback(feedback: FeedbackRequest):
    """
    Submit feedback on a response.
    Used for continuous evaluation and improvement.
    """
    logger.info(
        "Feedback received",
        response_id=feedback.response_id,
        rating=feedback.rating,
        was_helpful=feedback.was_helpful
    )
    
    # In production, store feedback for analysis
    # feedback_store.save(feedback)
    
    return {"status": "received", "response_id": feedback.response_id}


@app.post("/templates", response_model=dict)
async def add_template(template: Template):
    """
    Add a new response template to the vector store.
    """
    try:
        vector_store = get_vector_store()
        uuid = vector_store.add_document(
            template_id=template.template_id,
            title=template.title,
            content=template.content,
            category=template.category,
            language=template.language,
            tags=template.tags
        )
        
        return {
            "status": "created",
            "template_id": template.template_id,
            "uuid": uuid
        }
    except Exception as e:
        logger.error("Failed to add template", error=str(e))
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/templates/search")
async def search_templates(
    query: str,
    top_k: int = 8,
    language: Optional[str] = "en"
):
    """
    Search for templates matching a query.
    Useful for testing retrieval quality.
    """
    try:
        vector_store = get_vector_store()
        results = vector_store.search(
            query=query,
            top_k=top_k,
            language=language
        )
        
        return {
            "query": query,
            "results": [
                {
                    "id": r.id,
                    "content": r.content,
                    "score": r.score,
                    "metadata": r.metadata
                }
                for r in results
            ]
        }
    except Exception as e:
        logger.error("Template search failed", error=str(e))
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/metrics")
async def get_metrics():
    """
    Get application metrics.
    In production, integrate with Prometheus/Grafana.
    """
    return {
        "app_name": settings.app_name,
        "environment": settings.app_env,
        "timestamp": datetime.utcnow().isoformat(),
        "metrics": {
            "requests_total": "N/A",  # Implement with actual metrics
            "requests_latency_ms": "N/A",
            "template_hits": "N/A",
            "custom_responses": "N/A",
            "no_responses": "N/A"
        }
    }


# =============================================================================
# Error Handlers
# =============================================================================

@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Global exception handler."""
    logger.error(
        "Unhandled exception",
        error=str(exc),
        path=request.url.path
    )
    
    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "detail": str(exc) if settings.debug else "An error occurred"
        }
    )


# =============================================================================
# Run Application
# =============================================================================

if __name__ == "__main__":
    import uvicorn
    
    uvicorn.run(
        "app.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=settings.debug,
        workers=1 if settings.debug else 4
    )
