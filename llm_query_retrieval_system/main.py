import logging
import uvicorn
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from config.config import settings
from app.api.endpoints import router
from app.core.middleware import LoggingMiddleware, RateLimitingMiddleware, setup_cors_middleware

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('app.log')
    ]
)

logger = logging.getLogger(__name__)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager"""
    # Startup
    logger.info("Starting LLM Query-Retrieval System")
    logger.info(f"API Version: {settings.API_V1_STR}")
    logger.info(f"Gemini Model: {settings.GEMINI_MODEL}")
    logger.info(f"Embedding Model: {settings.EMBEDDING_MODEL}")

    # You could add initialization tasks here
    # e.g., warm up models, check external services, etc.

    yield

    # Shutdown
    logger.info("Shutting down LLM Query-Retrieval System")

# Create FastAPI application
app = FastAPI(
    title="LLM-Powered Intelligent Query–Retrieval System",
    description="""
    An intelligent document processing and query-retrieval system powered by Google Gemini LLM.

    **Features:**
    - Process PDF documents from URLs
    - Semantic search with FAISS embeddings
    - Natural language query processing
    - Explainable AI with source citations
    - Real-world applications in insurance, legal, HR, and compliance domains

    **Workflow:**
    1. **Document Input**: Upload PDFs via Blob URLs
    2. **LLM Parser**: Extract structured queries using Google Gemini
    3. **Embedding Search**: FAISS-powered semantic retrieval
    4. **Clause Matching**: Semantic similarity matching
    5. **Logic Evaluation**: AI-powered decision processing
    6. **JSON Output**: Structured responses with rationale
    """,
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify actual origins
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE"],
    allow_headers=["*"],
)

# Add custom middleware
app.add_middleware(LoggingMiddleware)
app.add_middleware(RateLimitingMiddleware, max_requests=100, window_seconds=60)

# Include API routes
app.include_router(router, prefix=settings.API_V1_STR)

# Root endpoint
@app.get("/")
async def root():
    """Root endpoint with basic information"""
    return {
        "message": "LLM-Powered Intelligent Query–Retrieval System",
        "version": "1.0.0",
        "status": "active",
        "docs": "/docs",
        "api_version": settings.API_V1_STR
    }

# Global exception handler
@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Global exception handler"""
    logger.error(f"Unhandled exception: {exc}", exc_info=True)

    return JSONResponse(
        status_code=500,
        content={
            "error": "Internal server error",
            "detail": "An unexpected error occurred",
            "path": str(request.url.path)
        }
    )

# Health check endpoint (public)
@app.get("/ping")
async def ping():
    """Simple ping endpoint for load balancers"""
    return {"status": "pong", "timestamp": "2025-08-01T14:00:00Z"}

if __name__ == "__main__":
    # Run the application
    uvicorn.run(
        "main:app",
        host=settings.HOST,
        port=settings.PORT,
        reload=True,  # Set to False in production
        log_level="info"
    )
