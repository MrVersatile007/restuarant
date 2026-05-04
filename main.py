import logging
import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import router
from pipeline.session import session_manager

from api.ws_routes import ws_router

# ─────────────────────────────────────────
# Logging setup
# ─────────────────────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─────────────────────────────────────────
# Background Tasks
# ─────────────────────────────────────────

async def session_cleanup_task():
    """Periodically clean up expired sessions every 10 minutes."""
    while True:
        await asyncio.sleep(600)
        session_manager.cleanup_expired()


# ─────────────────────────────────────────
# App Lifespan
# ─────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup and shutdown logic."""
    logger.info("Starting Restaurant AI Phone Agent...")

    # Start background cleanup task
    cleanup_task = asyncio.create_task(session_cleanup_task())
    logger.info("Session cleanup task started")

    yield

    # Shutdown
    cleanup_task.cancel()
    logger.info("Restaurant AI Phone Agent shutdown complete")


# ─────────────────────────────────────────
# FastAPI App
# ─────────────────────────────────────────

app = FastAPI(
    title="Restaurant AI Phone Agent",
    description="Multi-restaurant AI voice ordering system with STT → LLM → TTS pipeline",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — allow all origins for now, tighten in production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register routes
app.include_router(router, prefix="/api/v1")
app.include_router(ws_router, prefix="/api/v1")

@app.get("/")
async def root():
    return {
        "service": "Restaurant AI Phone Agent",
        "version": "1.0.0",
        "docs": "/docs",
        "health": "/api/v1/health",
    }