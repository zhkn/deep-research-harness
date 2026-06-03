"""FastAPI Service for Deep Research Agent."""

import logging
import os
import sys
from pathlib import Path

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from api.harness_routes import router as harness_router
from api.research_routes import configure_research_runtime, router as research_router
from api.task_routes import router as task_router

load_dotenv()
os.environ["LANGCHAIN_TRACING_V2"] = "false"

from core import compile_graph


def _configure_logger() -> tuple[logging.Logger, str]:
    """配置服务日志 / Configure service logging."""

    log_format = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    log_dir = os.getenv("LOG_DIR", os.path.join(os.path.dirname(__file__), "logs"))

    try:
        os.makedirs(log_dir, exist_ok=True)
    except OSError:
        pass

    logger = logging.getLogger("DeepResearchService")
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if not logger.handlers:
        formatter = logging.Formatter(log_format)
        log_file = os.path.join(log_dir, "deep_research_service.log")
        try:
            file_handler = logging.FileHandler(log_file, encoding="utf-8", mode="a")
            file_handler.setFormatter(formatter)
            logger.addHandler(file_handler)
        except (OSError, FileNotFoundError):
            pass

        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        logger.addHandler(console_handler)

    return logger, log_dir


logger, log_dir = _configure_logger()

app = FastAPI(
    title="Deep Research Background Service",
    description="无状态深度研究代理服务 - Fire-and-Forget模式",
    version="1.0.0",
)

research_app = compile_graph()
configure_research_runtime(research_app, logger, log_dir)
app.include_router(research_router)
app.include_router(harness_router)
app.include_router(task_router)
logger.info("Research graph compiled successfully.")


@app.get("/health")
async def health_check() -> dict[str, str]:
    """健康检查接口 / Health check endpoint."""

    return {"status": "healthy", "service": "deep-research-service"}


@app.get("/")
async def root() -> dict[str, object]:
    """根路径 / Root service index."""

    return {
        "service": "Deep Research Service",
        "version": "1.0.0",
        "endpoints": {
            "submit": "/api/v1/research",
            "health": "/health",
            "studio": "/studio",
        },
    }


studio_dist = Path(__file__).resolve().parent / "frontend" / "dist"
if studio_dist.exists():
    app.mount("/studio/assets", StaticFiles(directory=studio_dist / "assets"), name="studio-assets")


@app.get("/studio")
async def studio_index() -> FileResponse:
    """Serve the built Studio frontend when available."""

    index_path = studio_dist / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="studio frontend has not been built")
    return FileResponse(index_path)


if __name__ == "__main__":
    import uvicorn

    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "5000"))

    logger.info("Starting server on %s:%s", host, port)
    uvicorn.run(app, host=host, port=port, log_level="info")
