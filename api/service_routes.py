"""Service index, health, and Studio routes."""

from pathlib import Path
from typing import Any

from fastapi import APIRouter, FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

router = APIRouter(tags=["service"])
studio_dist = Path(__file__).resolve().parents[1] / "frontend" / "dist"


@router.get("/health")
async def health_check() -> dict[str, str]:
    """健康检查接口 / Health check endpoint."""

    return {"status": "healthy", "service": "deep-research-service"}


@router.get("/")
async def root() -> dict[str, Any]:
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


@router.get("/studio")
async def studio_index() -> FileResponse:
    """Serve the built Studio frontend when available."""

    index_path = studio_dist / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="studio frontend has not been built")
    return FileResponse(index_path)


def mount_studio_assets(app: FastAPI) -> None:
    """Mount Studio static assets when the frontend build exists.

    当前端构建产物存在时挂载 Studio 静态资源。
    """

    if studio_dist.exists():
        app.mount(
            "/studio/assets",
            StaticFiles(directory=studio_dist / "assets"),
            name="studio-assets",
        )
