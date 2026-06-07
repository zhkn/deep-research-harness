"""Tests for FastAPI module boundaries."""

from __future__ import annotations

import inspect


def test_api_schemas_are_not_defined_inline_in_startup_module() -> None:
    import main_fastapi
    from api.schemas import ResearchRequest

    source = inspect.getsource(main_fastapi)

    assert ResearchRequest.__module__ == "api.schemas"
    assert "class ResearchRequest" not in source
    assert "class HarnessRunRequest" not in source
    assert "class ProposalRejectRequest" not in source


def test_api_routes_are_registered_from_route_modules() -> None:
    import api.harness_routes
    import api.research_routes
    import api.service_routes
    import api.task_routes
    import main_fastapi

    route_paths = {route.path for route in main_fastapi.app.routes}

    assert api.service_routes.router.prefix == ""
    assert api.research_routes.router.prefix == "/api/v1"
    assert api.harness_routes.router.prefix == "/api/v1/harness"
    assert api.task_routes.router.prefix == "/api/v1/tasks"
    assert "/health" in route_paths
    assert "/" in route_paths
    assert "/studio" in route_paths
    assert "/api/v1/research" in route_paths
    assert "/api/v1/harness/runs" in route_paths
    assert "/api/v1/tasks" in route_paths


def test_startup_module_does_not_inline_service_routes() -> None:
    import main_fastapi

    source = inspect.getsource(main_fastapi)

    assert '@app.get("/health")' not in source
    assert '@app.get("/")' not in source
    assert '@app.get("/studio")' not in source
