import importlib


def test_local_runtime_defaults_fall_back_to_five(monkeypatch):
    monkeypatch.delenv("MAX_RESEARCHER_ITERATIONS", raising=False)
    monkeypatch.delenv("MAX_REACT_TOOL_CALLS", raising=False)

    module = importlib.import_module("core.local_runtime_defaults")
    module = importlib.reload(module)

    assert module.LOCAL_DEFAULT_MAX_RESEARCH_ROUNDS == 5
    assert module.LOCAL_DEFAULT_MAX_REACT_TOOL_CALLS == 5


def test_local_runtime_defaults_allow_env_override(monkeypatch):
    monkeypatch.setenv("MAX_RESEARCHER_ITERATIONS", "4")
    monkeypatch.setenv("MAX_REACT_TOOL_CALLS", "6")

    module = importlib.import_module("core.local_runtime_defaults")
    module = importlib.reload(module)

    assert module.LOCAL_DEFAULT_MAX_RESEARCH_ROUNDS == 4
    assert module.LOCAL_DEFAULT_MAX_REACT_TOOL_CALLS == 6
