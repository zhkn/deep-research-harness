import os


def _read_int_env(name: str, default: int) -> int:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    try:
        return int(raw_value)
    except (TypeError, ValueError):
        return default


LOCAL_DEFAULT_MAX_RESEARCH_ROUNDS = _read_int_env(
    "MAX_RESEARCHER_ITERATIONS", 5
)
LOCAL_DEFAULT_MAX_REACT_TOOL_CALLS = _read_int_env(
    "MAX_REACT_TOOL_CALLS", 5
)
