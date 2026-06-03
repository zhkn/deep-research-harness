"""Token-budget helpers for final report generation.

最终报告生成的 token 预算辅助函数。
"""

import re
from typing import Optional

def extract_token_limits(
    error_text: str,
) -> tuple[Optional[int], Optional[int], Optional[str]]:
    match = re.search(
        r"input \\((\\d+) tokens\\).*context length \\((\\d+) tokens\\)",
        error_text,
    )
    if match:
        return int(match.group(1)), int(match.group(2)), "context"
    limit_match = re.search(r"limit of (\\d+) tokens", error_text)
    input_match = re.search(r"resulted in (\\d+) tokens", error_text)
    if not limit_match and not input_match:
        return None, None, None
    input_tokens = int(input_match.group(1)) if input_match else None
    limit_tokens = int(limit_match.group(1)) if limit_match else None
    return input_tokens, limit_tokens, "input"


def compute_safety_tokens(token_limit: int) -> int:
    return max(1000, int(token_limit * 0.03))


def compute_prompt_budget(
    input_token_limit: int | None,
    context_token_limit: int | None,
    max_output_tokens: int,
) -> int | None:
    """Compute available prompt budget after reserving output and safety tokens."""
    if input_token_limit:
        safety_tokens = compute_safety_tokens(input_token_limit)
        return max(4000, input_token_limit - safety_tokens)
    if context_token_limit:
        safety_tokens = compute_safety_tokens(context_token_limit)
        return max(
            4000,
            context_token_limit - max_output_tokens - safety_tokens,
        )
    return None
