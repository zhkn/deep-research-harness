"""Coverage and source helpers for evidence synthesis.

证据综合的覆盖率和来源辅助函数。
"""

from __future__ import annotations

import re
from urllib.parse import urlparse

from report.citations import infer_public_source_url


def compute_section_coverage_ratio(coverage_matrix: dict[str, list[str]]) -> float:
    """Compute how many declared sections have at least one linked cluster."""
    if not isinstance(coverage_matrix, dict) or not coverage_matrix:
        return 0.0
    covered = sum(
        1
        for cluster_ids in coverage_matrix.values()
        if isinstance(cluster_ids, list) and len(cluster_ids) > 0
    )
    return covered / max(1, len(coverage_matrix))


def compute_fact_source_count(facts: list[dict]) -> int:
    """Count unique normalized fact sources."""
    normalized_sources = {
        normalize_source_url(str(fact.get("source", "") or "").strip())
        for fact in (facts or [])
        if str(fact.get("source", "") or "").strip()
    }
    return len({source for source in normalized_sources if source})


def compute_citation_candidate_count(
    facts: list[dict],
    source_registry: list[dict],
) -> int:
    """Estimate how many unique public sources can act as citations."""
    registry_urls = {
        normalize_source_url(str(item.get("url", "") or "").strip())
        for item in (source_registry or [])
        if str(item.get("url", "") or "").strip()
    }
    fact_urls = {
        normalize_source_url(str(fact.get("source", "") or "").strip())
        for fact in (facts or [])
        if str(fact.get("source", "") or "").strip()
    }
    candidates = {url for url in registry_urls.union(fact_urls) if url}
    return len(candidates)


def normalize_source_url(source: str) -> str:
    return infer_public_source_url(source)


def is_valid_http_url(url: str) -> bool:
    if not url:
        return False
    parsed = urlparse(url)
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


def format_source_link(source: str, registry_map: dict) -> str:
    if not source:
        return ""
    normalized_url = normalize_source_url(source)
    if normalized_url and is_valid_http_url(normalized_url):
        label = registry_map.get(normalized_url)
        if not label:
            label_match = re.search(r"\[([^\]]+)\]\(https?://", source)
            if label_match:
                label = label_match.group(1).strip()
        if not label:
            label = urlparse(normalized_url).netloc or normalized_url
        return f"[{label}]({normalized_url})"
    return source
