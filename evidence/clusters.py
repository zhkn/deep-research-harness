"""Cluster helpers for evidence synthesis.

证据综合的聚类辅助函数。
"""

from __future__ import annotations

import re

FAST_COVERAGE_SECTIONS = [
    "现状与关键事实",
    "驱动因素与机制",
    "横向对比与差异",
    "风险与不确定性",
    "业务影响与建议",
]


def build_heuristic_coverage_matrix(clusters: list[dict]) -> dict[str, list[str]]:
    """Assign clusters to default sections using lightweight keyword heuristics."""
    coverage = {section: [] for section in FAST_COVERAGE_SECTIONS}
    if not clusters:
        return coverage

    for index, cluster in enumerate(clusters):
        cluster_id = str(cluster.get("cluster_id", "") or "").strip()
        if not cluster_id:
            continue
        text = " ".join(
            str(cluster.get(key, "") or "").strip()
            for key in ("topic", "conflict_notes")
        ).lower()
        section = FAST_COVERAGE_SECTIONS[0]
        if re.search(r"风险|不确定|争议|缺失|延迟|下滑|risk|uncertain|conflict|delay|loss", text):
            section = "风险与不确定性"
        elif re.search(r"对比|差异|竞争|同业|benchmark|peer|compare|versus|vs", text):
            section = "横向对比与差异"
        elif re.search(r"驱动|原因|机制|推动|because|driver|mechanism|catalyst", text):
            section = "驱动因素与机制"
        elif re.search(r"建议|影响|启示|outlook|impact|implication|recommend", text):
            section = "业务影响与建议"
        elif index < len(FAST_COVERAGE_SECTIONS):
            section = FAST_COVERAGE_SECTIONS[index]
        coverage[section].append(cluster_id)

    return coverage
