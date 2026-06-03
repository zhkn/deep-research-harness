"""Researcher topic planning helpers.

研究员主题规划 helper。
"""

from __future__ import annotations


def derive_topic_subquestions(research_topic: str, max_items: int = 5) -> list[str]:
    """Derive executable sub-questions from the research topic.

    从研究主题中提取可执行子问题。
    """
    topic = (research_topic or "").strip()
    if not topic:
        return []

    normalized = topic.replace("；", "。")
    normalized = normalized.replace(";", ".")
    normalized = normalized.replace("？", "。")
    normalized = normalized.replace("?", ".")
    chunks = [chunk.strip(" -\t\n") for chunk in normalized.split("。") if chunk.strip()]

    extracted: list[str] = []
    for chunk in chunks:
        if len(chunk) < 6:
            continue
        extracted.append(chunk)
        if len(extracted) >= max_items:
            break

    return extracted


def build_subquestion_plan(research_topic: str, role: str) -> str:
    """Build a sub-question plan from topic to improve research coverage.

    基于研究主题生成子问题计划，提升覆盖度与专业性。
    """
    topic = (research_topic or "").strip()
    if not topic:
        return ""

    common_dimensions = [
        "定义与范围：核心概念边界、研究对象与时间窗口是什么？",
        "现状与关键事实：目前已知事实、关键数据、主要参与方是什么？",
        "驱动因素：造成当前状态的主要机制、变量和约束是什么？",
        "对比分析：与替代方案/竞品/行业基准相比差异在哪里？",
        "边界与不确定性：有哪些争议、反例、限制条件或证据不足点？",
        "行动建议：在不同前提下应采取什么行动，优先级如何？",
    ]

    focus_line = "综合重点：围绕子任务平衡事实覆盖、机制解释、对比分析、边界说明与可执行结论。"

    topic_subquestions = derive_topic_subquestions(topic)
    lines = [
        "<Subquestion Plan>",
        f"研究主题：{topic}",
        focus_line,
        "请围绕以下子问题进行检索与证据构建：",
    ]
    for idx, dim in enumerate(common_dimensions, start=1):
        lines.append(f"{idx}. {dim}")

    if topic_subquestions:
        lines.append("从用户主题自动提取的子问题（优先执行）：")
        for idx, subq in enumerate(topic_subquestions, start=1):
            lines.append(f"- T{idx}: {subq}")

    lines.append("增强子问题：")
    lines.append("- Q1: 如涉及数据，请补充关键指标、时间范围、样本口径与基准线。")
    lines.append("- Q2: 如涉及机制，请解释关键事件、驱动因素与影响路径。")
    lines.append("- Q3: 如涉及选择或判断，请补充横向对比、适用场景与限制条件。")

    lines.append(
        "要求：每个核心结论尽量有2条独立证据；若不足请明确标注证据缺口与检索范围。"
    )
    lines.append("</Subquestion Plan>")
    return "\n".join(lines)


def build_query_variants_hint(research_topic: str, role: str) -> str:
    """Build query variant hints to improve retrieval recall and diversity.

    生成检索查询变体提示，提升召回覆盖与证据多样性。
    """
    topic = (research_topic or "").strip()
    if not topic:
        return ""

    role_suffix = "兼顾事实、机制、对比、边界和建议词汇"

    return (
        "<Query Variants Hint>\n"
        f"主题：{topic}\n"
        "请至少构造 3 组检索query变体并分别检索：\n"
        "1) 中文主问题 + 关键实体 + 时间范围；\n"
        "2) 英文术语或同义词版本；\n"
        "3) 反向验证查询（加入 争议/风险/失败/limitations 等词）；\n"
        f"角色增强要求：{role_suffix}\n"
        "当检索失败或需要调整策略时可调用 think_tool，总结缺口并缩小下一轮查询。\n"
        "</Query Variants Hint>"
    )
