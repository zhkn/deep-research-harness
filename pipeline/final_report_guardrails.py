"""Guardrail helpers for final report generation.

最终报告生成的结构化发现护栏辅助函数。
"""

import json

def build_structured_findings_guardrails(structured_findings_text: str) -> str:
    """构建结构化发现质量护栏提示，指导最终报告补齐专业性要素。

    Build guardrail hints from structured findings to improve report quality.
    """
    if not structured_findings_text:
        return ""
    try:
        payload = json.loads(structured_findings_text)
    except Exception:
        return ""

    facts = payload.get("facts") or []
    insights = payload.get("insights") or []
    uncertainties = payload.get("uncertainties") or []
    recommendations = payload.get("recommendations") or []
    argument_tree = payload.get("argument_tree") or []

    weak_insights = 0
    missing_counter = 0
    for item in insights:
        if not isinstance(item, dict):
            continue
        strength = str(item.get("evidence_strength", "")).strip().lower()
        if strength in {"", "low"}:
            weak_insights += 1
        counter = str(item.get("counter_evidence", "")).strip()
        if not counter:
            missing_counter += 1

    guardrails = [
        "<Structured Findings Guardrails>",
        f"facts_count={len(facts)}",
        f"insights_count={len(insights)}",
        f"uncertainties_count={len(uncertainties)}",
        f"recommendations_count={len(recommendations)}",
        f"argument_tree_count={len(argument_tree)}",
    ]
    if weak_insights > 0:
        guardrails.append(
            f"- 有 {weak_insights} 条洞察证据强度偏弱，请在正文补充证据与边界。"
        )
    if missing_counter > 0:
        guardrails.append(
            f"- 有 {missing_counter} 条洞察缺少反证/限制，请在风险与不确定性章节补齐。"
        )
    if len(uncertainties) == 0:
        guardrails.append("- 未检测到不确定性条目，需补充争议点、假设与失效条件。")
    if len(recommendations) == 0:
        guardrails.append("- 未检测到建议条目，需补充可执行建议与优先级。")
    if len(argument_tree) == 0:
        guardrails.append("- 未检测到观点树，需显式补充“结论→分论点→证据→反证→置信度”链路。")
    else:
        missing_links = 0
        weak_confidence = 0
        for node in argument_tree:
            if not isinstance(node, dict):
                missing_links += 1
                continue
            insights_ref = node.get("supporting_insights") or []
            facts_ref = node.get("supporting_facts") or []
            if not insights_ref or not facts_ref:
                missing_links += 1
            confidence = node.get("confidence")
            try:
                confidence_value = float(confidence)
            except Exception:
                confidence_value = 0.0
            if confidence_value < 0.6:
                weak_confidence += 1
        if missing_links > 0:
            guardrails.append(
                f"- 观点树中有 {missing_links} 条结论缺少分论点或事实挂载，请补齐可追溯链路。"
            )
        if weak_confidence > 0:
            guardrails.append(
                f"- 观点树中有 {weak_confidence} 条结论置信度偏低（<0.6），需补充证据或降低结论强度。"
            )
    guardrails.append("</Structured Findings Guardrails>")
    return "\n".join(guardrails)
