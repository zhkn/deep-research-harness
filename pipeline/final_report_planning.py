"""Planning helpers for final report generation.

最终报告生成的规划辅助函数。
"""

def build_report_blueprint() -> str:
    """构建高质量研究报告骨架。

    Build a high-quality report blueprint to improve accuracy, richness and professionalism.
    """
    return """1. Executive Summary（3-5条核心结论，每条附引用与置信度）
2. Scope & Method（研究范围、时间窗口、检索策略、证据覆盖率）
3. Terms & Analytical Framework（关键术语定义、分析框架与评估维度）
4. Key Findings（按主题分节，事实与判断分离；每个结论尽量2条独立来源）
5. Comparative Analysis（关键对象/方案对比，说明维度、权衡与适用边界）
6. Argument Tree（结论→分论点→证据→反证→置信度，展示可追溯推理链）
7. Risks & Uncertainties（冲突证据、反例、证据不足项与影响）
8. Actionable Recommendations（建议、适用条件、优先级、预期收益）
9. References（编号引用，正文引用与参考资料一一对应）"""
