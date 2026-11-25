"""用本次证据填模板。这里没有大模型。"""

from __future__ import annotations

BANNER = (
    "本段解释由确定性证据模板填入本次运行的数字与状态生成，不是大模型服务，"
    "没有调用外部 AI 接口，也不能代替人审。"
)


def explain_run(run: dict, screening: dict | None = None) -> str:
    lines = [BANNER, ""]
    task = run.get("task") or "未定"
    lines.append(f"任务类型：{task}。这是你选择的任务，不是工具从方法名称里认定的绝对题型。")
    protocol = run.get("protocol") or {}
    lines.append(f"验证方式：{protocol.get('reason') or '未形成验证'}。")
    if run.get("ranking_uses_test") is False:
        lines.append("候选排序没有使用最终测试。测试若出现，只是对已冻结偏好的一次检查。")
    std_note = "折间标准差不是置信区间；没有做验证时，不会补一个置信区间。"
    lines.append(std_note)
    lines.append("")
    lines.append("规则筛查和实跑排名是两件事。下面先列实跑候选，再列未运行或失败的方法。")
    rankable = [item for item in run.get("candidates") or [] if item.get("rank_eligible")]
    if not rankable:
        lines.append("本次没有可排序的实跑结果。")
    for item in rankable:
        std = item.get("primary_metric_std")
        std_text = "无标准差" if std is None else f"折间标准差 {std:.4g}（不是置信区间）"
        lines.append(
            f"- {item['display_name']}：{item.get('primary_metric_name')} 均值 {item.get('primary_metric_mean')}，{std_text}，"
            f"耗时 {item.get('runtime_sec')} 秒，可解释性定性 {item.get('interpretability')}/5。"
        )
    lines.append("")
    prefs = run.get("preference_cards") or {}
    for key, label in (("performance", "性能优先"), ("speed", "速度优先"), ("interpretability", "可解释性优先")):
        card = prefs.get(key)
        if not card:
            lines.append(f"{label}：没有可推荐的实跑候选。")
        else:
            lines.append(
                f"{label}参考：{card.get('display_name')}。指标 {card.get('metric')}={card.get('mean')}。"
                "这只是该偏好下的相对参考，不是绝对最优。"
            )
    pareto = run.get("pareto") or []
    if pareto:
        lines.append("在性能、耗时和定性可解释性上未被其他实跑候选全面超过的集合：" + "、".join(pareto) + "。")
    else:
        lines.append("本次没有可计算的帕累托非支配集。")
    if run.get("weighted"):
        lines.append("可选加权总分已单独给出。它使用你能看到的权重和本次候选内部的尺度，不是准确率，耗时也随机器变化。")
    failures = [item for item in run.get("candidates") or [] if item.get("status") in {"failed", "not_run"}]
    if failures:
        lines.append("")
        lines.append("未进入实跑名次的候选：")
        for item in failures:
            lines.append(f"- {item.get('display_name')}：{item.get('status')}。{item.get('notes') or ''}")
    if screening:
        lines.append("")
        lines.append(f"方法卡：可进入候选 {len(screening['eligible'])} 个，排除 {len(screening['excluded'])} 个，不作为主方法 {len(screening['not_considered_as_primary'])} 个。")
    for warning in run.get("warnings") or []:
        lines.append("注意：" + warning)
    if run.get("statement"):
        lines.append(run["statement"])
    lines.append("人审状态默认未完成。请对照导出的选型记录、种子、划分和讲义后再写结论。")
    return "\n".join(lines)
