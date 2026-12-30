"""Markdown comparison report generation with 95% Wilson intervals and failure breakdowns."""

from __future__ import annotations

from collections.abc import Sequence

from agentsphere.eval.grader import MetricsSummary, summarize_runs
from agentsphere.models import Run


def format_pass_rate(summary: MetricsSummary) -> str:
    """Format pass rate alongside trial counts and 95% Wilson confidence interval."""
    if summary.valid_trials == 0:
        return "N/A (0/0)"
    pct = summary.pass_rate * 100.0
    lo = summary.wilson_low * 100.0
    hi = summary.wilson_high * 100.0
    return (
        f"{pct:.1f}% ({summary.passes}/{summary.valid_trials}, 95% Wilson [{lo:.1f}%, {hi:.1f}%])"
    )


def _format_cost(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"${value:.6f}"


def _format_reasons(reasons: dict[str, int]) -> str:
    if not reasons:
        return "none"
    return ", ".join(f"{k}: {v}" for k, v in reasons.items())


def render_comparison_markdown(
    config_a: str,
    runs_a: Sequence[Run],
    config_b: str,
    runs_b: Sequence[Run],
) -> str:
    """Render a side-by-side Markdown comparison report for two agent configurations."""
    sum_a = summarize_runs(runs_a)
    sum_b = summarize_runs(runs_b)

    lines: list[str] = [
        f"# Comparison: `{config_a}` vs `{config_b}`",
        "",
        "## Overall Summary",
        "",
        f"| Metric | `{config_a}` | `{config_b}` |",
        "| --- | --- | --- |",
        f"| Pass rate (95% Wilson CI) | {format_pass_rate(sum_a)} | {format_pass_rate(sum_b)} |",
        (
            f"| Valid trials / Total runs | {sum_a.valid_trials} / {sum_a.total_runs} "
            f"| {sum_b.valid_trials} / {sum_b.total_runs} |"
        ),
        f"| Infra errors (excluded) | {sum_a.infra_errors} | {sum_b.infra_errors} |",
        f"| Median duration (s) | {sum_a.median_duration_s:.2f} | {sum_b.median_duration_s:.2f} |",
        f"| p95 duration (s) | {sum_a.p95_duration_s:.2f} | {sum_b.p95_duration_s:.2f} |",
        f"| Mean steps | {sum_a.mean_steps:.2f} | {sum_b.mean_steps:.2f} |",
        (
            f"| Mean tokens (in / out) | {sum_a.mean_input_tokens:.0f} / "
            f"{sum_a.mean_output_tokens:.0f} | {sum_b.mean_input_tokens:.0f} / "
            f"{sum_b.mean_output_tokens:.0f} |"
        ),
        (
            f"| Total cost (USD) | {_format_cost(sum_a.total_cost_usd)} "
            f"| {_format_cost(sum_b.total_cost_usd)} |"
        ),
        (
            f"| Cost per passed task | {_format_cost(sum_a.cost_per_passed_task)} "
            f"| {_format_cost(sum_b.cost_per_passed_task)} |"
        ),
        (
            f"| Failure reasons | {_format_reasons(sum_a.failure_reasons)} "
            f"| {_format_reasons(sum_b.failure_reasons)} |"
        ),
    ]

    task_ids = sorted({r.task_id for r in runs_a} | {r.task_id for r in runs_b})
    if task_ids:
        lines.extend(
            [
                "",
                "## Per-Task Breakdown",
                "",
                f"| Task | `{config_a}` | `{config_b}` |",
                "| --- | --- | --- |",
            ]
        )
        low_trial_warning = False
        for task_id in task_ids:
            ta = summarize_runs([r for r in runs_a if r.task_id == task_id])
            tb = summarize_runs([r for r in runs_b if r.task_id == task_id])
            if (0 < ta.valid_trials < 5) or (0 < tb.valid_trials < 5):
                low_trial_warning = True
            lines.append(f"| `{task_id}` | {format_pass_rate(ta)} | {format_pass_rate(tb)} |")

        if low_trial_warning:
            lines.extend(
                [
                    "",
                    "> Note: At least one task has fewer than 5 valid trials; "
                    "interpret pass-rate differences cautiously.",
                ]
            )

    return "\n".join(lines) + "\n"
