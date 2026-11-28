"""Recompute all summaries and plots from the raw per-rank CSV."""

import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path

POLICIES = ["linear", "static", "dynamic"]
COLORS = {"linear": "#64748b", "static": "#2563eb", "dynamic": "#059669"}


def percentile(values, q):
    ordered = sorted(values)
    index = (len(ordered) - 1) * q
    lo = int(index)
    hi = min(lo + 1, len(ordered) - 1)
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (index - lo)


def read_steps(folder):
    env = json.loads((folder / "environment.json").read_text())
    with (folder / "steps.csv").open() as f:
        rows = list(csv.DictReader(f))
    groups = defaultdict(list)
    for row in rows:
        for field in (
            "repeat",
            "step",
            "rank",
            "tokens",
            "migration_bytes",
            "peak_allocated_bytes",
        ):
            row[field] = int(row[field])
        for field in ("expert_ms", "step_ms", "policy_ms", "migration_ms"):
            row[field] = float(row[field])
        groups[(row["scenario"], row["policy"], row["repeat"], row["step"])].append(row)
    steps = []
    for (scenario, policy, repeat, step), ranks in sorted(groups.items()):
        if len(ranks) != env["ranks"] or {r["rank"] for r in ranks} != set(
            range(env["ranks"])
        ):
            raise ValueError("Missing or duplicate rank rows in a step")
        expected = env["args"]["tokens"] * env["ranks"] * env["args"]["topk"]
        if sum(r["tokens"] for r in ranks) != expected:
            raise ValueError("Dispatch counts do not conserve token-expert assignments")
        steps.append(
            dict(
                scenario=scenario,
                policy=policy,
                repeat=repeat,
                step=step,
                phase=ranks[0]["phase"],
                lb=max(r["tokens"] for r in ranks)
                / statistics.mean(r["tokens"] for r in ranks),
                step_ms=max(r["step_ms"] for r in ranks),
                expert_ms=max(r["expert_ms"] for r in ranks),
                migration_ms=max(r["migration_ms"] for r in ranks),
                policy_ms=max(r["policy_ms"] for r in ranks),
                migration_bytes=max(r["migration_bytes"] for r in ranks),
                changed=any(r["changed"] == "True" for r in ranks),
                rank_counts=[
                    r["tokens"] for r in sorted(ranks, key=lambda r: r["rank"])
                ],
                rank_expert_ms=[
                    r["expert_ms"] for r in sorted(ranks, key=lambda r: r["rank"])
                ],
                layout=json.loads(ranks[0]["layout"]),
                logical_counts=json.loads(ranks[0]["logical_counts"]),
                peak_allocated_bytes=max(r["peak_allocated_bytes"] for r in ranks),
            )
        )
    return env, steps


def summarize(env, steps):
    summary = []
    keys = sorted({(s["scenario"], s["policy"]) for s in steps})
    for scenario, policy in keys:
        for phase in ["all"] + (["A", "B"] if scenario == "drift" else []):
            selected = [
                s
                for s in steps
                if s["scenario"] == scenario
                and s["policy"] == policy
                and (phase == "all" or s["phase"] == phase)
            ]
            repeats = sorted({s["repeat"] for s in selected})
            tokens = env["args"]["tokens"] * env["ranks"]
            rates = [
                tokens * len(run) * 1000 / sum(s["step_ms"] for s in run)
                for r in repeats
                if (run := [s for s in selected if s["repeat"] == r])
            ]
            latencies = [s["step_ms"] for s in selected]
            summary.append(
                dict(
                    scenario=scenario,
                    policy=policy,
                    phase=phase,
                    throughput_median=statistics.median(rates),
                    throughput_runs=rates,
                    lb=statistics.mean(s["lb"] for s in selected),
                    step_p50_ms=statistics.median(latencies),
                    step_p95_ms=percentile(latencies, 0.95),
                    step_max_ms=max(latencies),
                    expert_peak_mean_ms=statistics.mean(
                        s["expert_ms"] for s in selected
                    ),
                    migrations=sum(s["changed"] for s in selected),
                    migration_ms=sum(s["migration_ms"] for s in selected),
                    migration_payload_bytes=sum(s["migration_bytes"] for s in selected),
                    peak_allocated_bytes=max(
                        s["peak_allocated_bytes"] for s in selected
                    ),
                )
            )
    return summary


def plots(folder, env, steps, summary):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import PillowWriter

    plt.rcParams.update(
        {
            "font.size": 12,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
        }
    )
    scenarios = sorted({s["scenario"] for s in steps})
    columns = min(2, len(scenarios))
    rows = (len(scenarios) + columns - 1) // columns
    fig, axes = plt.subplots(
        rows, columns, figsize=(6.3 * columns, 4.2 * rows), squeeze=False
    )
    for ax, scenario in zip(axes.flat, scenarios):
        selected = [
            s for s in summary if s["scenario"] == scenario and s["phase"] == "all"
        ]
        for i, policy in enumerate(POLICIES):
            found = next((s for s in selected if s["policy"] == policy), None)
            if found is None:
                continue
            value = found["throughput_median"] / 1000
            ax.bar(i, value, color=COLORS[policy], width=0.62)
            ax.scatter(
                [i] * len(found["throughput_runs"]),
                [v / 1000 for v in found["throughput_runs"]],
                s=22,
                color="#111827",
                zorder=3,
            )
            ax.text(i, value, f"{value:.1f}", ha="center", va="bottom")
        ax.set(
            title=scenario,
            xticks=range(3),
            xticklabels=POLICIES,
            ylabel="MoE input tokens/s (thousands)",
        )
        ax.margins(y=0.22)
    fig.suptitle(
        f"{env['ranks']} ranks · {env['dtype']} · median and each repeated run"
    )
    fig.tight_layout()
    fig.savefig(folder / "throughput.png", dpi=160)
    plt.close(fig)
    if "stationary" in scenarios:
        fig, axes = plt.subplots(2, 3, figsize=(12, 7), sharey="row")
        for col, policy in enumerate(POLICIES):
            selected = [
                s
                for s in steps
                if s["scenario"] == "stationary" and s["policy"] == policy
            ]
            if not selected:
                continue
            for row, (field, label) in enumerate(
                [
                    ("rank_counts", "Assignments/step (mean)"),
                    ("rank_expert_ms", "Expert span ms (median)"),
                ]
            ):
                reducer = statistics.mean if row == 0 else statistics.median
                values = [
                    reducer(s[field][r] for s in selected) for r in range(env["ranks"])
                ]
                ax = axes[row, col]
                ax.bar(range(env["ranks"]), values, color=COLORS[policy], width=0.6)
                ax.set(
                    xticks=range(env["ranks"]),
                    xticklabels=[f"rank {r}" for r in range(env["ranks"])],
                    ylabel=label,
                    title=policy if row == 0 else None,
                )
                for i, value in enumerate(values):
                    ax.text(
                        i,
                        value,
                        f"{value:.2f}" if row else f"{value:,.0f}",
                        ha="center",
                        va="bottom",
                    )
                ax.margins(y=0.22)
        fig.suptitle("Stationary traffic: each rank's counts and measured expert span")
        fig.tight_layout()
        fig.savefig(folder / "ranks.png", dpi=160)
        plt.close(fig)
    for scenario in [s for s in ("stationary", "drift") if s in scenarios]:
        fig, axes = plt.subplots(3, 1, figsize=(11, 9), sharex=True)
        for policy in POLICIES:
            selected = [
                s for s in steps if s["scenario"] == scenario and s["policy"] == policy
            ]
            if not selected:
                continue
            xs = sorted({s["step"] for s in selected})
            for ax, field in zip(axes, ["lb", "expert_ms", "step_ms"]):
                values = [
                    statistics.median(s[field] for s in selected if s["step"] == x)
                    for x in xs
                ]
                ax.plot(xs, values, label=policy, color=COLORS[policy], linewidth=2)
            for s in selected:
                if s["repeat"] == 0 and s["changed"]:
                    axes[2].axvline(
                        s["step"], color=COLORS[policy], alpha=0.35, linestyle=":"
                    )
        if scenario == "drift":
            for ax in axes:
                ax.axvline(
                    env["args"]["steps"] / 2,
                    color="#dc2626",
                    linestyle="--",
                    label="traffic changes" if ax is axes[0] else None,
                )
        for ax, label in zip(
            axes,
            ["Count max/mean", "Slowest rank expert span (ms)", "Full MoE step (ms)"],
        ):
            ax.set_ylabel(label)
            ax.grid(axis="y", alpha=0.15)
        axes[0].legend(loc="upper right")
        axes[0].set_title(
            f"{scenario}: balance, expert span, and full step are different"
        )
        axes[-1].set_xlabel("Execution step (median across repeats)")
        fig.tight_layout()
        fig.savefig(folder / f"{scenario}.png", dpi=150)
        plt.close(fig)
    if "drift" in scenarios:
        selected = [
            s
            for s in steps
            if s["scenario"] == "drift"
            and s["policy"] == "dynamic"
            and s["repeat"] == 0
        ]
        if selected:
            n = env["args"]["steps"]
            frames = sorted(
                {0, n // 2 - 1, n // 2, n - 1}
                | {s["step"] for s in selected if s["changed"]}
            )
            fig, ax = plt.subplots(figsize=(8, 4.6))
            with PillowWriter(fps=0.7).saving(
                fig, folder / "placement.gif", dpi=130
            ) as writer:
                for step in frames:
                    ax.clear()
                    s = next(s for s in selected if s["step"] == step)
                    ax.bar(
                        range(env["ranks"]),
                        s["rank_counts"],
                        color="#059669",
                        width=0.6,
                    )
                    ax.set(
                        ylim=(
                            0,
                            env["args"]["tokens"] * env["ranks"] * env["args"]["topk"],
                        ),
                        xticks=range(env["ranks"]),
                        xticklabels=[
                            f"GPU {r}\nexperts {row}"
                            for r, row in enumerate(s["layout"])
                        ],
                        ylabel="Observed token-expert assignments",
                        title=f"Dynamic placement · step {step} · phase {s['phase']}\n"
                        f"count max/mean={s['lb']:.3f}; "
                        f"migration={s['migration_ms']:.2f} ms",
                    )
                    fig.tight_layout()
                    writer.grab_frame()
            plt.close(fig)


def write_dashboard(folder, env, summary):
    table = "".join(
        f"<tr><td>{s['scenario']}</td><td>{s['policy']}</td><td>{s['phase']}</td>"
        f"<td>{s['lb']:.3f}</td><td>{s['throughput_median']:,.0f}</td>"
        f"<td>{s['step_p95_ms']:.2f}</td><td>{s['step_max_ms']:.2f}</td></tr>"
        for s in summary
    )
    figures = "".join(
        f'<figure><a href="{name}"><img src="{name}" alt="{name}"></a></figure>'
        for name in (
            "throughput.png",
            "ranks.png",
            "stationary.png",
            "drift.png",
            "placement.gif",
        )
        if (folder / name).exists()
    )
    html = f"""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MoE Balance Lab</title>
<style>
body{{margin:0;background:#f8fafc;color:#172033;
font:17px/1.65 system-ui,sans-serif}}
main{{max-width:1150px;margin:auto;padding:48px 24px}}h1{{font-size:44px;margin:8px 0}}
.eyebrow{{color:#059669;font-weight:700}}
p{{max-width:850px}}
figure{{margin:32px 0;background:white}}
img{{display:block;width:100%;height:auto}}
table{{border-collapse:collapse;width:100%;background:white}}
td,th{{padding:12px;text-align:left;border-bottom:1px solid #e2e8f0}}
.scroll{{overflow-x:auto}}
@media(max-width:600px){{
main{{padding:24px 16px}}h1{{font-size:32px}}td,th{{padding:10px}}}}
</style><main><div class="eyebrow">观察 → 静态重排 → 动态恢复</div>
<h1>同一批流量，换一种专家布局</h1>
<p>{env["ranks"]} 个真实执行 rank，{env["dtype"]}。
输入来自合成路由，专家执行真实矩阵乘法。
吞吐计入分发、合并、统计、策略计算和权重迁移，单位为 MoE 层输入 token/s。</p>
<p>图中黑点是每次重复实验，柱高为中位数。max/mean 是接收计数比值，接近 1 表示负载接近。
红虚线表示热点切换，绿色点线表示动态重排。专家执行跨度与整步耗时分开观察。</p>{figures}
<h2>原始数据汇总</h2><div class="scroll"><table><thead><tr><th>场景</th><th>布局</th>
<th>阶段</th>
<th>计数 max/mean</th><th>token/s</th><th>p95 ms</th>
<th>最大 ms</th></tr></thead>
<tbody>{table}</tbody></table></div>
<p><a href="steps.csv">逐 rank 原始 CSV</a> · <a href="summary.json">完整汇总</a> ·
<a href="environment.json">环境与参数</a></p></main></html>"""
    (folder / "report.html").write_text(html)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    a = p.parse_args()
    env, steps = read_steps(a.folder)
    summary = summarize(env, steps)
    (a.folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    (a.folder / "aggregated_steps.json").write_text(json.dumps(steps, indent=2) + "\n")
    plots(a.folder, env, steps, summary)
    write_dashboard(a.folder, env, summary)
    for s in summary:
        if s["phase"] == "all":
            print(
                f"{s['scenario']:12} {s['policy']:7} "
                f"lb={s['lb']:.3f} tokens/s={s['throughput_median']:,.0f} "
                f"p95={s['step_p95_ms']:.2f} ms"
            )


if __name__ == "__main__":
    main()
