"""Plot eight-GPU fixed-vs-online scenario measurements."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent
SCENARIOS = {
    "steady": "热点不变",
    "persistent": "换了热点就持续",
    "brief": "热点出现 16 步后消失",
}
COLORS = {"fixed": "#657387", "online": "#116c87", "ahead": "#a55230"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--font", required=True)
    a = p.parse_args()
    font_manager.fontManager.addfont(a.font)
    plt.switch_backend("Agg")
    plt.rcParams.update(
        {
            "font.family": font_manager.FontProperties(fname=a.font).get_name(),
            "font.size": 11,
            "axes.unicode_minus": False,
            "figure.facecolor": "#f6f8fb",
            "axes.facecolor": "#f6f8fb",
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )
    data = json.loads((ROOT / "data/eplb8.json").read_text())
    rows = data["rows"]
    fig, axes = plt.subplots(
        3, 1, figsize=(8.6, 8.6), layout="constrained", sharex=True, sharey=True
    )
    for ax, (name, label) in zip(axes, SCENARIOS.items()):
        s = data["summary"][name]
        budgets = np.array([r["cumulative_saved_ms"] for r in s["paired"]]) / 1000
        if name != "steady":
            end = 127 if name == "persistent" else 48
            ax.axvspan(32, end, color="#dbeaf3", alpha=0.82, label="切换后的流量")
        ax.axhline(0, color="#566076", linewidth=1)
        for d in budgets:
            ax.plot(d, color=COLORS["online"], alpha=0.28, linewidth=1)
        ax.plot(
            np.median(budgets, axis=0),
            color=COLORS["online"],
            linewidth=2.1,
            label="三轮中位数",
        )
        for step in s["policy"]["online"]["moves"]:
            if step > 0:
                ax.axvline(step, color=COLORS["ahead"], linestyle=":", alpha=0.73)
        ax.set(title=label, ylabel="累计省下的时间（秒）")
        ax.grid(axis="y", color="#d7dce5", alpha=0.58)
    axes[-1].set(xlabel="执行步（从 0 开始；虚线为跨卡搬权重）", xlim=(0, 127))
    fig.suptitle("八张 H100：动态副本比固定副本省了多少时间？", fontsize=17, weight=600)
    fig.savefig(
        ROOT / "figures/01-payback.png", dpi=180, bbox_inches="tight", pad_inches=0.16
    )
    plt.close(fig)

    fig, axes = plt.subplots(
        2, 1, figsize=(8.6, 5.8), layout="constrained", sharex=True
    )
    for ax, k, ylabel in zip(
        axes, ("ratio", "ms"), ("各层平均负载比", "跑完 48 层的耗时（ms）")
    ):
        for name, label in [
            ("fixed", "固定副本"),
            ("online", "动态副本"),
            ("ahead", "预先换好"),
        ]:
            subset = [
                r for r in rows if r["scenario"] == "persistent" and r["policy"] == name
            ]
            values = np.median(
                [[r[k] for r in subset if r["repeat"] == i] for i in range(3)], axis=0
            )
            ax.plot(values, color=COLORS[name], label=label, lw=1.65)
        ax.axvline(32, color="#555f6b", ls="--", lw=0.9)
        ax.axvline(48, color=COLORS["ahead"], ls=":", lw=1)
        ax.set(ylabel=ylabel)
        if k == "ms":
            ax.set_yscale("log")
        ax.grid(color="#d7dce5", alpha=0.58)
    axes[0].legend(frameon=False, ncols=3)
    axes[-1].set(xlabel="执行步（第 32 步换热点，第 48 步在线重排）", xlim=(0, 127))
    fig.suptitle("热点持续时，换完布局以后每步快多少？", size=17, weight=600)
    fig.savefig(
        ROOT / "figures/02-persistent.png",
        dpi=180,
        bbox_inches="tight",
        pad_inches=0.16,
    )
    plt.close(fig)

    large = json.loads((ROOT / "data/eplb8-large.json").read_text())
    rows = large["rows"]
    stats = large["summary"]["persistent"]
    fig, axes = plt.subplots(
        2, 1, figsize=(8.6, 6.2), layout="constrained", sharex=True
    )
    for name, label in [
        ("fixed", "固定副本"),
        ("online", "动态副本"),
        ("ahead", "预先换好"),
    ]:
        vals = np.median(
            [
                [r["ms"] for r in rows if r["policy"] == name and r["repeat"] == i]
                for i in range(3)
            ],
            axis=0,
        )
        axes[0].plot(vals, color=COLORS[name], label=label, lw=1.4)
    axes[0].set(yscale="log", ylabel="跑完 48 层的耗时（ms）")
    axes[0].legend(frameon=False, ncols=3)
    budget = np.array([r["cumulative_saved_ms"] for r in stats["paired"]]) / 1000
    axes[1].axhline(0, color="#566076", linewidth=1)
    axes[1].plot(budget.T, color=COLORS["online"], alpha=0.24, lw=1)
    axes[1].plot(np.median(budget, axis=0), color=COLORS["online"], lw=2)
    axes[1].set(ylabel="动态版累计省下的时间（秒）", xlabel="执行步（从 0 开始）")
    for ax in axes:
        ax.axvspan(32, 191, color="#dbeaf3", alpha=0.72)
        for step in stats["policy"]["online"]["moves"]:
            ax.axvline(step, color=COLORS["ahead"], ls=":", alpha=0.75)
        ax.grid(axis="y", color="#d7dce5", alpha=0.58)
        ax.set_xlim(0, 191)
    fig.suptitle("每卡 512 个 token：持续热点能不能摊平重排？", fontsize=17, weight=600)
    fig.savefig(
        ROOT / "figures/03-large-batch.png",
        dpi=180,
        bbox_inches="tight",
        pad_inches=0.16,
    )
    plt.close(fig)


if __name__ == "__main__":
    main()
