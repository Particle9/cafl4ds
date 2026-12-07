"""Generate class-blocked RL learning curves and within-episode step-trajectory comparison plots."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes

ARTIFACTS = Path("docs/experiments/phase7/artifacts")
OUT_DIR = ARTIFACTS / "P7.2.1"
TRACES_JSON = OUT_DIR / "class_blocked_val_traces.json"

C_STATIC_OPT = "#334155"  # slate-700: w=0.4
C_STATIC_LOW = "#64748B"  # slate-500: w=0.1
C_STATIC_HI = "#DC2626"  # red-600: w=1.0 (overshoots)
C_UNIF = "#D97706"  # amber-600: uniform
C_P720 = "#0F766E"  # teal-700: P7.2.0 SAC (min_alpha=0.05)
C_P721 = "#7C3AED"  # violet-600: P7.2.1 SAC (min_alpha=0.003)
C_BG_GRID = "#CBD5E1"


def _apply_style() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "axes.edgecolor": "#94A3B8",
            "axes.linewidth": 0.9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": C_BG_GRID,
            "grid.linestyle": "--",
            "grid.linewidth": 0.6,
            "grid.alpha": 0.55,
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.titlesize": 11.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.2,
            "legend.frameon": True,
            "legend.framealpha": 0.94,
            "legend.edgecolor": "#E2E8F0",
        }
    )


def _reg_train_rolling(d: dict[str, Any], reg: str, win: int = 5) -> tuple[np.ndarray, np.ndarray]:
    pts = [(e["episode"], e["reward"]) for e in d["sac"]["episodes"] if e["regime"] == reg]
    xs = np.array([p[0] for p in pts], dtype=float)
    ys = np.array([p[1] for p in pts], dtype=float)
    kern = np.ones(win) / win
    return xs[win - 1 :], np.convolve(ys, kern, mode="valid")


def _reg_eval_s1(d: dict[str, Any], reg: str) -> tuple[list[int], list[float]]:
    eps, rs = [], []
    for ev in d["sac"]["evals"]:
        r_s1 = [r["total_reward"] for r in ev["runs"] if r["regime"] == reg and r["seed"] == 9001]
        eps.append(int(ev["episode"]))
        rs.append(float(r_s1[0]))
    return eps, rs


def _base_s1(d: dict[str, Any], reg: str, name: str) -> float:
    runs = d["baselines"][name]["runs"]
    return float([r["total_reward"] for r in runs if r["regime"] == reg and r["seed"] == 9001][0])


def plot_class_blocked_rl_learning(d720: dict[str, Any], d721: dict[str, Any]) -> Path:
    """Plot 2x2 RL training/eval curves + 11-point static sweep for both class-blocked regimes."""
    fig, axes = plt.subplots(2, 2, figsize=(14.0, 9.0))
    regimes = [
        ("weather_blocked", "Weather-Blocked Stream (Orthogonal Probe: Time of Day)"),
        ("timeofday_blocked", "Time-of-Day-Blocked Stream (Orthogonal Probe: Weather)"),
    ]

    for col, (reg, title) in enumerate(regimes):
        # ---------------- Row 0: Episode training + seeded eval curves ----------------
        ax = axes[0, col]
        best_static_name = max(
            (f"w={0.1 * i:.1f}" for i in range(1, 11)),
            key=lambda k: _base_s1(d720, reg, k),  # noqa: B023
        )
        b_opt = _base_s1(d720, reg, best_static_name)
        b_unif = _base_s1(d720, reg, "uniform")
        b_w10 = _base_s1(d720, reg, "w=1.0")

        # Static reference lines (seed 9001, apples-to-apples with periodic evals)
        ax.axhline(b_opt, color=C_STATIC_OPT, ls="--", lw=1.35, label=f"Best static {best_static_name} ({b_opt:+.2f})")
        ax.axhline(b_unif, color=C_UNIF, ls=":", lw=1.4, label=f"Uniform ({b_unif:+.2f})")
        ax.axhline(b_w10, color=C_STATIC_HI, ls="--", lw=1.2, alpha=0.85, label=f"Static w=1.0 ({b_w10:+.2f})")

        # Rolling training reward (subtle translucent lines)
        tx720, ty720 = _reg_train_rolling(d720, reg, win=5)
        tx721, ty721 = _reg_train_rolling(d721, reg, win=5)
        ax.plot(tx720, ty720, color=C_P720, lw=1.3, alpha=0.35, label="P7.2.0 train (5-ep MA)")
        ax.plot(tx721, ty721, color=C_P721, lw=1.3, alpha=0.32, label="P7.2.1 train (5-ep MA)")

        # Seeded deterministic eval checkpoints
        ex720, ey720 = _reg_eval_s1(d720, reg)
        ex721, ey721 = _reg_eval_s1(d721, reg)
        ax.plot(
            ex720,
            ey720,
            color=C_P720,
            marker="o",
            lw=2.4,
            ms=6.2,
            label="P7.2.0 SAC eval ($\\alpha_{\\min}=0.05$)",
        )
        ax.plot(
            ex721,
            ey721,
            color=C_P721,
            marker="s",
            lw=2.1,
            ms=5.6,
            label="P7.2.1 SAC eval ($\\alpha_{\\min}=0.003$)",
        )

        # Highlight peak eval point for P7.2.0
        best_idx = int(np.argmax(ey720))
        ax.scatter(
            [ex720[best_idx]],
            [ey720[best_idx]],
            color=C_P720,
            marker="*",
            s=210,
            edgecolor="white",
            lw=0.9,
            zorder=6,
        )
        ax.annotate(
            f"P7.2.0 ep {ex720[best_idx]}: {ey720[best_idx]:+.2f}",
            xy=(ex720[best_idx], ey720[best_idx]),
            xytext=(ex720[best_idx] - 54, ey720[best_idx] + 0.42),
            fontsize=8.4,
            fontweight="bold",
            color=C_P720,
            arrowprops={"arrowstyle": "->", "color": C_P720, "lw": 1.2},
        )

        ax.set_title(f"{'A' if col == 0 else 'B'}. {title}\nRL Learning Curve Over 180 Episodes (Seed 9001 Eval)")
        ax.set_xlabel("Training Episode")
        ax.set_ylabel("Episode Reward $R$")
        ax.set_xlim(-6, 188)
        ax.set_ylim(2.55, 5.65)
        ax.legend(loc="lower right", fontsize=7.5, ncol=2)

        # ---------------- Row 1: 11-point static sweep vs RL actors (2-seed 61k) ----------------
        ax2 = axes[1, col]
        ws = [round(0.1 * i, 1) for i in range(1, 11)]
        static_r = [d720["baselines"][f"w={w:.1f}"]["by_regime"][reg]["mean_reward"] for w in ws]
        ax2.plot(ws, static_r, color=C_STATIC_OPT, marker="o", lw=2.3, ms=6.0, label="Static constant $w$", zorder=2)

        peak_i = int(np.argmax(static_r))
        peak_w = ws[peak_i]
        ax2.axvspan(peak_w, 1.05, color=C_STATIC_HI, alpha=0.05, zorder=0)
        ax2.text(
            0.5 * (peak_w + 1.02),
            4.72 if col == 1 else 4.55,
            f"Overshooting ($w > {peak_w:.1f}$)",
            ha="center",
            fontsize=8.4,
            color=C_STATIC_HI,
            style="italic",
        )

        unif_r = d720["baselines"]["uniform"]["by_regime"][reg]["mean_reward"]
        unif_w = d720["baselines"]["uniform"]["by_regime"][reg]["mean_action"]
        b720_reg = d720["sac"]["best_full_eval"]["by_regime"][reg]
        b721_reg = d721["sac"]["best_full_eval"]["by_regime"][reg]

        ax2.scatter(
            [unif_w],
            [unif_r],
            color=C_UNIF,
            marker="D",
            s=78,
            edgecolor="white",
            lw=1.1,
            zorder=4,
            label=f"Uniform ({unif_r:+.2f})",
        )
        ax2.scatter(
            [b720_reg["mean_action"]],
            [b720_reg["mean_reward"]],
            color=C_P720,
            marker="*",
            s=250,
            edgecolor="white",
            lw=1.0,
            zorder=6,
            label=f"P7.2.0 SAC best ({b720_reg['mean_reward']:+.2f}, w={b720_reg['mean_action']:.2f})",
        )
        ax2.scatter(
            [b721_reg["mean_action"]],
            [b721_reg["mean_reward"]],
            color=C_P721,
            marker="s",
            s=84,
            edgecolor="white",
            lw=1.1,
            zorder=5,
            label=f"P7.2.1 SAC best ({b721_reg['mean_reward']:+.2f}, w={b721_reg['mean_action']:.2f})",
        )

        if col == 0:
            ax2.annotate(
                f"P7.2.0: {b720_reg['mean_reward']:+.2f}\n(+0.33 vs w=0.5, +0.47 vs w=1.0)",
                xy=(b720_reg["mean_action"], b720_reg["mean_reward"]),
                xytext=(0.56, 4.24),
                fontsize=8.2,
                fontweight="bold",
                color=C_P720,
                arrowprops={"arrowstyle": "->", "color": C_P720, "lw": 1.25},
            )
            ax2.set_ylim(1.85, 4.78)
        else:
            ax2.annotate(
                f"P7.2.0: {b720_reg['mean_reward']:+.2f}\n(+0.24 above ENTIRE static grid!)",
                xy=(b720_reg["mean_action"], b720_reg["mean_reward"]),
                xytext=(0.08, 4.62),
                fontsize=8.3,
                fontweight="bold",
                color=C_P720,
                arrowprops={"arrowstyle": "->", "color": C_P720, "lw": 1.25, "connectionstyle": "arc3,rad=-0.10"},
            )
            ax2.set_ylim(2.45, 5.02)

        ax2.set_title(f"{'C' if col == 0 else 'D'}. Static Baseline Sweep vs. Best RL Actors (Full 61k, 2 Seeds)")
        ax2.set_xlabel("Mean Scaling Factor $\\bar{w}$ (Effective LR $= \\bar{w} \\times 5\\times 10^{-3}$)")
        ax2.set_ylabel("Mean Eval Reward $R$ (2 Seeds)")
        ax2.set_xlim(0.05, 1.05)
        ax2.legend(loc="lower right", fontsize=8.0)

    fig.tight_layout(pad=1.7)
    out = OUT_DIR / "P7.2.1_class_blocked_rl_learning.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def _shade_domain_blocks(ax: Axes, blocks: list[str], show_labels: bool = False) -> None:
    """Add subtle alternating vertical spans for contiguous class blocks along step axis 1..T."""
    if not blocks:
        return
    spans: list[tuple[int, int, str]] = []
    start = 0
    for i in range(1, len(blocks)):
        if blocks[i] != blocks[start]:
            spans.append((start, i, blocks[start]))
            start = i
    spans.append((start, len(blocks), blocks[start]))

    tint_colors = ["#F1F5F9", "#FFFFFF"]
    ymin, ymax = ax.get_ylim()
    for idx, (s, e, name) in enumerate(spans):
        x0 = s + 0.5
        x1 = e + 0.5
        ax.axvspan(x0, x1, color=tint_colors[idx % 2], alpha=0.85, zorder=0)
        if idx > 0:
            ax.axvline(x0, color="#94A3B8", ls=":", lw=0.85, alpha=0.75, zorder=1)
        if show_labels and (e - s) >= 2:
            short = name.replace("partly cloudy", "part.\ncloudy").replace("dawn/dusk", "dawn/\ndusk")
            ax.text(
                0.5 * (x0 + x1),
                ymax - 0.03 * (ymax - ymin),
                short,
                ha="center",
                va="top",
                fontsize=7.3,
                color="#475569",
                fontweight="bold",
                bbox={"boxstyle": "round,pad=0.16", "fc": "white", "ec": "none", "alpha": 0.75},
            )


def _plot_step_column(
    col_axes: list[Axes],
    reg_traces: dict[str, Any],
    col_title: str,
    styles: list[tuple[str, str, str, float, int]],
    is_left: bool,
) -> None:
    """Populate the 4 stacked metric panels for one class-blocked stream column."""
    n_steps = len(reg_traces["w=0.4"]["actions"])
    ref_blocks = list(reg_traces["w=0.4"]["batch_blocks"])
    while len(ref_blocks) < n_steps:
        ref_blocks.append(ref_blocks[-1])
    ax0, ax1, ax2, ax3 = col_axes

    for pname, color, ls, lw, z in styles:
        tr = reg_traces[pname]
        ax0.plot(
            tr["steps"],
            tr["probe_loss_ratio"],
            color=color,
            ls=ls,
            lw=lw,
            label=f"{pname} (R={tr['total_reward']:+.2f})",
            zorder=z,
        )
        ax1.plot(tr["steps"], tr["rankme"], color=color, ls=ls, lw=lw, label=pname, zorder=z)
        ax2.plot(tr["steps"], tr["cum_reward"], color=color, ls=ls, lw=lw, zorder=z)
        ax3.plot(list(range(1, len(tr["actions"]) + 1)), tr["actions"], color=color, ls=ls, lw=lw, zorder=z)

    ax0.axhline(1.0, color="#94A3B8", ls=":", lw=1.0)
    ax0.set_ylim(0.36, 1.24)
    _shade_domain_blocks(ax0, ref_blocks, show_labels=True)
    ax0.set_title(col_title, fontsize=11.6, pad=10)
    ax0.legend(loc="lower right" if is_left else "center right", fontsize=7.6, ncol=2)

    ax1.axhline(11.0, color=C_STATIC_HI, ls="--", lw=1.15, alpha=0.85, label="Collapse floor $R_{\\min}=11.0$")
    ax1.set_ylim(1.0, 34.0)
    _shade_domain_blocks(ax1, ref_blocks, show_labels=False)
    if not is_left:
        ax1.legend(loc="upper right", fontsize=7.8, ncol=2)

    ax2.axhline(0.0, color="#94A3B8", ls=":", lw=1.0)
    ax2.set_ylim(-0.6, 5.1)
    _shade_domain_blocks(ax2, ref_blocks, show_labels=False)

    ax3.set_ylim(-0.04, 1.08)
    _shade_domain_blocks(ax3, ref_blocks, show_labels=False)
    ax3.set_xlabel("Online Continual Adaptation Step $t$ (256 Images / Batch, Shaded = Class Blocks)")
    ax3.set_xlim(0, n_steps + 0.5)

    if is_left:
        ax0.set_ylabel("Probe Loss Ratio\n$\\mathcal{L}_t / \\mathcal{L}_0$ (lower better)")
        ax1.set_ylabel("Holdout RankMe $R_t$\n(higher healthier)")
        ax2.set_ylabel("Cumulative Reward\n$R_{0:t}$ (higher better)")
        ax3.set_ylabel("Controller Action $w_t$\n(LR $= w_t \\times 5\\times 10^{-3}$)")


def plot_class_blocked_step_trajectories(traces: dict[str, Any]) -> Path:
    """Plot 4x2 within-episode adaptation curves across domain-block boundaries on untouched val."""
    fig, axes = plt.subplots(4, 2, figsize=(14.4, 12.6), sharex="col")
    regimes = [
        ("weather_blocked", "Weather-Blocked Val Stream (33 Steps, Target: Time of Day)"),
        ("timeofday_blocked", "Time-of-Day-Blocked Val Stream (33 Steps, Target: Weather)"),
    ]
    styles: list[tuple[str, str, str, float, int]] = [
        ("w=0.1", C_STATIC_LOW, ":", 1.8, 2),
        ("w=0.4", C_STATIC_OPT, "--", 2.1, 3),
        ("w=1.0", C_STATIC_HI, "-.", 1.9, 3),
        ("P7.2.0 SAC", C_P720, "-", 2.6, 5),
        ("P7.2.1 SAC", C_P721, "-", 2.3, 4),
    ]

    for col, (reg, col_title) in enumerate(regimes):
        _plot_step_column([axes[r, col] for r in range(4)], traces[reg], col_title, styles, is_left=(col == 0))

    fig.suptitle(
        "Within-Episode Continual Adaptation Curves on Class-Blocked Untouched Val Streams (Seed 9001)",
        fontsize=13.0,
        fontweight="bold",
        y=0.995,
    )
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.985), h_pad=1.0, w_pad=1.4)
    out = OUT_DIR / "P7.2.1_class_blocked_step_trajectories.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    """Generate class-blocked RL learning and step-trajectory plots."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--rl-only", action="store_true")
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _apply_style()
    d720 = json.loads((ARTIFACTS / "P7.2.0_results.json").read_text(encoding="utf-8"))
    d721 = json.loads((ARTIFACTS / "P7.2.1_results.json").read_text(encoding="utf-8"))
    p1 = plot_class_blocked_rl_learning(d720, d721)
    print(f"Wrote {p1}")

    if not args.rl_only and TRACES_JSON.is_file():
        traces = json.loads(TRACES_JSON.read_text(encoding="utf-8"))
        p2 = plot_class_blocked_step_trajectories(traces)
        print(f"Wrote {p2}")


if __name__ == "__main__":
    main()
