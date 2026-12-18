"""Generate publication-quality falsification plots for P7.3.0 (Cosine & Heuristic vs. RL)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np

ARTIFACTS = Path("docs/experiments/phase7/artifacts")
OUT_DIR = ARTIFACTS / "P7.3.0"

C_STATIC = "#475569"
C_COSINE = "#2563EB"
C_COS_MIS = "#93C5FD"
C_HEUR = "#D97706"
C_P720 = "#0F766E"
C_P721 = "#7C3AED"
C_DANGER = "#DC2626"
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
            "axes.titlesize": 11.4,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.2,
            "legend.frameon": True,
            "legend.framealpha": 0.94,
            "legend.edgecolor": "#E2E8F0",
        }
    )


def plot_train_vs_val_falsification(d720: dict[str, Any], d721: dict[str, Any], d730: dict[str, Any]) -> Path:
    """Plot horizontal ranked comparisons on (A) 61k train (240 steps) and (B) untouched 8.8k val (33 steps)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.4, 5.4))

    train_items = [
        ("cosine_0.4 (w=0.22)", d730["train_eval"]["cosine_0.4"]["mean_reward"], C_COSINE),
        ("cosine_0.6 (w=0.32)", d730["train_eval"]["cosine_0.6"]["mean_reward"], C_COSINE),
        ("P7.2.0 SAC (w=0.50)", d720["sac"]["best_full_eval"]["mean_reward"], C_P720),
        ("Static w=0.4", d720["baselines"]["w=0.4"]["mean_reward"], C_STATIC),
        ("cos_0.8_T60 (mismatched)", d730["train_eval"]["cos_0.8_T60"]["mean_reward"], C_COS_MIS),
        ("warmup_cos_0.8", d730["train_eval"]["warmup_cos_0.8"]["mean_reward"], C_COSINE),
        ("cosine_0.8 (w=0.42)", d730["train_eval"]["cosine_0.8"]["mean_reward"], C_COSINE),
        ("heuristic_v1 (w=0.13)", d730["train_eval"]["heuristic_v1"]["mean_reward"], C_HEUR),
        ("cosine_1.0 (w=0.52)", d730["train_eval"]["cosine_1.0"]["mean_reward"], C_COSINE),
        ("P7.2.1 SAC (w=0.32)", d721["sac"]["best_full_eval"]["mean_reward"], C_P721),
        ("Uniform U(0,1)", d720["baselines"]["uniform"]["mean_reward"], "#94A3B8"),
        ("Static w=1.0 (overshoots)", d720["baselines"]["w=1.0"]["mean_reward"], C_DANGER),
    ]
    train_items.sort(key=lambda x: x[1])

    y1 = np.arange(len(train_items))
    bars1 = ax1.barh(y1, [x[1] for x in train_items], color=[x[2] for x in train_items], height=0.68, edgecolor="white")
    for b, (lbl, val, _) in zip(bars1, train_items, strict=True):
        fw = "bold" if ("cosine_0.4" in lbl or "P7.2.0" in lbl) else "normal"
        ax1.text(val + 0.03, b.get_y() + b.get_height() / 2, f"{val:+.3f}", va="center", fontsize=8.3, fontweight=fw)
    ax1.set_yticks(y1)
    ax1.set_yticklabels([x[0] for x in train_items], fontsize=8.7)
    ax1.set_xlim(3.5, 4.98)
    ax1.set_xlabel("Mean Eval Reward $R$ (2 Seeds, 3 Regimes, $N_h=512$)")
    ax1.set_title("A. Full 61k Train Pass (Known $T=240$)\nCosine_0.4 Beats All RL & Static (+0.17 vs P7.2.0)")

    val_items = [
        ("heuristic_v1 (closed-loop)", d730["val_eval"]["heuristic_v1"]["mean_reward"], C_HEUR),
        ("P7.2.0 SAC (zero-shot)", d721["val_eval"]["p720_sac_best"]["mean_reward"], C_P720),
        ("Static w=0.4", d721["val_eval"]["w=0.4"]["mean_reward"], C_STATIC),
        ("cosine_0.4 (oracle T=33)", d730["val_eval"]["cosine_0.4"]["mean_reward"], C_COSINE),
        ("cosine_0.6 (oracle T=33)", d730["val_eval"]["cosine_0.6"]["mean_reward"], C_COSINE),
        ("P7.2.1 SAC (zero-shot)", d721["val_eval"]["sac_best"]["mean_reward"], C_P721),
        ("Uniform U(0,1)", d721["val_eval"]["uniform"]["mean_reward"], "#94A3B8"),
        ("cosine_0.8 (oracle T=33)", d730["val_eval"]["cosine_0.8"]["mean_reward"], C_COSINE),
        ("warmup_cos_0.8", d730["val_eval"]["warmup_cos_0.8"]["mean_reward"], C_COSINE),
        ("Static w=1.0 (overshoots)", d721["val_eval"]["w=1.0"]["mean_reward"], C_DANGER),
        ("cos_0.8_T240 (mismatched!)", d730["val_eval"]["cos_0.8_T240"]["mean_reward"], C_COS_MIS),
        ("cosine_1.0 (oracle T=33)", d730["val_eval"]["cosine_1.0"]["mean_reward"], C_COSINE),
    ]
    val_items.sort(key=lambda x: x[1])

    y2 = np.arange(len(val_items))
    bars2 = ax2.barh(y2, [x[1] for x in val_items], color=[x[2] for x in val_items], height=0.68, edgecolor="white")
    for b, (lbl, val, _) in zip(bars2, val_items, strict=True):
        fw = "bold" if ("heuristic" in lbl or "P7.2.0" in lbl or "T240" in lbl) else "normal"
        ax2.text(val + 0.025, b.get_y() + b.get_height() / 2, f"{val:+.3f}", va="center", fontsize=8.3, fontweight=fw)
    ax2.set_yticks(y2)
    ax2.set_yticklabels([x[0] for x in val_items], fontsize=8.7)
    ax2.set_xlim(3.2, 4.30)
    ax2.set_xlabel("Mean Eval Reward $R$ (2 Seeds, 3 Regimes, $N_h=512$)")
    ax2.set_title(
        "B. Untouched 8.8k Val Split (7.3x Shorter $T=33$)\nClosed-Loop (Heuristic & P7.2.0) Beat ALL Cosine!"
    )

    fig.tight_layout(pad=1.6)
    out = OUT_DIR / "P7.3.0_falsification_train_vs_val.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_regime_shift_gradient(d720: dict[str, Any], d730: dict[str, Any]) -> Path:
    """Plot (A) Per-regime shift gradient and (B) Telescoping reward decomposition on 61k train."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 4.9), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: Per-regime breakdown (iid -> weather_blocked -> timeofday_blocked)
    regimes = ["iid", "weather_blocked", "timeofday_blocked"]
    regime_labels = [
        "i.i.d.\n(no shift)",
        "Weather-Blocked\n(mild shift)",
        "Time-of-Day-Blocked\n(sharpest shift)",
    ]
    series = [
        ("cosine_0.4", C_COSINE, [d730["train_eval"]["cosine_0.4"]["by_regime"][r]["mean_reward"] for r in regimes]),
        ("P7.2.0 SAC", C_P720, [d720["sac"]["best_full_eval"]["by_regime"][r]["mean_reward"] for r in regimes]),
        ("Static w=0.4", C_STATIC, [d720["baselines"]["w=0.4"]["by_regime"][r]["mean_reward"] for r in regimes]),
        ("heuristic_v1", C_HEUR, [d730["train_eval"]["heuristic_v1"]["by_regime"][r]["mean_reward"] for r in regimes]),
        ("Static w=1.0", C_DANGER, [d720["baselines"]["w=1.0"]["by_regime"][r]["mean_reward"] for r in regimes]),
    ]
    x = np.arange(len(regimes))
    width = 0.155
    for i, (label, color, vals) in enumerate(series):
        offset = (i - 2) * width
        bars = ax1.bar(x + offset, vals, width=width, color=color, label=label, edgecolor="white", lw=0.6)
        for b, val in zip(bars, vals, strict=True):
            if label in ("cosine_0.4", "P7.2.0 SAC", "Static w=1.0"):
                ax1.text(
                    b.get_x() + b.get_width() / 2,
                    val + 0.06,
                    f"{val:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.6,
                    fontweight="bold" if label in ("cosine_0.4", "P7.2.0 SAC") else "normal",
                    color=color if label in ("cosine_0.4", "P7.2.0 SAC") else "#1E293B",
                )

    ax1.annotate(
        "P7.2.0 SAC still beats\nbest cosine by +0.25!",
        xy=(2 - width, d720["sac"]["best_full_eval"]["by_regime"]["timeofday_blocked"]["mean_reward"]),
        xytext=(1.68, 5.18),
        fontsize=8.3,
        fontweight="bold",
        color=C_P720,
        ha="center",
        arrowprops={"arrowstyle": "->", "color": C_P720, "lw": 1.25},
    )
    ax1.set_title("A. Shift-Severity Gradient on 61k Train (2 Seeds)", pad=28)
    ax1.set_xticks(x)
    ax1.set_xticklabels(regime_labels, fontsize=9.2)
    ax1.set_ylabel("Mean Eval Reward $R$")
    ax1.set_ylim(0.0, 5.85)
    ax1.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), fontsize=8.0, ncol=5, frameon=False, columnspacing=0.9)

    # Panel B: Telescoping Reward Decomposition on 61k train
    entries = [
        ("cosine_0.4\n(w=0.22)", d730["train_eval"]["cosine_0.4"], C_COSINE),
        ("P7.2.0 SAC\n(w=0.50)", d720["sac"]["best_full_eval"], C_P720),
        ("Static w=0.4\n(w=0.40)", d720["baselines"]["w=0.4"], C_STATIC),
        ("heuristic_v1\n(w=0.13)", d730["train_eval"]["heuristic_v1"], C_HEUR),
        ("Static w=1.0\n(w=1.00)", d720["baselines"]["w=1.0"], C_DANGER),
    ]
    labels = [e[0] for e in entries]
    probe_terms = [10.0 * e[1]["mean_norm_delta_loss"] for e in entries]
    net_rewards = [e[1]["mean_reward"] for e in entries]
    rm_penalties = [net - pr for net, pr in zip(net_rewards, probe_terms, strict=True)]
    fin_rms = [float(np.mean([r["final_rankme"] for r in e[1]["runs"]])) for e in entries]

    xb = np.arange(len(entries))
    wb = 0.27
    b1 = ax2.bar(xb - wb, probe_terms, width=wb, color="#0284C7", alpha=0.88, label="Probe gain ($10\\,\\Delta L/L_0$)")
    b2 = ax2.bar(xb, rm_penalties, width=wb, color=C_DANGER, alpha=0.82, label="Final RM penalty ($2\\,\\Phi(R_T)$)")
    b3 = ax2.bar(
        xb + wb, net_rewards, width=wb, color=[e[2] for e in entries], edgecolor="white", label="Net reward $R$"
    )
    ax2.axhline(0.0, color="#334155", lw=0.9)

    for bar, val in zip(b1, probe_terms, strict=True):
        ax2.text(bar.get_x() + bar.get_width() / 2, val + 0.08, f"+{val:.2f}", ha="center", va="bottom", fontsize=7.2)
    for bar, val, frm in zip(b2, rm_penalties, fin_rms, strict=True):
        y_pos = min(val, 0.0) - 0.12
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            y_pos,
            f"{val:.2f}\n(RM {frm:.1f})",
            ha="center",
            va="top",
            fontsize=6.8,
            color=C_DANGER if val < -0.1 else C_P720,
        )
    for bar, val in zip(b3, net_rewards, strict=True):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.08,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.5,
            fontweight="bold",
        )

    ax2.set_title("B. Why Cosine_0.4 Won Train (Reward Decomposition)")
    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels, fontsize=8.1)
    ax2.set_ylabel("Reward Component")
    ax2.set_ylim(-2.15, 7.25)
    ax2.legend(loc="upper center", ncol=2, fontsize=7.6, columnspacing=0.9)

    fig.tight_layout(pad=1.6)
    out = OUT_DIR / "P7.3.0_regime_shift_gradient.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    """Generate all P7.3.0 figures."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _apply_style()
    d720 = json.loads((ARTIFACTS / "P7.2.0_results.json").read_text(encoding="utf-8"))
    d721 = json.loads((ARTIFACTS / "P7.2.1_results.json").read_text(encoding="utf-8"))
    d730 = json.loads((ARTIFACTS / "P7.3.0_results.json").read_text(encoding="utf-8"))
    for p in (plot_train_vs_val_falsification(d720, d721, d730), plot_regime_shift_gradient(d720, d730)):
        print(f"Wrote {p}")


if __name__ == "__main__":
    main()
