"""Generate publication-grade plots for P7.4.0 (CIFAR-100 Logistic-Probe vs Ridge & SAC)."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt

ARTIFACTS = Path("docs/experiments/phase7/artifacts")
OUT_DIR = ARTIFACTS / "P7.4.0"
OUT_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.dpi": 180,
    }
)

TEAL = "#00766D"
INK = "#132E38"
RUST = "#A6462B"
AMBER = "#C87D20"
SLATE = "#5B727A"
BLUE = "#2B6CB0"


def plot_ridge_vs_logistic_audit() -> None:
    """Contrast Ridge MSE collapse-hacking vs L2-regularized Logistic CE alignment on CIFAR-100."""
    ridge = json.loads((ARTIFACTS / "P7.4.0_baselines_results.json").read_text(encoding="utf-8"))
    logit = json.loads((ARTIFACTS / "P7.4.0_logistic_baselines_results.json").read_text(encoding="utf-8"))

    ws = [round(0.1 * i, 1) for i in range(11)]
    keys = [f"w={w:.1f}" for w in ws]

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.4))

    # Left: Ridge (base_lr=5e-3) — Reward rises while Acc & RankMe collapse!
    r_rew = [ridge["baselines"][k]["mean_reward"] for k in keys]
    r_acc = [ridge["baselines"][k]["mean_final_acc"] * 100.0 for k in keys]
    r_rm = [ridge["baselines"][k]["mean_min_rankme"] for k in keys]

    ax1 = axes[0]
    l1 = ax1.plot(ws, r_rew, "-o", color=RUST, lw=2.2, label="Ridge Reward (R)")
    ax1.set_xlabel("Constant Action w")
    ax1.set_ylabel("Episode Reward (Ridge MSE)", color=RUST)
    ax1.tick_params(axis="y", labelcolor=RUST)
    ax1.set_title("Ridge Probe (alpha=1.0): Collapse-Hacking Trap", fontweight="bold", color=INK)
    ax1_r = ax1.twinx()
    ax1_r.spines["top"].set_visible(False)
    l2 = ax1_r.plot(ws, r_acc, "--s", color=INK, lw=1.8, label="20-Superclass Acc (%)")
    l3 = ax1_r.plot(ws, r_rm, ":^", color=TEAL, lw=1.8, label="min RankMe")
    ax1_r.set_ylabel("Acc (%) / min RankMe", color=INK)
    ax1_r.grid(False)
    lines = l1 + l2 + l3
    ax1.legend(lines, [ln.get_label() for ln in lines], loc="center right", fontsize=8.5, frameon=True)
    ax1.annotate(
        "Fake +56% MSE win\nas Acc & RankMe crash!",
        xy=(1.0, r_rew[-1]),
        xytext=(0.48, 3.0),
        arrowprops={"arrowstyle": "->", "color": RUST, "lw": 1.4},
        fontsize=8.5,
        color=RUST,
        fontweight="bold",
    )

    # Right: Logistic CE (base_lr=2e-3, reg=0.5) — Reward, Acc, RankMe move in lockstep!
    l_rew = [logit["baselines"][k]["mean_reward"] for k in keys]
    l_acc = [logit["baselines"][k]["mean_final_acc"] * 100.0 for k in keys]
    l_rm = [logit["baselines"][k]["mean_min_rankme"] for k in keys]

    ax2 = axes[1]
    m1 = ax2.plot(ws, l_rew, "-o", color=TEAL, lw=2.2, label="Logistic Reward (R)")
    ax2.axhline(0.0, color=SLATE, ls="--", lw=1.0)
    ax2.set_xlabel("Constant Action w")
    ax2.set_ylabel("Episode Reward (Logistic CE)", color=TEAL)
    ax2.tick_params(axis="y", labelcolor=TEAL)
    ax2.set_title("Logistic CE Probe (reg=0.5): Aligned & Collapse-Proof", fontweight="bold", color=INK)
    ax2_r = ax2.twinx()
    ax2_r.spines["top"].set_visible(False)
    m2 = ax2_r.plot(ws, l_acc, "--s", color=INK, lw=1.8, label="20-Superclass Acc (%)")
    m3 = ax2_r.plot(ws, l_rm, ":^", color=AMBER, lw=1.8, label="min RankMe")
    ax2_r.set_ylabel("Acc (%) / min RankMe", color=INK)
    ax2_r.grid(False)
    lines2 = m1 + m2 + m3
    ax2.legend(lines2, [ln.get_label() for ln in lines2], loc="upper right", fontsize=8.5, frameon=True)

    fig.suptitle(
        "CIFAR-100 Probe Audit: Why Logistic Cross-Entropy Fixes Ridge Collapse-Hacking",
        fontsize=12,
        fontweight="bold",
        color=INK,
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(OUT_DIR / "p740_probe_audit.png", bbox_inches="tight")
    plt.close(fig)


def plot_sac_vs_baselines_cifar100() -> None:
    """Compare P7.4.0 SAC vs Static, Cosine, and Heuristic baselines on 50k Train & 10k Test."""
    res = json.loads((ARTIFACTS / "P7.4.0_results.json").read_text(encoding="utf-8"))

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))

    # Left: 50k Train (overall + per-regime bars for key methods)
    methods = [
        ("w=0.1", "w=0.1", SLATE),
        ("w=0.4", "w=0.4\n(best static)", SLATE),
        ("w=1.0", "w=1.0\n(overshoot)", RUST),
        ("cosine_0.4", "cosine_0.4", BLUE),
        ("cosine_1.0", "cosine_1.0", RUST),
        ("heuristic_v1", "heuristic_v1", AMBER),
        ("sac_best", "P7.4.0 SAC\n(best)", TEAL),
    ]
    train_vals = []
    for k, _, _ in methods:
        v = res["sac"]["best_full_eval"] if k == "sac_best" else res["baselines"][k]
        train_vals.append(v["mean_reward"])
    labels = [m[1] for m in methods]
    colors = [m[2] for m in methods]

    ax = axes[0]
    bars = ax.bar(range(len(methods)), train_vals, color=colors, width=0.62, edgecolor="white")
    ax.axhline(0.0, color=INK, lw=0.8)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Mean Episode Reward (Logistic CE, scale=100)")
    ax.set_title("CIFAR-100 50k Train (T=194, 2 seeds × 3 regimes)", fontweight="bold", color=INK)
    for bar, val in zip(bars, train_vals, strict=False):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.08,
            f"{val:+.2f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=INK,
        )
    ax.set_ylim(-0.2, 4.1)

    # Right: Untouched 10k Test (T=37, zero-shot horizon shift)
    val_vals = []
    val_ws = []
    for k, _, _ in methods:
        v = res["val_eval"][k]
        val_vals.append(v["mean_reward"])
        val_ws.append(v["mean_action"])

    ax2 = axes[1]
    bars2 = ax2.bar(range(len(methods)), val_vals, color=colors, width=0.62, edgecolor="white")
    ax2.axhline(0.0, color=INK, lw=0.8)
    ax2.set_xticks(range(len(methods)))
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylabel("Mean Episode Reward (Logistic CE, scale=100)")
    ax2.set_title("Untouched CIFAR-100 10k Test (T=37, Zero-Shot)", fontweight="bold", color=INK)
    for bar, val in zip(bars2, val_vals, strict=False):
        y_off = 0.12 if val >= 0 else -0.35
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + y_off,
            f"{val:+.2f}",
            ha="center",
            va="bottom",
            fontsize=8.5,
            fontweight="bold",
            color=INK,
        )
    ax2.set_ylim(-3.5, 4.3)
    ax2.annotate(
        "SAC throttled w:\n0.56 → 0.31\n(beat w=0.4,\nstill < w=0.1)",
        xy=(6, val_vals[-1]),
        xytext=(3.7, 2.75),
        arrowprops={"arrowstyle": "->", "color": TEAL, "lw": 1.3},
        fontsize=8.0,
        color=TEAL,
        fontweight="bold",
        bbox={"boxstyle": "round,pad=0.3", "fc": "#E5F2EE", "ec": TEAL, "lw": 0.8},
    )

    fig.suptitle(
        "P7.4.0 CIFAR-100: SAC vs. Static, Cosine & Heuristic Baselines (base_lr=2e-3)",
        fontsize=12,
        fontweight="bold",
        color=INK,
        y=1.01,
    )
    fig.tight_layout()
    fig.savefig(OUT_DIR / "p740_sac_vs_baselines.png", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    plot_ridge_vs_logistic_audit()
    plot_sac_vs_baselines_cifar100()
    print(f"Saved P7.4.0 plots to {OUT_DIR}")
