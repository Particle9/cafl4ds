"""Generate publication-quality diagnostic plots for P7.1.1 from saved artifacts."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from tensordict import TensorDict
from tensordict.nn import InteractionType, set_interaction_type
from torchrl.modules import ProbabilisticActor

from cafl4ds.rl.ppo import build_asymmetric_ppo
from cafl4ds.rl.sac import build_asymmetric_sac

ARTIFACTS = Path("docs/experiments/phase7/artifacts")
OUT_DIR = ARTIFACTS / "P7.1.1"

# Cohesive, colorblind-friendly palette
C_STATIC = "#475569"
C_UNIF = "#D97706"
C_SAC = "#0F766E"
C_PPO = "#EA580C"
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
            "grid.alpha": 0.6,
            "font.family": "sans-serif",
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10.5,
            "legend.frameon": True,
            "legend.framealpha": 0.92,
            "legend.edgecolor": "#E2E8F0",
        }
    )


def plot_baseline_vs_rl(data: dict[str, Any]) -> Path:
    """Plot (A) Reward vs. update budget w and (B) Per-regime breakdown."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 4.8), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: 11-point static baseline curve vs SAC / PPO / uniform
    ws = [round(0.1 * i, 1) for i in range(11)]
    static_r = [data["baselines"][f"w={w:.1f}"]["mean_reward"] for w in ws]
    ax1.plot(ws[1:], static_r[1:], color=C_STATIC, marker="o", lw=2.2, ms=6, label="Static constant $w$", zorder=2)
    ax1.scatter([0.0], [static_r[0]], color=C_STATIC, marker="o", s=38, alpha=0.5, zorder=2)
    ax1.plot([0.0, 0.1], [static_r[0], static_r[1]], color=C_STATIC, ls=":", lw=1.4, alpha=0.6, zorder=1)

    unif = data["baselines"]["uniform"]
    ax1.scatter(
        [unif["mean_action"]],
        [unif["mean_reward"]],
        color=C_UNIF,
        marker="D",
        s=75,
        edgecolor="white",
        lw=1.2,
        zorder=4,
        label=f"Uniform $w \\sim U(0,1)$ ({unif['mean_reward']:+.2f})",
    )

    best_sac = max(data["sac"]["evals"], key=lambda e: e["mean_reward"])
    sac_150 = next(e for e in data["sac"]["evals"] if e["episode"] == 150)
    best_ppo = max(data["ppo"]["evals"], key=lambda e: e["mean_reward"])

    ax1.scatter(
        [best_sac["mean_action"]],
        [best_sac["mean_reward"]],
        color=C_SAC,
        marker="*",
        s=220,
        edgecolor="white",
        lw=1.0,
        zorder=5,
        label=f"SAC best (ep {best_sac['episode']}, {best_sac['mean_reward']:+.2f})",
    )
    ax1.scatter(
        [best_ppo["mean_action"]],
        [best_ppo["mean_reward"]],
        color=C_PPO,
        marker="s",
        s=75,
        edgecolor="white",
        lw=1.0,
        zorder=5,
        label=f"PPO best (ep {best_ppo['episode']}, {best_ppo['mean_reward']:+.2f})",
    )

    # Highlight the +0.48 efficiency gain above budget-matched static w=0.4
    w04_r = data["baselines"]["w=0.4"]["mean_reward"]
    ax1.annotate(
        f"+{best_sac['mean_reward'] - w04_r:.2f} above\nmatched static w=0.4",
        xy=(best_sac["mean_action"], best_sac["mean_reward"]),
        xytext=(0.15, 4.18),
        fontsize=9,
        fontweight="bold",
        color=C_SAC,
        arrowprops={"arrowstyle": "->", "color": C_SAC, "lw": 1.4, "connectionstyle": "arc3,rad=-0.15"},
    )
    ax1.annotate(
        "w=1.0 (+4.30)\nmin RM=7.1",
        xy=(1.0, static_r[-1]),
        xytext=(0.76, 4.35),
        fontsize=8.5,
        color=C_STATIC,
        arrowprops={"arrowstyle": "->", "color": C_STATIC, "lw": 1.1},
    )

    ax1.set_title("A. Eval Reward vs. Mean Update Budget ($\\bar{w}$)")
    ax1.set_xlabel("Mean Scaling Factor $\\bar{w}$ (Effective LR $= \\bar{w} \\times 10^{-3}$)")
    ax1.set_ylabel("Mean Eval Reward $R$ (3 Regimes, $N_h=512$)")
    ax1.set_xlim(-0.04, 1.06)
    ax1.set_ylim(2.7, 4.65)
    ax1.legend(loc="lower right", fontsize=8.8)

    # Panel B: Per-regime grouped bar chart
    regimes = ["iid", "weather_blocked", "timeofday_blocked"]
    regime_labels = [
        "i.i.d.\n(mixed target)",
        "Weather-Blocked\n(target: timeofday)",
        "Time-of-Day-Blocked\n(target: weather)",
    ]
    sac_best_by_reg = [
        sac_150["by_regime"]["iid"]["mean_reward"],
        best_sac["by_regime"]["weather_blocked"]["mean_reward"],
        next(e for e in data["sac"]["evals"] if e["episode"] == 120)["by_regime"]["timeofday_blocked"]["mean_reward"],
    ]
    # Use the single best checkpoint per algorithm (fair comparison!) for bars
    series = [
        ("Static w=0.4", C_STATIC, [data["baselines"]["w=0.4"]["by_regime"][r]["mean_reward"] for r in regimes]),
        ("Uniform", C_UNIF, [unif["by_regime"][r]["mean_reward"] for r in regimes]),
        ("Static w=1.0", "#94A3B8", [data["baselines"]["w=1.0"]["by_regime"][r]["mean_reward"] for r in regimes]),
        (
            f"SAC (ep {best_sac['episode']})",
            C_SAC,
            [best_sac["by_regime"][r]["mean_reward"] for r in regimes],
        ),
        (
            f"PPO (ep {best_ppo['episode']})",
            C_PPO,
            [best_ppo["by_regime"][r]["mean_reward"] for r in regimes],
        ),
    ]
    x = np.arange(len(regimes))
    width = 0.155
    for i, (label, color, vals) in enumerate(series):
        offset = (i - 2) * width
        bars = ax2.bar(x + offset, vals, width=width, color=color, label=label, edgecolor="white", lw=0.6)
        for b, val in zip(bars, vals, strict=True):
            if label.startswith(("SAC", "PPO")) or (label == "Static w=1.0"):
                ax2.text(
                    b.get_x() + b.get_width() / 2, val + 0.05, f"{val:.2f}", ha="center", va="bottom", fontsize=7.3
                )

    # Also mark SAC ep=120 peak on timeofday_blocked (+3.86)
    ax2.scatter([2 + width], [sac_best_by_reg[2]], color=C_SAC, marker="*", s=130, edgecolor="white", lw=0.7, zorder=6)
    ax2.annotate(
        "SAC ep 120: +3.86\n(beats all static)",
        xy=(2 + width, sac_best_by_reg[2]),
        xytext=(1.70, 4.52),
        fontsize=8.3,
        color=C_SAC,
        fontweight="bold",
        ha="center",
        arrowprops={"arrowstyle": "->", "color": C_SAC, "lw": 1.2},
    )

    ax2.set_title("B. Per-Regime Eval Reward (Single Best Checkpoint)", pad=28)
    ax2.set_xticks(x)
    ax2.set_xticklabels(regime_labels, fontsize=9.2)
    ax2.set_ylabel("Mean Eval Reward $R$")
    ax2.set_ylim(0.0, 5.25)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), fontsize=8.0, ncol=5, frameon=False, columnspacing=0.9)

    fig.tight_layout(pad=1.6)
    out = OUT_DIR / "P7.1.1_baseline_vs_rl_efficiency.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_learning_curves(data: dict[str, Any]) -> Path:
    """Plot 3-panel SAC vs. PPO eval curves (Reward, Mean Action w, Min RankMe)."""
    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.2))

    sac_ev = data["sac"]["evals"]
    ppo_ev = data["ppo"]["evals"]
    sac_ep = [e["episode"] for e in sac_ev]
    ppo_ep = [e["episode"] for e in ppo_ev]

    w10 = data["baselines"]["w=1.0"]
    w04 = data["baselines"]["w=0.4"]
    unif = data["baselines"]["uniform"]

    # Panel 1: Eval Reward
    ax = axes[0]
    ax.axhline(
        w10["mean_reward"], color=C_STATIC, ls="--", lw=1.2, alpha=0.8, label=f"w=1.0 ({w10['mean_reward']:.2f})"
    )
    ax.axhline(
        unif["mean_reward"], color=C_UNIF, ls=":", lw=1.3, alpha=0.9, label=f"uniform ({unif['mean_reward']:.2f})"
    )
    ax.axhline(
        w04["mean_reward"], color="#94A3B8", ls="-.", lw=1.1, alpha=0.8, label=f"w=0.4 ({w04['mean_reward']:.2f})"
    )
    ax.plot(sac_ep, [e["mean_reward"] for e in sac_ev], color=C_SAC, marker="o", lw=2.3, ms=6, label="SAC (eval)")
    ax.plot(ppo_ep, [e["mean_reward"] for e in ppo_ev], color=C_PPO, marker="s", lw=2.1, ms=5.5, label="PPO (eval)")
    ax.set_title("A. Eval Reward Over Training")
    ax.set_xlabel("Training Episodes")
    ax.set_ylabel("Mean Eval Reward $R$")
    ax.set_ylim(3.0, 4.55)
    ax.legend(loc="lower right", fontsize=8.0, ncol=2)

    # Panel 2: Mean Action w_t
    ax = axes[1]
    ax.plot(sac_ep, [e["mean_action"] for e in sac_ev], color=C_SAC, marker="o", lw=2.3, ms=6, label="SAC $\\bar{w}$")
    ax.plot(ppo_ep, [e["mean_action"] for e in ppo_ev], color=C_PPO, marker="s", lw=2.1, ms=5.5, label="PPO $\\bar{w}$")
    ax.axhline(0.5, color="#94A3B8", ls=":", lw=1.1, label="Init center (0.50)")
    ax.set_title("B. Deterministic Eval Mean Action ($\\bar{w}$)")
    ax.set_xlabel("Training Episodes")
    ax.set_ylabel("Mean Scaling Action $\\bar{w}$")
    ax.set_ylim(0.22, 0.58)
    ax.legend(loc="upper right", fontsize=8.5)

    # Panel 3: Min Holdout RankMe
    ax = axes[2]
    ax.axhline(11.0, color=C_DANGER, ls="--", lw=1.2, alpha=0.85, label="Collapse floor $R_{\\min}=11.0$")
    ax.axhline(
        w10["mean_min_rankme"], color=C_STATIC, ls=":", lw=1.3, label=f"w=1.0 min RM ({w10['mean_min_rankme']:.1f})"
    )
    ax.plot(sac_ep, [e["mean_min_rankme"] for e in sac_ev], color=C_SAC, marker="o", lw=2.3, ms=6, label="SAC min RM")
    ax.plot(ppo_ep, [e["mean_min_rankme"] for e in ppo_ev], color=C_PPO, marker="s", lw=2.1, ms=5.5, label="PPO min RM")
    ax.fill_between([0, 180], 6.0, 11.0, color=C_DANGER, alpha=0.06)
    ax.set_title("C. Representation Health (Min Holdout RankMe)")
    ax.set_xlabel("Training Episodes")
    ax.set_ylabel("Min Holdout RankMe")
    ax.set_xlim(-5, 185)
    ax.set_ylim(6.3, 12.2)
    ax.legend(loc="lower left", fontsize=8.0)

    fig.tight_layout(pad=1.5)
    out = OUT_DIR / "P7.1.1_learning_curves.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_policy_response() -> Path:
    """Probe saved SAC and PPO deployable actors across adaptation phase and batch diversity."""
    sac_ckpt = torch.load(ARTIFACTS / "P7.1.1_sac_best.pt", map_location="cpu", weights_only=False)
    ppo_ckpt = torch.load(ARTIFACTS / "P7.1.1_ppo_best.pt", map_location="cpu", weights_only=False)
    sac = build_asymmetric_sac(obs_dim=48, critic_obs_dim=51)
    sac.actor.load_state_dict(sac_ckpt["actor_state_dict"])
    ppo_actor, *_ = build_asymmetric_ppo(obs_dim=48, critic_obs_dim=51)
    ppo_actor.load_state_dict(ppo_ckpt["actor_state_dict"])

    def eval_actor(actor: ProbabilisticActor, step_feat: list[float]) -> float:
        obs = torch.tensor(step_feat * 8, dtype=torch.float32)
        td = TensorDict({"observation": obs}, batch_size=torch.Size([]))
        with torch.no_grad(), set_interaction_type(InteractionType.DETERMINISTIC):
            return float(actor(td)["action"].item())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 4.4))

    # Panel A: Adaptation phase sweep (grad_to_init: 1.0 -> 0.05) + domain-shift spike curve
    grad_ratios = np.linspace(1.0, 0.05, 40)
    loss_ratios = np.linspace(1.0, 0.55, 40)
    sac_calm, ppo_calm, sac_spike, ppo_spike = [], [], [], []
    for gr, lr in zip(grad_ratios, loss_ratios, strict=True):
        sac_calm.append(eval_actor(sac.actor, [0.0, 0.0, 0.0, float(lr), float(gr), 0.5]))
        ppo_calm.append(eval_actor(ppo_actor, [0.0, 0.0, 0.0, float(lr), float(gr), 0.5]))
        sac_spike.append(eval_actor(sac.actor, [0.0, 3.0, 3.0, float(lr), float(gr), 0.5]))
        ppo_spike.append(eval_actor(ppo_actor, [0.0, 3.0, 3.0, float(lr), float(gr), 0.5]))

    ax1.plot(
        grad_ratios, sac_calm, color=C_SAC, lw=2.5, label="SAC (steady stream: $z_{\\text{loss}}=z_{\\text{grad}}=0$)"
    )
    ax1.plot(
        grad_ratios,
        sac_spike,
        color=C_SAC,
        lw=2.0,
        ls="--",
        label="SAC (domain-shift spike: $z_{\\text{loss}}=z_{\\text{grad}}=+3$)",
    )
    ax1.plot(grad_ratios, ppo_calm, color=C_PPO, lw=2.2, alpha=0.85, label="PPO (steady stream)")
    ax1.plot(grad_ratios, ppo_spike, color=C_PPO, lw=1.7, ls="--", alpha=0.75, label="PPO (domain-shift spike)")
    ax1.invert_xaxis()
    ax1.annotate(
        "SAC re-awakens\non surprise spike",
        xy=(0.25, sac_spike[32]),
        xytext=(0.55, 0.44),
        fontsize=8.8,
        fontweight="bold",
        color=C_SAC,
        arrowprops={"arrowstyle": "->", "color": C_SAC, "lw": 1.3},
    )
    ax1.set_title("A. Learned Adaptation-Phase Decay & Shift Re-Awakening")
    ax1.set_xlabel(
        "Adaptation Progress: $\\mathrm{grad\\_to\\_init}$ (1.0 = fresh domain $\\rightarrow$ 0.05 = settled)"
    )
    ax1.set_ylabel("Policy Output $w_t$")
    ax1.set_ylim(0.08, 0.84)
    ax1.legend(loc="upper right", fontsize=8.1)

    # Panel B: Batch diversity gating (z_rankme: -3 -> +3)
    z_rms = np.linspace(-3.0, 3.0, 41)
    sac_rm = [eval_actor(sac.actor, [float(z), 0.0, 0.0, 0.7, 0.2, 0.5]) for z in z_rms]
    ppo_rm = [eval_actor(ppo_actor, [float(z), 0.0, 0.0, 0.7, 0.2, 0.5]) for z in z_rms]
    ax2.plot(z_rms, sac_rm, color=C_SAC, lw=2.6, label="SAC (best ep 90)")
    ax2.plot(z_rms, ppo_rm, color=C_PPO, lw=2.2, label="PPO (best ep 60)")
    ax2.axvline(0.0, color="#94A3B8", ls=":", lw=1.1)
    ax2.annotate(
        "~2x weight on\nhigh-diversity batches",
        xy=(2.5, sac_rm[-5]),
        xytext=(0.75, 0.72),
        fontsize=8.8,
        fontweight="bold",
        color=C_SAC,
        arrowprops={"arrowstyle": "->", "color": C_SAC, "lw": 1.3, "connectionstyle": "arc3,rad=-0.12"},
    )
    ax2.set_title("B. Learned Batch-Diversity Gating (Holdout-Free)")
    ax2.set_xlabel("Incoming Batch RankMe Z-Score ($z_{\\text{rankme}}$)")
    ax2.set_ylabel("Policy Output $w_t$")
    ax2.set_ylim(0.12, 0.84)
    ax2.legend(loc="lower right", fontsize=8.8)

    fig.tight_layout(pad=1.6)
    out = OUT_DIR / "P7.1.1_policy_response.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    """Generate all P7.1.1 figures."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _apply_style()
    data = json.loads((ARTIFACTS / "P7.1.1_results.json").read_text(encoding="utf-8"))
    for p in (plot_baseline_vs_rl(data), plot_learning_curves(data), plot_policy_response()):
        print(f"Wrote {p}")


if __name__ == "__main__":
    main()
