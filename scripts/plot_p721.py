"""Generate publication-quality diagnostic plots for P7.2.1 (min_alpha ablation + untouched val)."""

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

from cafl4ds.rl.sac import build_asymmetric_sac

ARTIFACTS = Path("docs/experiments/phase7/artifacts")
OUT_DIR = ARTIFACTS / "P7.2.1"

C_STATIC = "#475569"
C_UNIF = "#D97706"
C_P720 = "#0F766E"  # teal: P7.2.0 (min_alpha=0.05)
C_P721 = "#7C3AED"  # violet: P7.2.1 (min_alpha=0.003)
C_DANGER = "#DC2626"
C_MUTED = "#94A3B8"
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
            "legend.framealpha": 0.94,
            "legend.edgecolor": "#E2E8F0",
        }
    )


def plot_train_and_val_generalization(d720: dict[str, Any], d721: dict[str, Any]) -> Path:
    """Plot (A) Full 61k train eval and (B) Zero-shot untouched 8.8k val split generalization."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.95))

    # Panel A: Full 61k train pass (240 steps)
    ws = [round(0.1 * i, 1) for i in range(11)]
    static_r = [d721["baselines"][f"w={w:.1f}"]["mean_reward"] for w in ws]
    ax1.plot(ws[1:], static_r[1:], color=C_STATIC, marker="o", lw=2.2, ms=5.8, label="Static constant $w$", zorder=2)
    ax1.axvspan(0.4, 1.05, color=C_DANGER, alpha=0.05, zorder=0)
    ax1.text(0.73, 5.02, "Overshooting zone ($w > 0.4$)", ha="center", fontsize=8.6, color=C_DANGER, style="italic")

    unif = d721["baselines"]["uniform"]
    ax1.scatter(
        [unif["mean_action"]],
        [unif["mean_reward"]],
        color=C_UNIF,
        marker="D",
        s=72,
        edgecolor="white",
        lw=1.1,
        zorder=4,
        label=f"Uniform ({unif['mean_reward']:+.3f})",
    )
    b720 = d720["sac"]["best_full_eval"]
    b721 = d721["sac"]["best_full_eval"]
    ax1.scatter(
        [b720["mean_action"]],
        [b720["mean_reward"]],
        color=C_P720,
        marker="*",
        s=240,
        edgecolor="white",
        lw=1.0,
        zorder=6,
        label=f"P7.2.0 SAC $\\alpha_{{\\min}}=0.05$ ({b720['mean_reward']:+.3f})",
    )
    ax1.scatter(
        [b721["mean_action"]],
        [b721["mean_reward"]],
        color=C_P721,
        marker="s",
        s=82,
        edgecolor="white",
        lw=1.1,
        zorder=5,
        label=f"P7.2.1 SAC $\\alpha_{{\\min}}=0.003$ ({b721['mean_reward']:+.3f})",
    )
    ax1.annotate(
        f"P7.2.0: {b720['mean_reward']:+.3f}\n(#1 overall)",
        xy=(b720["mean_action"], b720["mean_reward"]),
        xytext=(0.58, 4.66),
        fontsize=8.6,
        fontweight="bold",
        color=C_P720,
        arrowprops={"arrowstyle": "->", "color": C_P720, "lw": 1.3, "connectionstyle": "arc3,rad=0.12"},
    )
    ax1.annotate(
        f"P7.2.1: {b721['mean_reward']:+.3f}\n(mean w={b721['mean_action']:.2f})",
        xy=(b721["mean_action"], b721["mean_reward"]),
        xytext=(0.04, 3.68),
        fontsize=8.5,
        fontweight="bold",
        color=C_P721,
        arrowprops={"arrowstyle": "->", "color": C_P721, "lw": 1.25, "connectionstyle": "arc3,rad=-0.12"},
    )
    ax1.set_title("A. Full 61k Train Pass (240 Steps, 2 Seeds)")
    ax1.set_xlabel("Mean Scaling Factor $\\bar{w}$ (Effective LR $= \\bar{w} \\times 5\\times 10^{-3}$)")
    ax1.set_ylabel("Mean Eval Reward $R$ (3 Regimes, $N_h=512$)")
    ax1.set_xlim(0.02, 1.06)
    ax1.set_ylim(2.40, 5.18)
    ax1.legend(loc="lower right", fontsize=8.0)

    # Panel B: Clean untouched 8.8k validation split (33 steps, zero training overlap!)
    val = d721["val_eval"]
    val_ws = [0.1, 0.2, 0.4, 0.6, 0.8, 1.0]
    val_r = [val[f"w={w:.1f}"]["mean_reward"] for w in val_ws]
    ax2.plot(val_ws, val_r, color=C_STATIC, marker="o", lw=2.2, ms=6.0, label="Static constant $w$", zorder=2)
    ax2.axvspan(0.4, 1.05, color=C_DANGER, alpha=0.05, zorder=0)
    ax2.text(0.73, 4.30, "Overshooting zone ($w > 0.4$)", ha="center", fontsize=8.6, color=C_DANGER, style="italic")

    v_unif = val["uniform"]
    v_720 = val["p720_sac_best"]
    v_721 = val["sac_best"]
    ax2.scatter(
        [v_unif["mean_action"]],
        [v_unif["mean_reward"]],
        color=C_UNIF,
        marker="D",
        s=72,
        edgecolor="white",
        lw=1.1,
        zorder=4,
        label=f"Uniform ({v_unif['mean_reward']:+.3f})",
    )
    ax2.scatter(
        [v_720["mean_action"]],
        [v_720["mean_reward"]],
        color=C_P720,
        marker="*",
        s=250,
        edgecolor="white",
        lw=1.0,
        zorder=6,
        label=f"P7.2.0 SAC zero-shot ({v_720['mean_reward']:+.3f})",
    )
    ax2.scatter(
        [v_721["mean_action"]],
        [v_721["mean_reward"]],
        color=C_P721,
        marker="s",
        s=82,
        edgecolor="white",
        lw=1.1,
        zorder=5,
        label=f"P7.2.1 SAC zero-shot ({v_721['mean_reward']:+.3f})",
    )
    ax2.annotate(
        f"P7.2.0: {v_720['mean_reward']:+.3f}\n(beats ALL static zero-shot!)",
        xy=(v_720["mean_action"], v_720["mean_reward"]),
        xytext=(0.48, 4.08),
        fontsize=8.5,
        fontweight="bold",
        color=C_P720,
        arrowprops={"arrowstyle": "->", "color": C_P720, "lw": 1.3, "connectionstyle": "arc3,rad=0.14"},
    )
    ax2.annotate(
        f"w=1.0 overshoots\n({val['w=1.0']['mean_reward']:+.3f}, -0.38)",
        xy=(1.0, val["w=1.0"]["mean_reward"]),
        xytext=(0.68, 3.16),
        fontsize=8.4,
        fontweight="bold",
        color=C_DANGER,
        arrowprops={"arrowstyle": "->", "color": C_DANGER, "lw": 1.2, "connectionstyle": "arc3,rad=0.15"},
    )
    ax2.set_title("B. Untouched 8.8k Val Split (33 Steps, Zero-Shot)")
    ax2.set_xlabel("Mean Scaling Factor $\\bar{w}$ (Effective LR $= \\bar{w} \\times 5\\times 10^{-3}$)")
    ax2.set_ylabel("Mean Eval Reward $R$ (3 Regimes, $N_h=512$)")
    ax2.set_xlim(0.02, 1.06)
    ax2.set_ylim(2.25, 4.44)
    ax2.legend(loc="lower right", fontsize=8.0)

    fig.tight_layout(pad=1.6)
    out = OUT_DIR / "P7.2.1_train_and_val_generalization.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_ablation_decomposition(d720: dict[str, Any], d721: dict[str, Any]) -> Path:
    """Plot (A) Seed-9001 eval trajectories, (B) alpha & w dynamics, (C) exact reward decomposition."""
    fig, axes = plt.subplots(1, 3, figsize=(14.8, 4.45))

    def _s1_curve(d: dict[str, Any]) -> tuple[list[int], list[float]]:
        eps, rs = [], []
        for ev in d["sac"]["evals"]:
            s1 = [r["total_reward"] for r in ev["runs"] if r["seed"] == 9001]
            eps.append(int(ev["episode"]))
            rs.append(float(np.mean(s1)))
        return eps, rs

    # Panel A: Seed-9001 apples-to-apples trajectories
    ax = axes[0]
    e720, r720 = _s1_curve(d720)
    e721, r721 = _s1_curve(d721)
    w04_s1 = float(np.mean([r["total_reward"] for r in d721["baselines"]["w=0.4"]["runs"] if r["seed"] == 9001]))
    w10_s1 = float(np.mean([r["total_reward"] for r in d721["baselines"]["w=1.0"]["runs"] if r["seed"] == 9001]))
    ax.axhline(w04_s1, color=C_STATIC, ls="--", lw=1.2, label=f"w=0.4 ({w04_s1:.2f})")
    ax.axhline(w10_s1, color=C_DANGER, ls=":", lw=1.2, label=f"w=1.0 ({w10_s1:.2f})")
    ax.plot(e720, r720, color=C_P720, marker="o", lw=2.3, ms=5.8, label="P7.2.0 ($\\alpha_{\\min}=0.05$)")
    ax.plot(e721, r721, color=C_P721, marker="s", lw=2.1, ms=5.4, label="P7.2.1 ($\\alpha_{\\min}=0.003$)")
    ax.set_title("A. Eval Reward Trajectory (Seed 9001)")
    ax.set_xlabel("Training Episodes")
    ax.set_ylabel("Mean Eval Reward $R$")
    ax.set_xlim(-6, 188)
    ax.set_ylim(3.55, 4.65)
    ax.legend(loc="lower right", fontsize=8.0)

    # Panel B: Alpha & eval mean_w comparison
    ax = axes[1]
    ex = [e["episode"] for e in d720["sac"]["episodes"]]
    a720 = [e["alpha"] for e in d720["sac"]["episodes"]]
    a721 = [e["alpha"] for e in d721["sac"]["episodes"]]
    l1 = ax.plot(ex, a720, color=C_P720, lw=2.0, ls=":", label="P7.2.0 $\\alpha$ (floor 0.05)")
    l2 = ax.plot(ex, a721, color=C_P721, lw=2.0, ls=":", label="P7.2.1 $\\alpha$ (floor 0.003)")
    ax.set_title("B. Temperature $\\alpha$ & Eval Mean Action $\\bar{w}$")
    ax.set_xlabel("Training Episodes")
    ax.set_ylabel("SAC Temperature $\\alpha$ (dotted)")
    ax.set_ylim(-0.005, 0.22)
    ax.set_xlim(0, 184)

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.grid(False)
    ev_x = [e["episode"] for e in d720["sac"]["evals"]]
    l3 = ax_r.plot(
        ev_x,
        [e["mean_action"] for e in d720["sac"]["evals"]],
        color=C_P720,
        marker="o",
        ms=5,
        lw=2.2,
        label="P7.2.0 eval $\\bar{w}$",
    )
    l4 = ax_r.plot(
        ev_x,
        [e["mean_action"] for e in d721["sac"]["evals"]],
        color=C_P721,
        marker="s",
        ms=5,
        lw=2.2,
        label="P7.2.1 eval $\\bar{w}$",
    )
    ax_r.set_ylabel("Eval Mean Action $\\bar{w}$ (solid)")
    ax_r.set_ylim(0.25, 0.62)

    lines = l1 + l2 + l3 + l4
    ax.legend(lines, [str(ln.get_label()) for ln in lines], loc="upper right", fontsize=7.6)

    # Panel C: Exact Telescoping Reward Decomposition (Probe Gain vs Final RankMe Penalty)
    ax = axes[2]
    entries = [
        ("Static\nw=0.4", d721["baselines"]["w=0.4"], C_STATIC),
        ("Static\nw=1.0", d721["baselines"]["w=1.0"], C_DANGER),
        ("P7.2.0\n($\\alpha_{\\min}=.05$)", d720["sac"]["best_full_eval"], C_P720),
        ("P7.2.1\n($\\alpha_{\\min}=.003$)", d721["sac"]["best_full_eval"], C_P721),
    ]
    labels = [e[0] for e in entries]
    probe_terms = [10.0 * e[1]["mean_norm_delta_loss"] for e in entries]
    net_rewards = [e[1]["mean_reward"] for e in entries]
    rm_penalties = [net - pr for net, pr in zip(net_rewards, probe_terms, strict=True)]
    fin_rms = [float(np.mean([r["final_rankme"] for r in e[1]["runs"]])) for e in entries]

    x = np.arange(len(entries))
    w = 0.28
    b1 = ax.bar(x - w, probe_terms, width=w, color="#0284C7", alpha=0.88, label="Probe gain ($10\\,\\Delta L/L_0$)")
    b2 = ax.bar(x, rm_penalties, width=w, color=C_DANGER, alpha=0.82, label="Final RM penalty ($2\\,\\Phi(R_T)$)")
    b3 = ax.bar(x + w, net_rewards, width=w, color=[e[2] for e in entries], edgecolor="white", label="Net reward $R$")
    ax.axhline(0.0, color="#334155", lw=0.9)

    for bar, val in zip(b1, probe_terms, strict=True):
        ax.text(bar.get_x() + bar.get_width() / 2, val + 0.08, f"+{val:.2f}", ha="center", va="bottom", fontsize=7.4)
    for bar, val, frm in zip(b2, rm_penalties, fin_rms, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val - 0.10,
            f"{val:.2f}\n(RM {frm:.1f})",
            ha="center",
            va="top",
            fontsize=6.9,
            color=C_DANGER,
        )
    for bar, val in zip(b3, net_rewards, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            val + 0.08,
            f"{val:.2f}",
            ha="center",
            va="bottom",
            fontsize=7.6,
            fontweight="bold",
        )

    ax.set_title("C. Telescoping Reward Decomposition")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.4)
    ax.set_ylabel("Reward Component")
    ax.set_ylim(-2.15, 7.65)
    ax.legend(loc="upper center", ncol=2, fontsize=7.4, columnspacing=0.9)

    fig.tight_layout(pad=1.5)
    out = OUT_DIR / "P7.2.1_ablation_decomposition.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_policy_overfitting_probe() -> Path:
    """Compare P7.2.0 (regularized) vs P7.2.1 (low-alpha overfit) counterfactual actor responses."""
    c720 = torch.load(ARTIFACTS / "P7.2.0_sac_best.pt", map_location="cpu", weights_only=False)
    c721 = torch.load(ARTIFACTS / "P7.2.1_sac_best.pt", map_location="cpu", weights_only=False)

    sac_720 = build_asymmetric_sac(obs_dim=48, critic_obs_dim=51, min_alpha=0.05)
    sac_720.actor.load_state_dict(c720["actor_state_dict"])
    sac_720.actor.eval()

    sac_721 = build_asymmetric_sac(obs_dim=48, critic_obs_dim=51, min_alpha=0.003)
    sac_721.actor.load_state_dict(c721["actor_state_dict"])
    sac_721.actor.eval()

    def eval_actor(actor: ProbabilisticActor, step_feat: list[float]) -> float:
        obs = torch.tensor(step_feat * 8, dtype=torch.float32)
        td = TensorDict({"observation": obs}, batch_size=torch.Size([]))
        with torch.no_grad(), set_interaction_type(InteractionType.DETERMINISTIC):
            return float(actor(td)["action"].item())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.55), gridspec_kw={"width_ratios": [1.08, 1.0]})

    # Panel A: Counterfactual batch-diversity & surprise sweeps
    zs = np.linspace(-3.0, 3.0, 41)
    p720_rm = [eval_actor(sac_720.actor, [float(z), 0.0, 0.0, 0.6, 0.5, 0.5]) for z in zs]
    p721_rm = [eval_actor(sac_721.actor, [float(z), 0.0, 0.0, 0.6, 0.5, 0.5]) for z in zs]
    p720_sp = [eval_actor(sac_720.actor, [0.0, float(z), float(z), 0.4, 0.3, 0.5]) for z in zs]
    p721_sp = [eval_actor(sac_721.actor, [0.0, float(z), float(z), 0.4, 0.3, 0.5]) for z in zs]

    ax1.plot(zs, p720_rm, color=C_P720, lw=2.4, label="P7.2.0 vs $z_{\\text{rankme}}$ (healthy +slope)")
    ax1.plot(
        zs,
        p720_sp,
        color=C_P720,
        lw=1.8,
        ls="--",
        label="P7.2.0 vs surprise ($z_{\\text{loss}}=z_{\\text{grad}}$)",
    )
    ax1.plot(zs, p721_rm, color=C_P721, lw=2.4, label="P7.2.1 vs $z_{\\text{rankme}}$ (inverted!)")
    ax1.plot(zs, p721_sp, color=C_P721, lw=1.8, ls="--", label="P7.2.1 vs surprise ($0.94 \\to 0.05$)")

    ax1.annotate(
        "P7.2.1 pushes w=0.94 on\nlow-loss redundant batches",
        xy=(-2.0, eval_actor(sac_721.actor, [0.0, -2.0, -2.0, 0.4, 0.3, 0.5])),
        xytext=(-1.45, 0.86),
        fontsize=8.2,
        fontweight="bold",
        color=C_P721,
        arrowprops={"arrowstyle": "->", "color": C_P721, "lw": 1.2},
    )
    ax1.annotate(
        "P7.2.1 drops w to 0.02\non diverse batches\n(hurts RankMe)",
        xy=(2.75, p721_rm[-2]),
        xytext=(1.35, 0.25),
        fontsize=8.1,
        fontweight="bold",
        color=C_DANGER,
        arrowprops={"arrowstyle": "->", "color": C_DANGER, "lw": 1.2, "connectionstyle": "arc3,rad=0.14"},
    )
    ax1.set_title("A. Why $\\alpha_{\\min}=0.003$ Overfit vs. $\\alpha_{\\min}=0.05$")
    ax1.set_xlabel("Online Feature Z-Score ($z_{\\text{rankme}}$ or $z_{\\text{loss}}=z_{\\text{grad}}$)")
    ax1.set_ylabel("Deterministic Policy Output $w_t$")
    ax1.set_ylim(-0.02, 1.04)
    ax1.legend(loc="upper right", fontsize=7.9)

    # Panel B: Side-by-side feature sensitivity comparison
    base = [0.0, 0.0, 0.0, 0.6, 0.5, 0.5]
    specs = [
        ("Loss Phase\n(loss_to_init)", 3, 0.2, 1.2),
        ("Batch Grad\n($z_{\\text{grad}}$)", 2, -2.0, 2.0),
        ("Batch Diversity\n($z_{\\text{rankme}}$)", 0, -2.0, 2.0),
        ("Batch Loss\n($z_{\\text{loss}}$)", 1, -2.0, 2.0),
        ("Grad Phase\n(grad_to_init)", 4, 0.2, 1.2),
        ("Prev Action\n(prev_w)", 5, 0.1, 0.9),
    ]
    labels, d720_vals, d721_vals = [], [], []
    for lbl, idx, lo_v, hi_v in specs:
        lo, hi = base.copy(), base.copy()
        lo[idx] = lo_v
        hi[idx] = hi_v
        labels.append(lbl)
        d720_vals.append(eval_actor(sac_720.actor, hi) - eval_actor(sac_720.actor, lo))
        d721_vals.append(eval_actor(sac_721.actor, hi) - eval_actor(sac_721.actor, lo))

    y = np.arange(len(labels))[::-1]
    h = 0.34
    b1 = ax2.barh(y + h / 2, d720_vals, height=h, color=C_P720, label="P7.2.0 ($\\alpha_{\\min}=0.05$)")
    b2 = ax2.barh(y - h / 2, d721_vals, height=h, color=C_P721, label="P7.2.1 ($\\alpha_{\\min}=0.003$)")
    ax2.axvline(0.0, color="#334155", lw=1.0)
    for bars, vals in ((b1, d720_vals), (b2, d721_vals)):
        for b, d in zip(bars, vals, strict=True):
            pad = 0.007 if d >= 0 else -0.007
            ha = "left" if d >= 0 else "right"
            ax2.text(d + pad, b.get_y() + b.get_height() / 2, f"{d:+.2f}", va="center", ha=ha, fontsize=7.6)

    ax2.set_title("B. Feature Sensitivity Shift ($\\Delta w_t$: High $-$ Low)")
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=8.8)
    ax2.set_xlabel("Action Shift $\\Delta w_t$")
    ax2.set_xlim(-0.31, 0.33)
    ax2.legend(loc="lower right", fontsize=8.2)

    fig.tight_layout(pad=1.6)
    out = OUT_DIR / "P7.2.1_policy_overfitting_probe.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    """Generate all P7.2.1 figures."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _apply_style()
    d720 = json.loads((ARTIFACTS / "P7.2.0_results.json").read_text(encoding="utf-8"))
    d721 = json.loads((ARTIFACTS / "P7.2.1_results.json").read_text(encoding="utf-8"))
    for p in (
        plot_train_and_val_generalization(d720, d721),
        plot_ablation_decomposition(d720, d721),
        plot_policy_overfitting_probe(),
    ):
        print(f"Wrote {p}")


if __name__ == "__main__":
    main()
