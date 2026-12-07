"""Generate publication-quality diagnostic plots for P7.2.0 from saved artifacts."""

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
OUT_DIR = ARTIFACTS / "P7.2.0"

# Cohesive, colorblind-friendly palette matching P7.1.1
C_STATIC = "#475569"
C_UNIF = "#D97706"
C_SAC = "#0F766E"
C_P711 = "#6366F1"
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


def plot_overshooting_and_regimes(data: dict[str, Any]) -> Path:
    """Plot (A) 11-point static inverted-U overshooting vs SAC and (B) Per-regime breakdown."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 4.9), gridspec_kw={"width_ratios": [1.15, 1.0]})

    # Panel A: 11-point static baseline curve vs SAC best & uniform
    ws = [round(0.1 * i, 1) for i in range(11)]
    static_r = [data["baselines"][f"w={w:.1f}"]["mean_reward"] for w in ws]

    ax1.plot(ws[1:], static_r[1:], color=C_STATIC, marker="o", lw=2.3, ms=6.2, label="Static constant $w$", zorder=2)
    ax1.scatter([0.0], [static_r[0]], color=C_STATIC, marker="o", s=38, alpha=0.5, zorder=2)
    ax1.plot([0.0, 0.1], [static_r[0], static_r[1]], color=C_STATIC, ls=":", lw=1.4, alpha=0.6, zorder=1)

    # Shaded overshooting zone w >= 0.4
    ax1.axvspan(0.4, 1.04, color=C_DANGER, alpha=0.055, zorder=0)
    ax1.text(0.73, 5.01, "Overshooting zone ($w > 0.4$)", ha="center", fontsize=8.8, color=C_DANGER, style="italic")

    unif = data["baselines"]["uniform"]
    ax1.scatter(
        [unif["mean_action"]],
        [unif["mean_reward"]],
        color=C_UNIF,
        marker="D",
        s=80,
        edgecolor="white",
        lw=1.2,
        zorder=4,
        label=f"Uniform $w \\sim U(0,1)$ ({unif['mean_reward']:+.3f})",
    )

    sac_best = data["sac"]["best_full_eval"]
    ax1.scatter(
        [sac_best["mean_action"]],
        [sac_best["mean_reward"]],
        color=C_SAC,
        marker="*",
        s=250,
        edgecolor="white",
        lw=1.0,
        zorder=6,
        label=f"SAC best (ep 120, {sac_best['mean_reward']:+.3f})",
    )

    w04 = data["baselines"]["w=0.4"]
    w05 = data["baselines"]["w=0.5"]
    w10 = data["baselines"]["w=1.0"]

    ax1.annotate(
        f"SAC best: {sac_best['mean_reward']:+.3f}\n(+{sac_best['mean_reward'] - w05['mean_reward']:.2f} vs w=0.5)",
        xy=(sac_best["mean_action"], sac_best["mean_reward"]),
        xytext=(0.56, 4.66),
        fontsize=8.8,
        fontweight="bold",
        color=C_SAC,
        arrowprops={"arrowstyle": "->", "color": C_SAC, "lw": 1.35, "connectionstyle": "arc3,rad=0.14"},
    )
    ax1.annotate(
        f"Static peak w=0.4\n({w04['mean_reward']:+.3f}, min RM=3.4)",
        xy=(0.4, w04["mean_reward"]),
        xytext=(0.04, 4.60),
        fontsize=8.5,
        color=C_STATIC,
        arrowprops={"arrowstyle": "->", "color": C_STATIC, "lw": 1.15, "connectionstyle": "arc3,rad=-0.12"},
    )
    ax1.annotate(
        f"w=1.0 overshoots\n({w10['mean_reward']:+.3f}, -0.55 vs peak)",
        xy=(1.0, w10["mean_reward"]),
        xytext=(0.62, 3.32),
        fontsize=8.6,
        fontweight="bold",
        color=C_DANGER,
        arrowprops={"arrowstyle": "->", "color": C_DANGER, "lw": 1.25, "connectionstyle": "arc3,rad=0.15"},
    )

    ax1.set_title("A. Full-Pass Static Overshooting Curve vs. SAC ($\\mathrm{lr}_0 = 5\\times 10^{-3}$)")
    ax1.set_xlabel("Mean Scaling Factor $\\bar{w}$ (Effective LR $= \\bar{w} \\times 5\\times 10^{-3}$)")
    ax1.set_ylabel("Mean Eval Reward $R$ (2 Seeds, 3 Regimes, $N_h=512$)")
    ax1.set_xlim(-0.04, 1.06)
    ax1.set_ylim(2.35, 5.18)
    ax1.legend(loc="lower right", fontsize=8.3)

    # Panel B: Per-regime grouped bar chart
    regimes = ["iid", "weather_blocked", "timeofday_blocked"]
    regime_labels = [
        "i.i.d.\n(mixed target)",
        "Weather-Blocked\n(target: timeofday)",
        "Time-of-Day-Blocked\n(target: weather)",
    ]
    series = [
        ("Static w=0.4", C_STATIC, [w04["by_regime"][r]["mean_reward"] for r in regimes]),
        ("Static w=0.5", C_MUTED, [w05["by_regime"][r]["mean_reward"] for r in regimes]),
        ("Uniform", C_UNIF, [unif["by_regime"][r]["mean_reward"] for r in regimes]),
        ("Static w=1.0", C_DANGER, [w10["by_regime"][r]["mean_reward"] for r in regimes]),
        ("SAC best (ep 120)", C_SAC, [sac_best["by_regime"][r]["mean_reward"] for r in regimes]),
    ]
    x = np.arange(len(regimes))
    width = 0.155
    for i, (label, color, vals) in enumerate(series):
        offset = (i - 2) * width
        bars = ax2.bar(x + offset, vals, width=width, color=color, label=label, edgecolor="white", lw=0.6)
        for b, val in zip(bars, vals, strict=True):
            if label in ("Static w=0.4", "Static w=1.0", "SAC best (ep 120)"):
                ax2.text(
                    b.get_x() + b.get_width() / 2,
                    val + 0.06,
                    f"{val:.2f}",
                    ha="center",
                    va="bottom",
                    fontsize=7.6,
                    fontweight="bold" if label.startswith("SAC") else "normal",
                    color=C_SAC if label.startswith("SAC") else "#1E293B",
                )

    ax2.annotate(
        "+0.24 above entire\n11-pt static grid",
        xy=(2 + 2 * width, sac_best["by_regime"]["timeofday_blocked"]["mean_reward"]),
        xytext=(1.78, 5.20),
        fontsize=8.4,
        fontweight="bold",
        color=C_SAC,
        ha="center",
        arrowprops={"arrowstyle": "->", "color": C_SAC, "lw": 1.25},
    )

    ax2.set_title("B. Per-Regime Full-Pass Eval Reward (2 Seeds)", pad=28)
    ax2.set_xticks(x)
    ax2.set_xticklabels(regime_labels, fontsize=9.2)
    ax2.set_ylabel("Mean Eval Reward $R$")
    ax2.set_ylim(0.0, 5.75)
    ax2.legend(loc="lower center", bbox_to_anchor=(0.5, 1.00), fontsize=8.0, ncol=5, frameon=False, columnspacing=0.8)

    fig.tight_layout(pad=1.6)
    out = OUT_DIR / "P7.2.0_overshooting_and_regimes.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_learning_and_alpha(data: dict[str, Any]) -> Path:
    """Plot (A) Seed-matched eval learning curve, (B) alpha floor & w pinning, (C) RankMe vs static w."""
    fig, axes = plt.subplots(1, 3, figsize=(14.6, 4.35))

    # Panel A: Periodic 1-seed evals (seed=9001) vs seed-9001 baselines (strictly apples-to-apples!)
    ax = axes[0]
    sac_ev = data["sac"]["evals"]
    ep_1seed = [e["episode"] for e in sac_ev if len({r["seed"] for r in e["runs"]}) == 1]
    r_1seed = [e["mean_reward"] for e in sac_ev if len({r["seed"] for r in e["runs"]}) == 1]

    # Also compute seed-9001 reward for ep=180
    ep180 = next(e for e in sac_ev if e["episode"] == 180)
    r_180_s1 = float(np.mean([r["total_reward"] for r in ep180["runs"] if r["seed"] == 9001]))
    ep_all = [*ep_1seed, 180]
    r_all_s1 = [*r_1seed, r_180_s1]

    def _s1_mean(entry: dict[str, Any]) -> float:
        return float(np.mean([r["total_reward"] for r in entry["runs"] if r["seed"] == 9001]))

    w04_s1 = _s1_mean(data["baselines"]["w=0.4"])
    w05_s1 = _s1_mean(data["baselines"]["w=0.5"])
    unif_s1 = _s1_mean(data["baselines"]["uniform"])
    w10_s1 = _s1_mean(data["baselines"]["w=1.0"])

    ax.axhline(w04_s1, color=C_STATIC, ls="--", lw=1.25, label=f"w=0.4 ({w04_s1:.2f})")
    ax.axhline(w05_s1, color=C_MUTED, ls="-.", lw=1.15, label=f"w=0.5 ({w05_s1:.2f})")
    ax.axhline(unif_s1, color=C_UNIF, ls=":", lw=1.35, label=f"uniform ({unif_s1:.2f})")
    ax.axhline(w10_s1, color=C_DANGER, ls="--", lw=1.1, alpha=0.8, label=f"w=1.0 ({w10_s1:.2f})")
    ax.plot(ep_all, r_all_s1, color=C_SAC, marker="o", lw=2.4, ms=6.2, label="SAC eval (seed 9001)")

    # Mark ep=120 best (beats w=0.4 on seed 9001!)
    ax.scatter(
        [120],
        [r_all_s1[ep_all.index(120)]],
        color=C_SAC,
        marker="*",
        s=200,
        edgecolor="white",
        lw=0.9,
        zorder=6,
    )
    ax.annotate(
        f"ep 120: +{r_all_s1[ep_all.index(120)]:.2f}\n(beats w=0.4)",
        xy=(120, r_all_s1[ep_all.index(120)]),
        xytext=(55, 4.53),
        fontsize=8.3,
        fontweight="bold",
        color=C_SAC,
        arrowprops={"arrowstyle": "->", "color": C_SAC, "lw": 1.2},
    )
    ax.set_title("A. Eval Reward Trajectory (Seed 9001)")
    ax.set_xlabel("Training Episodes (240 Steps Each)")
    ax.set_ylabel("Mean Eval Reward $R$ (3 Regimes)")
    ax.set_xlim(-6, 188)
    ax.set_ylim(3.55, 4.72)
    ax.legend(loc="lower right", fontsize=7.8, ncol=2)

    # Panel B: Alpha hitting the 0.05 floor + mean_w pinned near 0.50
    ax = axes[1]
    train_eps = data["sac"]["episodes"]
    eps_x = [e["episode"] for e in train_eps]
    alphas = [e["alpha"] for e in train_eps]
    ws_train = [e["mean_action"] for e in train_eps]
    # 6-episode rolling mean for w_train
    w_roll = np.convolve(ws_train, np.ones(6) / 6.0, mode="valid")
    x_roll = eps_x[5:]

    l1 = ax.plot(eps_x, alphas, color=C_DANGER, lw=2.2, label="Entropy temp $\\alpha$")
    ax.axhline(0.05, color=C_DANGER, ls=":", lw=1.2, alpha=0.75)
    ax.text(68, 0.060, "Floor $\\alpha_{\\min} = 0.05$ (hit at ep 42)", fontsize=8.0, color=C_DANGER)
    ax.set_title("B. $\\alpha$ Floor vs. Action Mean $\\bar{w}$")
    ax.set_xlabel("Training Episodes")
    ax.set_ylabel("SAC Temperature $\\alpha$", color=C_DANGER)
    ax.tick_params(axis="y", labelcolor=C_DANGER)
    ax.set_ylim(0.0, 0.225)
    ax.set_xlim(0, 184)

    ax_r = ax.twinx()
    ax_r.spines["top"].set_visible(False)
    ax_r.grid(False)
    l2 = ax_r.plot(x_roll, w_roll, color=C_SAC, lw=2.0, alpha=0.9, label="Train $\\bar{w}$ (6-ep MA)")
    ev_x = [e["episode"] for e in sac_ev]
    ev_w = [e["mean_action"] for e in sac_ev]
    l3 = ax_r.plot(ev_x, ev_w, color="#0D9488", marker="o", ms=4.8, ls="--", lw=1.5, label="Eval $\\bar{w}$")
    ax_r.set_ylabel("Mean Scaling Action $\\bar{w}$", color=C_SAC)
    ax_r.tick_params(axis="y", labelcolor=C_SAC)
    ax_r.set_ylim(0.35, 0.62)

    lines = l1 + l2 + l3
    labels = [str(line.get_label()) for line in lines]
    ax.legend(lines, labels, loc="upper right", fontsize=7.9)

    # Panel C: Min Holdout RankMe across static grid vs SAC best
    ax = axes[2]
    ws = [round(0.1 * i, 1) for i in range(11)]
    rms = [data["baselines"][f"w={w:.1f}"]["mean_min_rankme"] for w in ws]
    ax.plot(ws[1:], rms[1:], color=C_STATIC, marker="o", lw=2.2, ms=5.8, label="Static constant $w$")
    ax.axhline(11.0, color=C_DANGER, ls="--", lw=1.2, label="Collapse floor $R_{\\min}=11.0$")
    ax.fill_between([0.05, 1.05], 0.0, 11.0, color=C_DANGER, alpha=0.06)

    sac_best = data["sac"]["best_full_eval"]
    ax.scatter(
        [sac_best["mean_action"]],
        [sac_best["mean_min_rankme"]],
        color=C_SAC,
        marker="*",
        s=210,
        edgecolor="white",
        lw=0.9,
        zorder=6,
        label=f"SAC best (RM={sac_best['mean_min_rankme']:.1f})",
    )
    ax.annotate(
        "Only w=0.1 stays\nabove $R_{\\min}=11.0$",
        xy=(0.1, rms[1]),
        xytext=(0.24, 9.2),
        fontsize=8.2,
        color=C_STATIC,
        arrowprops={"arrowstyle": "->", "color": C_STATIC, "lw": 1.15},
    )
    ax.set_title("C. Representation Health (Min RankMe)")
    ax.set_xlabel("Mean Scaling Factor $\\bar{w}$")
    ax.set_ylabel("Min Holdout RankMe")
    ax.set_xlim(0.05, 1.05)
    ax.set_ylim(1.5, 14.8)
    ax.legend(loc="upper right", fontsize=8.0)

    fig.tight_layout(pad=1.5)
    out = OUT_DIR / "P7.2.0_learning_and_alpha.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_policy_response_diagnosis() -> Path:
    """Compare P7.2.0 SAC vs P7.1.1 SAC response surfaces & feature sensitivities."""
    p720_ckpt = torch.load(ARTIFACTS / "P7.2.0_sac_best.pt", map_location="cpu", weights_only=False)
    p711_ckpt = torch.load(ARTIFACTS / "P7.1.1_sac_best.pt", map_location="cpu", weights_only=False)

    sac_720 = build_asymmetric_sac(obs_dim=48, critic_obs_dim=51, min_alpha=0.05)
    sac_720.actor.load_state_dict(p720_ckpt["actor_state_dict"])
    sac_720.actor.eval()

    sac_711 = build_asymmetric_sac(obs_dim=48, critic_obs_dim=51, min_alpha=None)
    sac_711.actor.load_state_dict(p711_ckpt["actor_state_dict"])
    sac_711.actor.eval()

    def eval_actor(actor: ProbabilisticActor, step_feat: list[float]) -> tuple[float, float]:
        obs = torch.tensor(step_feat * 8, dtype=torch.float32)
        td = TensorDict({"observation": obs}, batch_size=torch.Size([]))
        with torch.no_grad(), set_interaction_type(InteractionType.DETERMINISTIC):
            out = actor(td)
            return float(out["action"].item()), float(out["scale"].item())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 4.45), gridspec_kw={"width_ratios": [1.1, 1.0]})

    # Panel A: Batch-loss & RankMe modulation (P7.2.0 vs P7.1.1) showing entropy-floor compression
    zs = np.linspace(-3.0, 3.0, 41)
    p720_zloss = [eval_actor(sac_720.actor, [0.0, float(z), 0.0, 0.6, 0.5, 0.5])[0] for z in zs]
    p720_zrm = [eval_actor(sac_720.actor, [float(z), 0.0, 0.0, 0.6, 0.5, 0.5])[0] for z in zs]
    p711_zrm = [eval_actor(sac_711.actor, [float(z), 0.0, 0.0, 0.7, 0.2, 0.5])[0] for z in zs]

    ax1.axhline(0.5, color=C_MUTED, ls=":", lw=1.2, label="TanhNormal max-entropy center (0.50)")
    ax1.plot(zs, p720_zloss, color=C_SAC, lw=2.5, label="P7.2.0 SAC vs $z_{\\text{loss}}$ (outlier damping)")
    ax1.plot(zs, p720_zrm, color=C_SAC, lw=2.0, ls="--", label="P7.2.0 SAC vs $z_{\\text{rankme}}$")
    ax1.plot(
        zs,
        p711_zrm,
        color=C_P711,
        lw=2.2,
        alpha=0.85,
        label="P7.1.1 SAC vs $z_{\\text{rankme}}$ (unfloored $\\alpha$)",
    )

    ax1.annotate(
        "P7.2.0 compressed near 0.50\n($\\sigma \\approx 0.87$ under $\\alpha_{\\min}=0.05$)",
        xy=(1.0, 0.495),
        xytext=(0.65, 0.24),
        fontsize=8.3,
        fontweight="bold",
        color=C_DANGER,
        arrowprops={"arrowstyle": "->", "color": C_DANGER, "lw": 1.2, "connectionstyle": "arc3,rad=-0.16"},
    )
    ax1.set_title("A. Entropy-Floor Compression: P7.2.0 vs. P7.1.1 SAC")
    ax1.set_xlabel("Online Feature Z-Score ($z_{\\text{loss}}$ or $z_{\\text{rankme}}$)")
    ax1.set_ylabel("Deterministic Policy Output $w_t$")
    ax1.set_ylim(0.14, 0.84)
    ax1.legend(loc="upper right", fontsize=8.0)

    # Panel B: Single-feature sensitivity bar chart for P7.2.0_sac_best.pt
    base = [0.0, 0.0, 0.0, 0.6, 0.5, 0.5]
    specs = [
        ("Batch Loss\n($z_{\\text{loss}}: -2 \\to +2$)", 1, -2.0, 2.0),
        ("Batch Diversity\n($z_{\\text{rankme}}: -2 \\to +2$)", 0, -2.0, 2.0),
        ("Grad Phase Ratio\n(grad_to_init: $0.2 \\to 1.2$)", 4, 0.2, 1.2),
        ("Batch Grad Spike\n($z_{\\text{grad}}: -2 \\to +2$)", 2, -2.0, 2.0),
        ("Prev Action\n(prev_w: $0.1 \\to 0.9$)", 5, 0.1, 0.9),
        ("Loss Phase Ratio\n(loss_to_init: $0.2 \\to 1.2$)", 3, 0.2, 1.2),
    ]
    labels, deltas = [], []
    for lbl, idx, lo_v, hi_v in specs:
        lo, hi = base.copy(), base.copy()
        lo[idx] = lo_v
        hi[idx] = hi_v
        w_lo, _ = eval_actor(sac_720.actor, lo)
        w_hi, _ = eval_actor(sac_720.actor, hi)
        labels.append(lbl)
        deltas.append(w_hi - w_lo)

    y = np.arange(len(labels))[::-1]
    colors = [C_DANGER if d < 0 else C_SAC for d in deltas]
    bars = ax2.barh(y, deltas, height=0.58, color=colors, edgecolor="white", lw=0.8)
    ax2.axvline(0.0, color="#334155", lw=1.0)
    for b, d in zip(bars, deltas, strict=True):
        pad = 0.005 if d >= 0 else -0.005
        ha = "left" if d >= 0 else "right"
        ax2.text(
            d + pad,
            b.get_y() + b.get_height() / 2,
            f"{d:+.3f}",
            va="center",
            ha=ha,
            fontsize=8.8,
            fontweight="bold",
        )

    ax2.set_title("B. P7.2.0 SAC Best Feature Sensitivities ($\\Delta w_t$)")
    ax2.set_yticks(y)
    ax2.set_yticklabels(labels, fontsize=8.8)
    ax2.set_xlabel("Action Shift $\\Delta w_t = w(\\text{high}) - w(\\text{low})$")
    ax2.set_xlim(-0.195, 0.115)

    fig.tight_layout(pad=1.6)
    out = OUT_DIR / "P7.2.0_policy_response_diagnosis.png"
    fig.savefig(out, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return out


def main() -> None:
    """Generate all P7.2.0 figures."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    _apply_style()
    data = json.loads((ARTIFACTS / "P7.2.0_results.json").read_text(encoding="utf-8"))
    for p in (
        plot_overshooting_and_regimes(data),
        plot_learning_and_alpha(data),
        plot_policy_response_diagnosis(),
    ):
        print(f"Wrote {p}")


if __name__ == "__main__":
    main()
