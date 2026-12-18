"""Build a ~10-minute (10-slide, 16:9 PDF) presentation on the state of Phase 7 research.

Structure:
- Slides 1-4: Motivation & how the holdout-free asymmetric RL approach works (visual diagrams, 0 cluttered charts).
- Slides 5-9: Core empirical story (max 1 high-signal figure per slide: P7.2.0, P7.2.1 ablation, P7.2.1 trajectories,
  P7.3.0 falsification, P7.4.0 CIFAR-100).
- Slide 10: Honest scorecard & concrete next pillars (P7.3.1 & P7.3.2).
"""
# ruff: noqa: D103, E501

from __future__ import annotations

from pathlib import Path

import matplotlib.image as mpimg
import matplotlib.patches as patches
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages

ART = Path("docs/experiments/phase7/artifacts")
OUT_DIR = Path("outputs/phase7_slides")
OUT_DIR.mkdir(parents=True, exist_ok=True)
OUT_PDF = OUT_DIR / "Phase7_State_of_Research.pdf"

# cafl4ds presentation palette (matched to M6.4.x deck)
C = {
    "paper": "#F6F8F7",
    "white": "#FFFFFF",
    "ink": "#132E38",
    "muted": "#4A626B",
    "teal": "#00766D",
    "deep": "#102F39",
    "light": "#A9E2D6",
    "soft": "#E5F2EE",
    "line": "#D3DFDF",
    "rust": "#A6462B",
    "pale": "#FAEEE9",
    "amber": "#C87D20",
}

W, H = 13.333, 7.5  # 16:9 widescreen inches


def new_slide(bg: str = C["paper"]) -> tuple[plt.Figure, plt.Axes]:
    fig = plt.figure(figsize=(W, H), dpi=180, facecolor=bg)
    ax = fig.add_axes([0, 0, 1, 1], facecolor=bg)
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    return fig, ax


def add_header(ax: plt.Axes, kicker: str, title: str, slide_num: int, total: int = 10) -> None:
    ax.add_patch(patches.Rectangle((0, 98.4), 100, 1.6, fc=C["teal"], ec="none"))
    ax.text(3.2, 94.3, kicker.upper(), fontsize=9.5, fontweight="bold", color=C["teal"], va="center")
    ax.text(3.2, 89.2, title, fontsize=19.0, fontweight="bold", color=C["ink"], va="center")
    ax.plot([3.2, 96.8], [85.2, 85.2], color=C["line"], lw=1.1)
    ax.text(
        3.2, 2.2, "CAFL4DS  |  Phase 7 Continual MAE RL Research Update", fontsize=8.5, color=C["muted"], va="center"
    )
    ax.text(
        96.8, 2.2, f"{slide_num} / {total}", fontsize=8.5, fontweight="bold", color=C["muted"], ha="right", va="center"
    )


def add_card(
    ax: plt.Axes,
    x: float,
    y: float,
    w: float,
    h: float,
    *,
    fc: str = C["white"],
    ec: str = C["line"],
    lw: float = 1.0,
    accent: str | None = None,
) -> None:
    ax.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=1.0", fc=fc, ec=ec, lw=lw))
    if accent is not None:
        ax.add_patch(patches.Rectangle((x - 0.35, y + h - 0.4), w + 0.7, 0.75, fc=accent, ec="none"))


def add_image_box(
    fig: plt.Figure,
    ax: plt.Axes,
    img_path: Path,
    x: float,
    y: float,
    w: float,
    h: float,
    caption: str | None = None,
) -> None:
    add_card(ax, x, y, w, h, fc=C["white"], ec=C["line"], lw=1.0)
    img = mpimg.imread(str(img_path))
    ih, iw = img.shape[:2]
    pad_x, pad_top, pad_bot = 0.8, 0.9, (3.2 if caption else 0.9)
    avail_w = (w - 2 * pad_x) / 100.0 * W
    avail_h = (h - pad_top - pad_bot) / 100.0 * H
    scale = min(avail_w / iw, avail_h / ih)
    disp_w = (iw * scale) / W
    disp_h = (ih * scale) / H
    left = (x + pad_x) / 100.0 + ((w - 2 * pad_x) / 100.0 - disp_w) / 2.0
    bottom = (y + pad_bot) / 100.0 + ((h - pad_top - pad_bot) / 100.0 - disp_h) / 2.0
    iax = fig.add_axes([left, bottom, disp_w, disp_h])
    iax.imshow(img)
    iax.axis("off")
    if caption:
        ax.text(x + w / 2, y + 1.5, caption, fontsize=8.3, color=C["muted"], ha="center", va="center", style="italic")


def add_bullets(
    ax: plt.Axes,
    x: float,
    y_top: float,
    items: list[tuple[str, str]],
    dy: float = 11.5,
    fontsize: float = 10.2,
    bullet_color: str = C["teal"],
) -> None:
    y = y_top
    for lead, body in items:
        ax.add_patch(patches.Circle((x + 0.6, y - 0.8), 0.45, fc=bullet_color, ec="none"))
        ax.text(x + 2.0, y, lead, fontsize=fontsize, fontweight="bold", color=C["ink"], va="top")
        ax.text(x + 2.0, y - 3.3, body, fontsize=fontsize - 0.8, color=C["muted"], va="top", linespacing=1.35)
        y -= dy


def slide_01_title(pdf: PdfPages) -> None:
    fig, ax = new_slide(C["deep"])
    ax.add_patch(patches.Rectangle((0, 97.5), 100, 2.5, fc=C["teal"], ec="none"))
    ax.add_patch(patches.Rectangle((0, 0), 100, 6.5, fc="#0B222A", ec="none"))

    ax.text(5.0, 84.0, "PHASE 7 RESEARCH UPDATE  |  CAFL4DS", fontsize=11.5, fontweight="bold", color=C["light"])
    ax.text(
        5.0,
        70.0,
        "Continual Self-Supervised MAE Adaptation\nvia Holdout-Free Reinforcement Learning",
        fontsize=28.0,
        fontweight="bold",
        color=C["white"],
        linespacing=1.22,
    )
    ax.text(
        5.0,
        54.5,
        "Can a lightweight, strictly holdout-free RL controller beat static learning rates\nand open-loop cosine schedules under streaming domain & class shifts?",
        fontsize=13.5,
        color="#C9DCDD",
        linespacing=1.4,
    )

    cards = [
        (
            "1. What Works",
            "Asymmetric TorchRL SAC beats all 11 static\nbaselines on 61k BDD100k, dominates sharp\ntime-of-day shifts (+0.24), & transfers zero-shot.",
            C["teal"],
        ),
        (
            "2. What We Falsified",
            "On clean single-pass streams (BDD100k &\nCIFAR-100), open-loop cosine or small constant\nLRs remain tough to beat overall.",
            C["rust"],
        ),
        (
            "3. What Comes Next",
            "Fix TanhNormal 0.50 entropy pinning & 1-step\nTD noise (P7.3.1), then stress-test poisoned\nburst & variable-horizon streams (P7.3.2).",
            C["amber"],
        ),
    ]
    for i, (head, txt, col) in enumerate(cards):
        cx = 5.0 + i * 30.8
        add_card(ax, cx, 18.0, 28.4, 27.0, fc="#173D4A", ec=col, lw=1.6, accent=col)
        ax.text(cx + 1.5, 40.5, head, fontsize=12.5, fontweight="bold", color=C["white"], va="top")
        ax.text(cx + 1.5, 34.5, txt, fontsize=10.0, color="#D6E6E7", va="top", linespacing=1.42)

    ax.text(
        5.0,
        3.2,
        "Agenda (~10 min):   Motivation & RL Design (Slides 2–4)   →   BDD100k Results & Falsification (Slides 5–8)   →   CIFAR-100 & Next Steps (Slides 9–10)",
        fontsize=8.8,
        color=C["light"],
        va="center",
    )
    pdf.savefig(fig)
    plt.close(fig)


def slide_02_motivation(pdf: PdfPages) -> None:
    fig, ax = new_slide()
    add_header(ax, "Background & Motivation", "Why Continual Self-Supervised Adaptation Needs Closed-Loop RL", 2)

    # Top: The Continual SSL Dilemma banner
    add_card(ax, 3.2, 65.5, 93.6, 16.5, fc=C["soft"], ec=C["teal"], lw=1.2)
    ax.text(
        5.0,
        79.2,
        "The Core Tension in Streaming Self-Supervised Learning (ViT-Tiny MAE)",
        fontsize=12.0,
        fontweight="bold",
        color=C["teal"],
        va="top",
    )
    ax.text(
        5.0,
        73.8,
        "A deployed vision encoder sees non-stationary, unlabeled streams (day → night, clear → rain, shifting object classes).\n"
        "• Freeze weights (w = 0): misses domain adaptation gains.     • Update aggressively (w = 1): overspecializes to the current block & collapses representation rank.",
        fontsize=9.8,
        color=C["ink"],
        va="top",
        linespacing=1.45,
    )

    # Bottom 3 comparison columns: Static LR vs Open-Loop Cosine vs Closed-Loop RL
    cols = [
        (
            "Static Constant LR",
            C["muted"],
            C["white"],
            [
                ("Blind to Stream State:", "Applies the exact same step size\nto novel, redundant, or noisy batches."),
                ("Brittle to Horizon:", "A constant LR tuned for 240 steps\novershoots or underfits at 35 steps."),
                ("Cannot Gate Bad Data:", "No mechanism to skip (w → 0)\nwhen a shift destabilizes features."),
            ],
        ),
        (
            "Open-Loop Cosine Schedule",
            C["rust"],
            C["pale"],
            [
                (
                    "Hard-Codes Horizon T:",
                    "Requires knowing total stream length\nin advance; fails under horizon shift.",
                ),
                ("Decays Blindly:", "Once LR decays near zero, the model\ncannot reawaken for new domains."),
                ("Ignores Online Health:", "Cannot sense representation collapse\n(RankMe drop) or gradient spikes."),
            ],
        ),
        (
            "Closed-Loop RL Controller (Ours)",
            C["teal"],
            C["white"],
            [
                (
                    "State-Dependent Control:",
                    "Outputs w_t ∈ [0, 1] per minibatch\nfrom cheap, label-free online stats.",
                ),
                (
                    "Long-Horizon Objective:",
                    "Optimizes cumulative representation\nquality + rank health, not 1-step loss.",
                ),
                ("Deployable Anywhere:", "Zero holdout set, zero labels, zero\nt/T horizon input (<0.1 ms/batch)."),
            ],
        ),
    ]
    for i, (head, col, fc, items) in enumerate(cols):
        cx = 3.2 + i * 31.8
        add_card(ax, cx, 9.0, 30.0, 52.5, fc=fc, ec=col, lw=1.4, accent=col)
        ax.text(cx + 1.5, 57.6, head, fontsize=11.8, fontweight="bold", color=col, va="top")
        add_bullets(ax, cx + 1.5, 50.8, items, dy=13.5, fontsize=9.6, bullet_color=col)

    pdf.savefig(fig)
    plt.close(fig)


def slide_03_how_rl_works_loop(pdf: PdfPages) -> None:
    fig, ax = new_slide()
    add_header(ax, "How the RL Approach Works (1/2)", "Strictly Holdout-Free Online Control Loop (Deployment View)", 3)

    # Top flow diagram (4 boxes)
    steps = [
        (
            3.2,
            57.0,
            20.5,
            22.5,
            C["white"],
            C["ink"],
            "1. Incoming Batch",
            "Unlabeled stream $x_t$\n($B = 256$ images)\n• iid or class-blocked\n• single-pass stream",
        ),
        (
            27.5,
            57.0,
            22.0,
            22.5,
            C["white"],
            C["teal"],
            "2. MAE Fwd + Bwd",
            "Pretrained ViT-Tiny MAE\n(MAE-Lite, ImageNet-1k)\nComputes masked loss,\n$\\|\\nabla L\\|$, & batch RankMe\n(zero extra fwd pass)",
        ),
        (
            53.3,
            57.0,
            22.5,
            22.5,
            C["soft"],
            C["teal"],
            r"3. RL Actor $\pi(w_t \mid o_t)$",
            "Tiny 2-layer MLP (64D)\nReads 48D rolling window\nof online z-scores & ratios\n→ outputs $w_t \\in [0, 1]$",
        ),
        (
            79.6,
            57.0,
            17.2,
            22.5,
            C["white"],
            C["ink"],
            "4. Scaled Step",
            "AdamW update:\n$\\mathrm{lr}_t = \\mathrm{lr}_0 \\cdot w_t$\nIf $w_t < 0.01$:\nskip step (gating)",
        ),
    ]
    for x, y, w, h, fc, ec, title, body in steps:
        add_card(ax, x, y, w, h, fc=fc, ec=ec, lw=1.5)
        ax.text(x + 1.1, y + h - 1.8, title, fontsize=10.6, fontweight="bold", color=ec, va="top")
        ax.text(x + 1.1, y + h - 5.8, body, fontsize=9.0, color=C["ink"], va="top", linespacing=1.38)

    for x0, x1 in ((24.1, 27.1), (49.9, 52.9), (76.2, 79.2)):
        ax.annotate(
            "", xy=(x1, 68.2), xytext=(x0, 68.2), arrowprops={"arrowstyle": "->", "color": C["teal"], "lw": 2.2}
        )

    # Bottom left: What the actor observes (48D)
    add_card(ax, 3.2, 10.0, 52.5, 41.5, fc=C["white"], ec=C["line"], lw=1.2, accent=C["teal"])
    ax.text(
        5.0,
        48.0,
        "What the Deployable Actor Sees: 48D Online Window (H = 8 steps × 6)",
        fontsize=11.5,
        fontweight="bold",
        color=C["ink"],
        va="top",
    )
    add_bullets(
        ax,
        5.0,
        41.8,
        [
            (
                "Short-Term Surprise (Online EMA Z-Scores):",
                "z_rankme (batch diversity), z_loss (MAE reconstruction surprise), z_grad (gradient norm).",
            ),
            (
                "Dimensionless Phase Signals (Horizon-Free):",
                "loss_to_init = L_t / L_0  and  grad_to_init = ||g_t|| / ||g_0|| (tracks progress without t/T).",
            ),
            ("Action Memory:", "prev_w (previous scaling factor w_{t-1}) so the actor can modulate smoothly."),
        ],
        dy=10.8,
        fontsize=9.6,
    )

    # Bottom right: Why "Option 2" Update Scaling
    add_card(ax, 58.2, 10.0, 38.6, 41.5, fc=C["white"], ec=C["line"], lw=1.2, accent=C["ink"])
    ax.text(
        60.0, 48.0, "Action Semantics & Strict Constraints", fontsize=11.5, fontweight="bold", color=C["ink"], va="top"
    )
    add_bullets(
        ax,
        60.0,
        41.8,
        [
            (
                "Continuous Scaling + Hard Gating:",
                "w_t scales AdamW's step size cleanly;\nw_t < 0.01 skips optimizer.step() entirely.",
            ),
            ("Zero Holdout Leakage:", "Actor never sees holdout probes, class\nlabels, or episode step count t/T."),
            (
                "Negligible Runtime Overhead:",
                "64D MLP on CPU adds <0.1 ms/batch vs.\n~200 ms for ViT-Tiny MAE forward/bwd.",
            ),
        ],
        dy=10.8,
        fontsize=9.6,
        bullet_color=C["ink"],
    )

    pdf.savefig(fig)
    plt.close(fig)


def slide_04_how_rl_works_training(pdf: PdfPages) -> None:
    fig, ax = new_slide()
    add_header(ax, "How the RL Approach Works (2/2)", "Asymmetric Off-Policy SAC Training & Potential-Delta Reward", 4)

    # Left: Asymmetric Critic + Reward Formulation
    add_card(ax, 3.2, 11.0, 49.0, 70.5, fc=C["white"], ec=C["teal"], lw=1.4, accent=C["teal"])
    ax.text(
        5.0,
        77.8,
        "Training-Only Asymmetric Critic & Reward",
        fontsize=12.2,
        fontweight="bold",
        color=C["teal"],
        va="top",
    )

    add_bullets(
        ax,
        5.0,
        71.2,
        [
            (
                "Asymmetric Critic $Q(o_t, \\mathrm{priv}_t, w_t)$:",
                "During training, the twin Q-networks also see privileged\nholdout probe loss, holdout RankMe, and 1-step delta.\nCuts advantage variance — discarded at deployment.",
            ),
        ],
        dy=14.0,
        fontsize=9.8,
    )

    # Dedicated clean LaTeX reward equation box
    ax.add_patch(patches.Circle((5.6, 55.2), 0.45, fc=C["teal"], ec="none"))
    ax.text(
        7.0,
        56.0,
        "Pure Potential-Delta Reward (No Terminal Bonus):",
        fontsize=9.8,
        fontweight="bold",
        color=C["ink"],
        va="top",
    )
    add_card(ax, 7.0, 38.2, 43.2, 14.0, fc="#F2F8F6", ec=C["line"], lw=0.9)
    ax.text(
        28.6,
        48.2,
        r"$r_t \;=\; s_p\,\frac{L_{t-1} - L_t}{L_0} \;+\; s_r\,\left(\Phi(R_t) - \Phi(R_{t-1})\right)$",
        fontsize=11.2,
        color=C["ink"],
        ha="center",
        va="center",
    )
    ax.text(
        28.6,
        41.5,
        r"$\mathrm{Telescopes:}\quad \sum_{t=1}^{T} r_t \;=\; s_p\,\frac{L_0 - L_T}{L_0} \;+\; s_r\,\Phi(R_T)$",
        fontsize=10.4,
        color=C["teal"],
        ha="center",
        va="center",
    )

    add_bullets(
        ax,
        5.0,
        34.2,
        [
            (
                "Capped RankMe Collapse Potential $\\Phi(R)$:",
                "$\\Phi(R) = 0$ when $\\mathrm{RankMe} \\geq 11.0$ (zero interference when\nhealthy); linear penalty below $11.0$ to stop rank collapse.",
            ),
            (
                "Fast Every-Batch Holdout Probe:",
                "Stratified 50/50 linear probe on frozen embeddings\n(closed-form Ridge on BDD100k; L2 Logistic CE on CIFAR-100).",
            ),
        ],
        dy=11.8,
        fontsize=9.8,
    )

    # Right: Why Off-Policy SAC (P7.1.1 evidence without extra plot)
    add_card(ax, 54.8, 43.0, 42.0, 38.5, fc=C["soft"], ec=C["teal"], lw=1.3)
    ax.text(
        56.6, 78.2, "Why Off-Policy SAC Beat On-Policy PPO", fontsize=12.0, fontweight="bold", color=C["ink"], va="top"
    )
    ax.text(
        56.6,
        72.2,
        "Each episode is a full continual pass (~45s on L4), so\nRL sample efficiency is the #1 compute bottleneck.",
        fontsize=9.6,
        color=C["muted"],
        va="top",
        linespacing=1.35,
    )
    # Compact comparison box inside
    add_card(ax, 56.6, 46.5, 38.4, 17.5, fc=C["white"], ec=C["line"], lw=1.0)
    ax.text(
        58.0,
        61.5,
        "P7.1.1 Pilot (15k BDD100k, 180 eps, base_lr=1e-3)",
        fontsize=9.2,
        fontweight="bold",
        color=C["ink"],
        va="top",
    )
    ax.text(
        58.0,
        56.2,
        "• TorchRL SAC (replay buffer):   R = +3.89   (winner)",
        fontsize=9.4,
        fontweight="bold",
        color=C["teal"],
        va="top",
    )
    ax.text(
        58.0, 51.4, "• TorchRL PPO (on-policy):       R = +3.66   (slower)", fontsize=9.4, color=C["muted"], va="top"
    )

    # Right bottom: Experimental discipline
    add_card(ax, 54.8, 11.0, 42.0, 29.0, fc=C["white"], ec=C["line"], lw=1.2, accent=C["ink"])
    ax.text(56.6, 36.5, "Strict Evaluation Discipline", fontsize=11.5, fontweight="bold", color=C["ink"], va="top")
    add_bullets(
        ax,
        56.6,
        30.5,
        [
            ("3 Streaming Regimes per Dataset:", "iid (shuffled), coarse-blocked, fine/sharp-blocked."),
            (
                "Zero-Overlap Generalization:",
                "Freeze best train actor → evaluate zero-shot on\nuntouched val/test splits (7× shorter horizon!).",
            ),
        ],
        dy=10.0,
        fontsize=9.4,
        bullet_color=C["ink"],
    )

    pdf.savefig(fig)
    plt.close(fig)


def slide_05_p720(pdf: PdfPages) -> None:
    fig, ax = new_slide()
    add_header(
        ax,
        "Full-Scale BDD100k  |  P7.2.0 (61k Train, base_lr=5e-3)",
        "SAC Beats All 11 Static Baselines & Dominates Sharp Domain Shifts",
        5,
    )

    add_image_box(
        fig,
        ax,
        ART / "P7.2.0" / "P7.2.0_overshooting_and_regimes.png",
        3.2,
        10.0,
        61.5,
        72.0,
        caption="P7.2.0: Non-monotonic LR curve (w=1.0 overshoots) & per-regime reward on 61k BDD100k.",
    )

    add_card(ax, 67.0, 10.0, 29.8, 72.0, fc=C["white"], ec=C["line"], lw=1.2, accent=C["teal"])
    ax.text(68.7, 78.2, "Key Results (P7.2.0)", fontsize=12.5, fontweight="bold", color=C["ink"], va="top")

    metrics = [
        ("+4.505 vs +4.504", "Beats all 11 static constants\n(w=0.4) & uniform (+4.371)", C["teal"]),
        ("+4.507 vs +4.264", "Dominates timeofday_blocked\n(+0.243 over best static)", C["teal"]),
        ("+3.984 (Acc 78.0%)", "Zero-shot win on untouched\n8.8k val (T=33 vs train T=240)", C["ink"]),
        ("w=1.0 → +3.953", "High LR clearly overshoots;\nSAC throttles to w ≈ 0.48", C["rust"]),
    ]
    for i, (num, desc, col) in enumerate(metrics):
        my = 69.5 - i * 14.5
        ax.text(68.7, my, num, fontsize=13.0, fontweight="bold", color=col, va="top")
        ax.text(68.7, my - 4.2, desc, fontsize=9.2, color=C["muted"], va="top", linespacing=1.3)

    pdf.savefig(fig)
    plt.close(fig)


def slide_06_p721_ablation(pdf: PdfPages) -> None:
    fig, ax = new_slide()
    add_header(
        ax,
        "Mechanistic Ablation  |  P7.2.1 (min_alpha = 0.05 vs. 0.003)",
        "Entropy Floor Prevents Q-Overfitting & RankMe Collapse",
        6,
    )

    add_image_box(
        fig,
        ax,
        ART / "P7.2.1" / "P7.2.1_ablation_decomposition.png",
        3.2,
        25.0,
        93.6,
        57.0,
        caption="P7.2.0 (min_alpha=0.05) vs. P7.2.1 (min_alpha=0.003): identical probe gain (+5.38), but P7.2.1 loses -0.294 to RankMe collapse.",
    )

    add_card(ax, 3.2, 6.8, 93.6, 15.5, fc=C["pale"], ec=C["rust"], lw=1.2)
    ax.text(
        5.0,
        19.6,
        "Key Mechanistic Trade-Off Discovered in P7.2.1:",
        fontsize=10.8,
        fontweight="bold",
        color=C["rust"],
        va="top",
    )
    ax.text(
        5.0,
        14.2,
        "• Dropping min_alpha to 0.003 removed entropy smoothing → actor chased noisy 1-step Q-peaks (0.05 ↔ 0.99 spikes), dropping finRM 6.15 → 4.58.\n"
        "• Keeping min_alpha = 0.05 stabilized training, but TanhNormal entropy biases the mean action toward w = 0.50 (limiting deep throttling).",
        fontsize=9.4,
        color=C["ink"],
        va="top",
        linespacing=1.42,
    )

    pdf.savefig(fig)
    plt.close(fig)


def slide_07_p721_trajectories(pdf: PdfPages) -> None:
    fig, ax = new_slide()
    add_header(
        ax,
        "Inside Class-Blocked Adaptation  |  Untouched 8.8k BDD100k Val",
        "Step-by-Step Control Across Domain Boundaries",
        7,
    )

    add_image_box(
        fig,
        ax,
        ART / "P7.2.1" / "P7.2.1_class_blocked_step_trajectories.png",
        3.2,
        21.0,
        93.6,
        61.5,
        caption="33-step untouched val trajectories: P7.2.0 SAC vs. P7.2.1 SAC vs. static w=0.4 and w=1.0 across weather & time-of-day blocks.",
    )

    add_card(ax, 3.2, 6.5, 93.6, 12.0, fc=C["white"], ec=C["line"], lw=1.0)
    ax.text(
        5.0,
        15.8,
        "What the Trajectories Reveal:  P7.2.0 stays smooth (w ≈ 0.45–0.55) across shifts, whereas P7.2.1 oscillates wildly (0.05 ↔ 0.99).",
        fontsize=10.1,
        fontweight="bold",
        color=C["ink"],
        va="top",
    )
    ax.text(
        5.0,
        10.7,
        "Diagnostic gap: neither actor sees raw rankme_to_init (only z-scored RankMe), limiting late-episode throttling once RankMe settles at a low plateau.",
        fontsize=9.4,
        color=C["muted"],
        va="top",
    )

    pdf.savefig(fig)
    plt.close(fig)


def slide_08_p730_falsification(pdf: PdfPages) -> None:
    fig, ax = new_slide()
    add_header(
        ax,
        "Fast Falsification  |  P7.3.0 (Open-Loop Cosine vs. Closed-Loop RL)",
        "Cosine Wins Known-Horizon Train; Closed-Loop Wins Val & Sharp Shifts",
        8,
    )

    add_image_box(
        fig,
        ax,
        ART / "P7.3.0" / "P7.3.0_falsification_train_vs_val.png",
        3.2,
        24.5,
        93.6,
        57.5,
        caption="Complete train-vs-val reversal on BDD100k: open-loop cosine_0.4 leads known-horizon 61k train (left), but closed-loop beats every cosine on 8.8k val (right).",
    )

    add_card(ax, 3.2, 6.8, 93.6, 15.0, fc=C["soft"], ec=C["teal"], lw=1.2)
    ax.text(
        5.0,
        19.2,
        "Crucial Falsification:  Open-loop cosine is a strong baseline when horizon T is known & shifts are mild — but breaks under shift.",
        fontsize=10.6,
        fontweight="bold",
        color=C["ink"],
        va="top",
    )
    ax.text(
        5.0,
        13.8,
        "• Known-horizon 61k train (T=240): cosine_0.4 (+4.678) beats P7.2.0 SAC (+4.505) on iid/weather — though SAC still wins sharp timeofday_blocked by +0.248.\n"
        "• Untouched 8.8k val (T=33): closed-loop heuristic_v1 (+4.054) & P7.2.0 SAC (+3.984) beat EVERY cosine schedule (3.909; horizon-mismatched 3.570).",
        fontsize=9.3,
        color=C["muted"],
        va="top",
        linespacing=1.42,
    )

    pdf.savefig(fig)
    plt.close(fig)


def slide_09_p740_cifar100(pdf: PdfPages) -> None:
    fig, ax = new_slide()
    add_header(
        ax,
        "Hostile Non-ImageNet Test  |  P7.4.0 (CIFAR-100, Logistic CE Probe)",
        "CIFAR-100 SAC Throttles Zero-Shot, Yet Conservative Constant LR Still Leads",
        9,
    )

    add_image_box(
        fig,
        ax,
        ART / "P7.4.0" / "p740_sac_vs_baselines.png",
        3.2,
        24.5,
        93.6,
        57.5,
        caption="P7.4.0 CIFAR-100 (20 superclasses / 100 fine classes, base_lr=2e-3, L2 logistic CE probe): 50k Train (T=194) & Untouched 10k Test (T=37).",
    )

    add_card(ax, 3.2, 6.8, 93.6, 15.0, fc=C["white"], ec=C["line"], lw=1.2)
    ax.text(
        5.0,
        19.2,
        "Honest Result on CIFAR-100:  SAC adapts zero-shot, but TanhNormal entropy pinning blocks the low-LR (w=0.1) optimum.",
        fontsize=10.6,
        fontweight="bold",
        color=C["ink"],
        va="top",
    )
    ax.text(
        5.0,
        13.8,
        "• 50k train: SAC wins iid (+3.66 vs w=0.4's +3.47), overall +2.90 vs w=0.4 (+3.24) & cosine_0.4 (+3.14); high LR overshoots (w=1.0: +1.04, cos_1.0: +0.52).\n"
        "• 10k test: SAC throttles w (0.56→0.31), beating w=0.4 (+1.98 vs +1.73), uniform (-0.72), & cosine_0.6..1.0 — yet simple w=0.1 (+3.50, Acc 20.6%) dominates.",
        fontsize=9.2,
        color=C["muted"],
        va="top",
        linespacing=1.42,
    )

    pdf.savefig(fig)
    plt.close(fig)


def slide_10_roadmap(pdf: PdfPages) -> None:
    fig, ax = new_slide()
    add_header(ax, "Synthesis & Next Steps", "Phase 7 Scorecard & Path to Decisive RL Dominance", 10)

    add_card(ax, 3.2, 47.0, 93.6, 35.5, fc=C["white"], ec=C["line"], lw=1.1)
    ax.text(4.8, 79.8, "Phase 7 Experimental Scorecard", fontsize=11.2, fontweight="bold", color=C["ink"], va="top")

    headers = ["Exp", "Dataset / Horizon", "Setup", "Best Baseline", "RL Result", "Main Lesson"]
    col_x = [4.8, 12.2, 30.5, 45.2, 61.8, 75.5]
    y_h = 74.5
    ax.add_patch(patches.Rectangle((4.4, y_h - 3.2), 91.2, 4.2, fc=C["soft"], ec="none"))
    for cx, htxt in zip(col_x, headers, strict=False):
        ax.text(cx, y_h - 1.1, htxt, fontsize=9.0, fontweight="bold", color=C["ink"], va="center")

    rows = [
        (
            "P7.1.1",
            "15k BDD100k (T=58)",
            "Ridge, 1e-3",
            "w=1.0 (+3.90)",
            "SAC +3.89 > PPO +3.66",
            "Off-policy SAC beats PPO",
        ),
        (
            "P7.2.0",
            "61k BDD100k (T=240)",
            "Ridge, 5e-3",
            "w=0.4 (+4.504)",
            "SAC +4.505 / val +3.984",
            "Beats static; wins shifts",
        ),
        (
            "P7.2.1",
            "61k BDD100k (T=240)",
            "alpha=0.003",
            "w=0.4 (+4.504)",
            "SAC +4.211 (finRM 4.6)",
            "Low alpha → Q-overfitting",
        ),
        (
            "P7.3.0",
            "61k / 8.8k BDD100k",
            "Ridge, 5e-3",
            "cos_0.4 (+4.678)",
            "heur +4.05 / SAC +3.98 val",
            "Cosine breaks on val/shifts",
        ),
        (
            "P7.4.0",
            "50k / 10k CIFAR-100",
            "Logistic, 2e-3",
            "w=0.4 / w=0.1",
            "SAC +2.90 / test +1.98",
            "Zero-shot throttle; 0.50 pin",
        ),
    ]
    for idx, row in enumerate(rows):
        ry = 68.5 - idx * 4.7
        if idx % 2 == 1:
            ax.add_patch(patches.Rectangle((4.4, ry - 2.1), 91.2, 4.4, fc="#FAFDFC", ec="none"))
        for cx, val in zip(col_x, row, strict=False):
            fw = "bold" if cx == col_x[0] else "normal"
            col = C["teal"] if cx == col_x[0] else C["ink"]
            ax.text(cx, ry, val, fontsize=8.6, fontweight=fw, color=col, va="center")

    add_card(ax, 3.2, 8.0, 45.2, 35.5, fc=C["white"], ec=C["teal"], lw=1.4, accent=C["teal"])
    ax.text(
        5.0,
        39.8,
        "Next Pillar 1: Fix the RL Controller (P7.3.1)",
        fontsize=12.0,
        fontweight="bold",
        color=C["teal"],
        va="top",
    )
    add_bullets(
        ax,
        5.0,
        33.8,
        [
            (
                "Eliminate 0.50 Entropy Pinning:",
                "Swap TanhNormal for SafeBeta + smoothness penalty\nso SAC can freely reach w=0.1 or w=0.0 gating.",
            ),
            ("Close Actor RankMe Blind Spot:", "Add holdout-free rankme_to_init ratio (7D × H=8 = 56D)."),
            ("Better Credit & 2.5× More Episodes / CU:", "n-step returns (n=5) + eval_stride=4 + DroQ LayerNorm."),
        ],
        dy=8.8,
        fontsize=9.5,
    )

    add_card(ax, 51.6, 8.0, 45.2, 35.5, fc=C["white"], ec=C["rust"], lw=1.4, accent=C["rust"])
    ax.text(
        53.4,
        39.8,
        "Next Pillar 2: Hostile Non-Stationary Streams (P7.3.2)",
        fontsize=12.0,
        fontweight="bold",
        color=C["rust"],
        va="top",
    )
    add_bullets(
        ax,
        53.4,
        33.8,
        [
            (
                "Corrupted / Poisoned Batch Bursts:",
                "Inject 15–20% noise/corrupted bursts where w_t→0 gating\nis mandatory — any fixed LR or cosine degrades badly.",
            ),
            (
                "Variable & Unknown Stream Horizons:",
                "Randomize T ∈ [30, 240] per episode so open-loop\ncosine schedules cannot hard-code T.",
            ),
            ("Multi-Pass & Revisiting Shifts:", "Test reawakening when new domains arrive after decay."),
        ],
        dy=8.8,
        fontsize=9.5,
        bullet_color=C["rust"],
    )

    pdf.savefig(fig)
    plt.close(fig)


def main() -> None:
    with PdfPages(OUT_PDF) as pdf:
        slide_01_title(pdf)
        slide_02_motivation(pdf)
        slide_03_how_rl_works_loop(pdf)
        slide_04_how_rl_works_training(pdf)
        slide_05_p720(pdf)
        slide_06_p721_ablation(pdf)
        slide_07_p721_trajectories(pdf)
        slide_08_p730_falsification(pdf)
        slide_09_p740_cifar100(pdf)
        slide_10_roadmap(pdf)
    print(f"Built revised 10-slide PDF presentation -> {OUT_PDF}")


if __name__ == "__main__":
    main()
