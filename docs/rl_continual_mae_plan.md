# Working Plan: RL-Controlled Continual Adaptation of ViT-Tiny MAE on BDD100k

**Status:** Active — Phases 1–3 Complete (`P7.0.0`–`P7.2.1`); Phase 4 Planned to Decisively Beat Static & Cosine
Baselines **Compute Spent / Remaining:** ~28 CU spent across Phases 1–3 (`160.97 CU` remaining; ~20–25 CU budgeted for
Phase 4 on L4)

______________________________________________________________________

## 1. Objective & Problem Framing

Train a **strictly holdout-free, deployable RL controller** to regulate incoming minibatches during **continual
self-supervised adaptation** of a pretrained **ViT-Tiny MAE** (`MAE-Lite`, `mae_tiny_400e.pth.tar`) on streaming
**BDD100k**.

Rather than relying on a fixed finite-horizon schedule (which cannot react to unexpected domain shifts, unknown stream
lengths, mismatched learning rates, or noisy/redundant batches), the base optimizer uses a **constant base learning
rate** and the controller inspects live online batch/model diagnostics to output a per-minibatch **update-scaling factor
`w_t in [0, 1]`** (`lr_t = base_lr * w_t`, skipping `optimizer.step()` when `w_t < skip_threshold` so rejected batches
never enter AdamW moment buffers).

______________________________________________________________________

## 2. Empirical Scorecard: Phases 1–3 Completed (`P7.0.0`–`P7.2.1`)

| Study | Setup | Key Outcome | Report |
| :- | :- | :- | :- |
| **P7.0.0** | Full 61k BDD100k 33-ep baseline sweep (`1e-5..1e-3`, L4, ~3.4 CU) | Confirmed continual MAE beats frozen `w=0` on all 3 orthogonal probes; revealed strong mid-episode overshooting and calibrated `R_min = 11.0`. | [P7.0.0.md](experiments/phase7/P7.0.0.md) |
| **P7.1.0** | 15k slice (`58` steps), 240-ep PPO (`base_lr=3e-4`, T4, ~2.5 CU) | Diagnosed that fast z-score EMAs alone (`ema_beta=0.95`) erased adaptation-phase information, causing conservative throttling (`w=0.40`). | [P7.1.0.md](experiments/phase7/P7.1.0.md) |
| **P7.1.1** | 15k slice, 11-pt static grid + SAC vs. PPO (`base_lr=1e-3`, T4, ~3.9 CU) | Added dimensionless phase ratios (`loss_to_init`, `grad_to_init`). **SAC beat PPO** (`+3.89` vs `+3.66`), beat matched static `w=0.4` by `+0.48`, beat entire grid on `timeofday_blocked`, and learned phase decay + shift re-awakening + 2x RankMe gating. `w=1.0` still won overall on 58 steps. | [P7.1.1.md](experiments/phase7/P7.1.1.md) |
| **P7.2.0** | Full 61k (`240` steps), 180-ep SAC at 5x LR (`base_lr=5e-3`, `min_alpha=0.05`, L4, ~10.4 CU) | Produced clean `w=1.0` overshooting (`+3.953` vs `w=0.4`'s `+4.504`). **SAC beat every static baseline overall (`+4.505`)**, beat `w=0.5` by `+0.264`, beat entire grid on `timeofday_blocked` (`+4.507`), and **beat all static baselines zero-shot on untouched 8.8k val (`+3.984` vs `w=0.4`'s `+3.975`)**. | [P7.2.0.md](experiments/phase7/P7.2.0.md) |
| **P7.2.1** | Full 61k controlled ablation (`min_alpha=0.003`, `alpha_init=0.1`) + clean untouched val (L4, ~7.9 CU) | Lowering `min_alpha` unlocked wide actions (`w in [0.02, 0.99]`), matched probe gain (`+5.38` vs `+5.39`), and won `timeofday_blocked` val (`+4.09`), **but scored lower overall (`+4.211` train / `+3.811` val)** due to noisy Q-overfitting (bang-bang `0.99/0.05` oscillations and inverted `z_rankme`, dropping final RankMe `6.15 -> 4.58`). | [P7.2.1.md](experiments/phase7/P7.2.1.md) |

______________________________________________________________________

## 3. Honest Diagnosis: Why RL Does Not Yet Decisively Dominate Static & Open-Loop Baselines

While `P7.2.0` beat every static constant and `uniform` on both full 61k train (`+4.505` vs `+4.504`) and zero-shot
untouched 8.8k val (`+3.984` vs `+3.975`), the margin over the tuned static oracle `w=0.4` is razor-thin (`+0.001` to
`+0.009`), and an **open-loop cosine decay schedule** could plausibly beat both on a single clean pass. Four concrete
bottlenecks explain why:

1. **Missing Open-Loop Baseline (Cosine / Warmup+Cosine):** On a single clean pass starting from ImageNet-pretrained
    weights, the dominant physics is fast early adaptation (`steps 1..15`) followed by throttling to preserve RankMe. A
    cosine schedule gets that shape for free—so we must benchmark cosine directly before claiming superiority.
1. **Actor Observability Gap on RankMe Collapse:** The deployable actor currently receives
    `[z_rankme, z_loss,  z_grad_norm, loss_to_init, grad_to_init, prev_w]`. It has init-anchored ratios for loss and
    gradient norm, **but NO `rankme_to_init` ratio**. Once RankMe drops from `31 -> 3.0` in the first ~15 steps,
    `z_rankme` re-centers to `0.0`, leaving the actor blind to persistent representation collapse (only the privileged
    critic sees `hm.rankme / 32.0`).
1. **Low-SNR 1-Step TD Bootstrapping & `TanhNormal` Center-Pull:** Across `T = 240` steps, ~80% of probe gain occurs in
    the first ~15 steps; steps `20..240` have tiny true step rewards (`~0.002/step`) buried under ~10x larger
    single-batch probe jitter. With only `180` episodes and high update-to-data ratio (`120` updates/ep), 1-step SAC
    either gets pinned near `w = 0.50` by `TanhNormal`'s Jacobian entropy bias when `min_alpha = 0.05` (`P7.2.0`), or
    overfits noisy Q-estimates into bang-bang `0.99/0.05` spikes when `min_alpha = 0.003` (`P7.2.1`).
1. **Clean Single-Pass Streams Under-Test Closed-Loop Control:** Every batch in clean BDD100k is valid, there is no
    post-decay domain shock, and `base_lr` is fixed (`5e-3`). In that regime, an oracle open-loop schedule can
    approximate the optimum. Closed-loop RL's structural advantage emerges when **unknown shifts arrive after
    convergence, bad or redundant batches enter the stream, or the base LR is unknown/mismatched**.

______________________________________________________________________

## 4. Phase 4 Roadmap: Highest-Leverage Experiments to Make RL Dominate

Experiments are ordered by **expected information gain per credit** and gated so we only spend compute on confirmed
bottlenecks.

### P7.3.0 — Honest Open-Loop Baseline Suite: Cosine, Linear, & Heuristic Controllers (~1.5 CU, L4, ~35 min)

**Goal:** Establish the true bar on our exact 61k train (`240` steps) and untouched 8.8k val (`33` steps) suites before
changing RL.

- **New baselines to evaluate (seeded `[9001, 9002]` + expanded `[9003, 9004]` for tighter CIs):**
    1. **Cosine decay:** `w_t = w_min + 0.5 * (w_max - w_min) * (1 + cos(pi * t / T))` for `(w_max, w_min)` in
        `{(1.0, 0.0), (0.8, 0.05), (0.6, 0.05), (0.4, 0.05)}`.
    1. **Linear decay & Warmup+Cosine** (5-step warmup to `w_max`, cosine to `0.05`).
    1. **Horizon-mismatched cosine** (cosine parameterized for `T = 240` deployed on `val` `T = 33`, and `T = 60` deployed
        on `T = 240`) to quantify open-loop brittleness to unknown stream length.
    1. **Simple online heuristic:** Rule-based holdout-free controller that scales `w_t` down when `z_loss > 1.5` or
        `rankme_to_init < 0.4` and up on domain-shift gradient spikes.
- **Why this comes first:** Immediately tells us (a) how much headroom exists above `w=0.4` (`+4.504`) via pure
    time-decay alone, and (b) whether the gap between `P7.2.0` (`+4.505`) and cosine is primarily due to throttling late
    in the episode to save RankMe.

### P7.3.1 — Fixing RL Control Quality: Observability, Credit Assignment, & Smoothness (~7–8 CU, L4)

**Goal:** Remove the exact 4 algorithmic flaws diagnosed in `P7.2.0` / `P7.2.1` so SAC can learn clean early-burst +
late-throttle + shift-reawakening control *without* `0.50`-pinning or bang-bang overfitting.

1. **Close the Actor RankMe Blind Spot (Holdout-Free, 0 Extra Compute):**
    - Add **`rankme_to_init = EMA_fast(batch_rankme) / max(init_batch_rankme, 1e-6)`** (7D per step -> 56D actor window)
        plus an optional slow-EMA anchor (`ema_beta_slow = 0.99`) so the actor directly observes persistent rank collapse
        and can throttle `w_t -> 0.05..0.15` to recover RankMe.
1. **Multi-Step (`n`-Step) Returns + Strided Holdout Eval (~2.5x Faster Episodes = 2.5x More Episodes for Same CU):**
    - Replace 1-step TD with **`n`-step returns (`n = 5` or `8`)** in the replay buffer to cut single-step probe variance
        and bridge credit assignment across 240 steps.
    - During training episodes, compute holdout probe/RankMe every **`eval_stride = 4` batches** (the actor still gates
        every batch `w_t`, attributing the 4-batch delta across the window—or using `K = 4` macro-steps when testing pure
        rate scheduling). Cutting holdout eval calls by 4x drops L4 episode time from **45s -> ~18s**, unlocking
        **450–500 training episodes** in the same ~7 CU budget!
1. **Stop Critic Overfitting & Bang-Bang Oscillations:**
    - **Lower UTD + larger critic batch:** `sac_updates_per_ep = 50–60`, `batch_size = 256`, plus **DroQ-style critic
        regularization** (LayerNorm + `Dropout(0.05)` in `AsymmetricQNet`) so Q-targets don't memorize noisy single-batch
        spikes.
    - **Eliminate `TanhNormal`'s `w = 0.50` entropy-center bias:** Swap `TanhNormal` for **`SafeBeta`** (or
        `TruncatedNormal` / `min_alpha = 0.015` with a mild **action-rate smoothness penalty**
        `-0.05 * (w_t - w_{t-1})^2`—which directly suppresses `P7.2.1`'s `0.99 <-> 0.05` oscillations without pulling the
        mean toward `0.50`!).
1. **Exit Gate for P7.3.1:** Beat **both** best static (`w=0.4`) **and** best open-loop cosine (`P7.3.0`) on full 61k
    and untouched 8.8k val across 4 eval seeds, achieving higher net reward (`>= +0.25` above best static/cosine) with
    healthier final RankMe (`fin_RM >= 8–10` instead of `4.6–6.1`).

### P7.3.2 — Closed-Loop Stress Benchmarks: Where Open-Loop Schedules Structurally Fail (~7–8 CU, L4)

**Goal:** Test continual adaptation under the realistic streaming conditions where static constants and cosine schedules
*cannot* succeed by construction, demonstrating decisive closed-loop RL dominance.

1. **Recurring Multi-Shift / Open-Ended Streams (2x Horizon):**
    - Concatenate a second domain cycle (e.g., `daytime -> night -> snowy/rainy -> overcast`, ~480 steps or randomized
        episode lengths `T in [60, 360]`). An open-loop cosine schedule that decayed by step 200 is frozen when new
        domains arrive; a holdout-free RL actor sees `z_loss`, `z_grad`, and `grad_to_init` spike and **re-awakens**.
1. **Realistic Stream Hazards (Sensor Glitches + Motionless Red-Light Bursts):**
    - Inject 15–25% realistic dashcam failure segments into random positions of the stream:
        - **Redundant / frozen-frame bursts** (repeated near-identical images for 5–10 batches -> crashes batch RankMe,
            causes catastrophic forgetting under constant/cosine updates).
        - **Corrupted / glare / heavy-noise batches** (spikes batch loss & gradient norm -> poisons AdamW moments unless
            `w_t < skip_threshold` skips `optimizer.step()` cleanly!).
    - Static `w=0.4` and cosine blindly update on every hazard batch; RL has direct online signals (`z_rankme`, `z_loss`,
        `z_grad_norm`) to **skip (`w_t < 0.01`) hazard batches** while updating strongly on clean novel batches.
1. **LR-Scale Self-Regulation (`lr_random_range = [1e-3, 1.5e-2]`):**
    - Sample `base_lr` log-uniformly per episode during training (already wired into `ContinualMAEEnv.lr_random_range`!).
    - Evaluate a **single frozen RL checkpoint** across a 10x span of base LRs against fixed static and cosine schedules.
1. **Exit Gate for P7.3.2:** Statistically significant win (4–5 seeds) over best static, best cosine, and online
    heuristics across both clean and stressed continual streams.

### P7.3.3 — Optional Follow-Ups (Only After P7.3.0–P7.3.2)

- **Reward Weight Sensitivity (`rankme_floor` / `rankme_reward_scale`):** Verify that wins hold under downstream **probe
    accuracy / probe MSE alone** (not just the composite RankMe-penalized reward), ensuring RL genuinely improves
    downstream task performance.
- **Richer Action Parameterization:** If 1D `w_t` hits a ceiling, test 2D `[w_lr, w_wd]` (decoupling weight-decay
    regularization from gradient step size) or `[w_encoder, w_decoder]` (letting the decoder adapt faster than the
    representation backbone at domain shifts).
- **Cross-Dataset Zero-Shot Transfer:** Freeze the BDD100k-trained actor and evaluate zero-shot continual adaptation on
    a distinct vision stream (e.g., EuroSAT or CIFAR-100-C resized to `224x224`).

______________________________________________________________________

## 5. Summary of Phase 4 Priority & Budget Forecast

| Step | Experiment | Est. L4 Budget | Primary Question Answered |
| :- | :- | :- | :- |
| **1** | **P7.3.0:** Cosine / Linear / Heuristic baselines | ~1.5 CU (~35 min) | Does a simple cosine schedule beat `w=0.4` and `P7.2.0` on clean single-pass streams? |
| **2** | **P7.3.1:** `rankme_to_init` + `n`-step SAC + DroQ + smoothness + 450 ep | ~7–8 CU (~3 hrs) | Does fixing observability + 1-step TD variance make SAC clearly beat static & cosine on clean streams? |
| **3** | **P7.3.2:** Multi-shift + stream hazards (glitches/duplicates) + random `base_lr` | ~7–8 CU (~3 hrs) | Does closed-loop RL decisively dominate open-loop cosine & heuristics under realistic continual stream challenges? |
| **4** | **P7.3.3:** Pure accuracy audit / 2D action / zero-shot transfer (optional) | ~5–8 CU | Do gains generalize to raw downstream accuracy and unseen datasets? |

______________________________________________________________________

## 6. Core Architecture & Implementation Reference (As Built in Phases 1–3)

- **Base Model:** `MAE-Lite` ViT-Tiny (`embed_dim=192`, depth 12, 3 heads, pretrained encoder + decoder
    `dim=96, depth=1`, 75% patch masking, `bf16` on L4).
- **Optimizer Scaling:** Option 2 (`update_scale`: `lr_t = base_lr * w_t`, skipping `optimizer.step()` when
    `w_t < skip_threshold = 0.01` so rejected batches never enter AdamW moment buffers).
- **Streams & Orthogonal Holdout Probes:** Balanced blend of `iid`, `weather_blocked` (target: `timeofday`), and
    `timeofday_blocked` (target: `weather`) with stratified 50/50 GPU closed-form Ridge probe (`alpha = 1.0`).
- **Reward:** Pure potential-delta (`10.0 * (L_{t-1} - L_t) / L_0 + 2.0 * (Phi(R_t) - Phi(R_{t-1}))`,
    `Phi(R) = -max(0, (11.0 - R) / 11.0)`, `gamma = 0.998`, no terminal bonus).
- **Package & Scripts:**
    - Core package: `cafl4ds/rl/` (`cache.py`, `streams.py`, `probes.py`, `online_stats.py`, `checkpoint.py`, `step.py`,
        `env.py`, `ppo.py`, `sac.py`)
    - Runners & plotting: `scripts/rl_prepare_bdd_cache.py`, `scripts/rl_phase1_baseline.py`,
        `scripts/rl_phase2_train.py`, `scripts/rl_phase2_compare.py`, `scripts/plot_p711.py`, `scripts/plot_p720.py`,
        `scripts/plot_p721.py`, `scripts/plot_class_blocked.py`, `scripts/record_class_blocked_traces.py`
    - Tests: `tests/unit/test_rl_phase1.py`, `tests/unit/test_rl_phase2.py` (13/13 passing)

______________________________________________________________________

## 7. Decision Log

- [x] **Stream Ordering:** Equal blend of `i.i.d.`, `weather-blocked`, and `timeofday-blocked` streams (randomized block
    order per episode).
- [x] **BDD100k Probe Targets:** Orthogonal to stream blocking (`weather-blocked` -> `timeofday`, `timeofday-blocked` ->
    `weather`, `i.i.d.` -> random from `{timeofday, weather, scene}`).
- [x] **Holdout Split Strategy:** Stratified on the episode's orthogonal RR target (`N_h = 256` train / `512` eval).
- [x] **Optimizer Scaling Rule:** Option 2 (`update_scale` with `skip_threshold = 0.01`).
- [x] **RL Algorithm Choice:** Off-policy Asymmetric TorchRL SAC selected over PPO after `P7.1.1`.
- [x] **Checkpoint Verification:** Confirmed `mae_tiny_400e.pth.tar` ships with pretrained encoder + decoder (no decoder
    warmup needed).
- [ ] **Phase 4 Baseline Bar (`P7.3.0`):** Add cosine, warmup+cosine, linear decay, and online heuristic baselines.
- [ ] **Actor & Critic Upgrade (`P7.3.1`):** Add `rankme_to_init`, `n`-step returns, strided training evals, DroQ critic
    regularization, and smoothness/Beta action parameterization.
- [ ] **Closed-Loop Stress Suite (`P7.3.2`):** Add multi-shift streams, glitch/duplicate bursts, and `lr_random_range`.
- [ ] **Zero-Shot Transfer (`P7.3.3`):** Evaluate frozen BDD100k actor on a secondary dataset (e.g., EuroSAT or
    CIFAR-100-C).
