# Working Plan: RL-Controlled Continual Adaptation of ViT-Tiny MAE on BDD100k

**Status:** Draft / Working Plan **Target Budget:** ~100 Google Colab compute units (L4 / T4)

______________________________________________________________________

## 1. Objective & Problem Framing

Train an RL policy (PPO) to regulate incoming minibatches during **continual self-supervised adaptation** of a
pretrained **ViT-Tiny MAE** on a streaming pass through **BDD100k**.

Rather than learning a finite-horizon learning-rate decay schedule, the base optimizer uses a **constant learning rate**
to model ongoing adaptation to an open-ended data stream. At each incoming minibatch, the policy inspects live batch and
model diagnostics and outputs a **loss-scaling factor $w_t \in [0, 1]$** to modulate how strongly the model updates on
that batch.

______________________________________________________________________

## 2. Core Components

### 2.1 Base Vision Model

- **Architecture:** ViT-Tiny MAE (`embed_dim=192`, depth `12`, `3` attention heads, ~5.7M encoder params).
- **Pretrained Checkpoint:** `MAE-Lite` (`wangsr126/MAE-Lite`, `mae_tiny_400e.pth.tar`, pretrained 400 epochs on
    ImageNet-1k).
- **Decoder Check (Phase 1 prerequisite):** Verify whether `mae_tiny_400e.pth.tar` includes pretrained decoder weights.
    - If **yes**: load both encoder and decoder directly as the fixed episode-0 state $\theta_0$.
    - If **no** (encoder-only): run a **one-time decoder warmup** (freeze encoder, train a lightweight MAE decoder on
        BDD100k/ImageNet for a few epochs) and save that combined checkpoint as the fixed episode-0 state $\theta_0$.
- **Precision & Speed:** `bf16` mixed precision (on L4) + 75% MAE patch masking (49 visible tokens per 224×224 image).

### 2.2 Optimization & Continual-Stream Setup

- **Learning Rate:** Fixed **constant LR** $\eta$ throughout every episode (chosen via a Phase 1 baseline sweep).
- **Batch Size:** $B = 256$ ($\approx 275$ steps for a 70k-image pass). Since $B = 256 > D = 192$, single-batch RankMe
    is not rank-capped.
- **Handling $w_t \in [0, 1]$ with AdamW (Important Implementation Detail):**
    - Standard AdamW is approximately scale-invariant to constant gradient rescaling because
        $\hat{m}_t / \sqrt{\hat{v}_t}$ normalizes by gradient magnitude—and even when $w_t \approx 0$, calling
        `optimizer.step()` still updates the moment buffers $(m_t, v_t)$.
    - **Recommended update rule:**
        1. Run forward + backward on the **unscaled** batch loss $\mathcal{L}_{\text{batch}, t}$ to compute
            `unscaled_grad_norm`, `batch_loss`, and `batch_rankme` in a single pass.
        1. Query the RL policy to sample $w_t \in [0, 1]$.
        1. If $w_t < \tau_{\text{skip}}$ (e.g., $\tau_{\text{skip}} = 0.05$): **skip `optimizer.step()`** (zero gradients,
            no moment contamination).
        1. Otherwise: scale `.grad` tensors by $w_t$ (or scale the effective step
            $\Delta \theta_t \leftarrow w_t \cdot \Delta \theta_t$) and apply the optimizer step. *(Note: scaling the
            post-AdamW update $\Delta \theta$ or using SGD+momentum avoids AdamW's $v_t$ re-normalization from partially
            undoing $w_t$; we should compare grad-scaling vs. update-scaling in Phase 2.)*

______________________________________________________________________

## 3. RL Environment Specification

Each **episode** resets the ViT-Tiny MAE to $\theta_0$, samples a **fresh random holdout split**, and streams one pass
through the remaining BDD100k training data.

### 3.1 Action Space

- **Action:** Continuous scalar $w_t \in [0, 1]$ (per-minibatch loss/update scale).
- **Policy Distribution:** **Beta distribution** $\text{Beta}(\alpha_\phi(s_t), \beta_\phi(s_t))$ with
    $\alpha, \beta \ge 1$ (via `softplus + 1.0`) for unimodal, bounded support on $(0, 1)$ without clipping bias or
    log-prob distortion.
    - *(Alternative: sigmoid-squashed Normal with Jacobian log-prob correction.)*

### 3.2 Observation Space ($s_t$) — Lean, Scale-Invariant Z-Scores

To keep the input dimension small (improving sample efficiency) and make the policy generalize across datasets with
different inherent MAE loss scales and embedding spectra, **all online metrics are standardized via bias-corrected
running EMAs with a clipped minimum standard deviation** (no raw levels, no log-ratios, no update-to-weight ratios):

`z_t(v) = clip((v_t - mu_hat_t) / max(sigma_hat_t, sigma_min), -5, 5)`

At each incoming minibatch `t`, form a lean feature vector `x_t` and feed a **fixed historical window**
`[x_{t-H+1}, ..., x_t]` (e.g., `H = 8`):

1. **`z_rankme`:** Online z-scored `RankMe(Z_batch)` on encoder embeddings (captures relative batch diversity & collapse
    trends).
1. **`z_loss`:** Online z-scored unscaled `L_batch` (directly encodes **relative batch surprise** in a single
    scale-invariant scalar).
1. **`z_grad_norm`:** Online z-scored unscaled gradient L2 norm, computed *before* applying `w_t`.
1. **`prev_action`:** Previous scaling action `w_{t-1}` in `[0, 1]` (plus dimensionless `loss_to_init` and
    `grad_to_init` phase ratios added in Phase 2).

*Design notes:*

- **Cold-start handling:** Use bias-corrected EMAs (initialized from the first batch) and a positive $\sigma_{\min}$
    floor so $t \le 3$ does not divide by near-zero variance.
- **Deployability (Asymmetric Actor-Critic option):** The **actor** never sees holdout metrics, so the trained policy
    deploys on any unlabeled stream with zero holdout data. During RL training *only*, you may optionally pass holdout
    metrics into the **critic** $V_\psi$ to reduce advantage variance, then discard the critic at deployment.
- **Open-ended stream generalization:** Episode progress $t/T$ is omitted so the policy does not overfit to a fixed
    episode length.

### 3.3 Blended Stream Regimes & Orthogonal Holdout Evaluation

Each episode samples one of three BDD100k stream regimes (e.g., equal 1/3 blend) with randomized block ordering, and
pairs it with an **orthogonal holdout Ridge Regression (RR) target** so the reward measures general representation
quality rather than overfitting to the active domain block:

| Stream Regime | Stream Structure (Block Order Randomized Per Episode) | Orthogonal Holdout RR Target |
| :- | :- | :- |
| **i.i.d.** | Uniformly shuffled batches across BDD100k | Randomly sampled from `{timeofday, weather, scene}` |
| **Weather-blocked** | Contiguous blocks by `weather` (e.g., clear, overcast, rainy, snowy, foggy) | `timeofday` (orthogonal to weather) |
| **Time-of-day-blocked** | Contiguous blocks by `timeofday` (daytime, dawn/dusk, night) | `weather` (orthogonal to time-of-day) |

- **Holdout Size & Sampling:** $N_{\text{holdout}} = 256\text{–}512$ images, **randomly resampled at each episode
    reset** and **stratified on the episode's RR target** so all target classes appear in both probe-fit and probe-eval
    splits.
- **Frequency:** Evaluated **every minibatch** for exact 1-step credit assignment ($a_t \to r_t$).
- **Fast GPU Metrics (est. ~30–50 ms total per step on L4 in `bf16`):**
    1. Single no-grad forward pass over the $N_{\text{holdout}}$ images to extract frozen `[CLS]` (or mean-pooled)
        embeddings $Z_h \in \mathbb{R}^{N_h \times 192}$ and holdout MAE loss.
    1. **Holdout RankMe:** `torch.linalg.svdvals(Z_h)` → $\exp(H(p))$, where $p_i = \sigma_i / \sum_j \sigma_j$ (~1 ms).
    1. **Fast Linear Probe:** Closed-form **Ridge Regression** on $Z_h$ predicting the episode's orthogonal target
        attribute (2-fold or 50/50 probe-fit / probe-eval split; ~1 ms for a $192 \times 192$ linear solve).

### 3.4 Reward Function

- **Primary Signal (Continuous Delta):**
    $r_t^{\text{probe}} = \mathcal{L}_{\text{probe}, t-1} - \mathcal{L}_{\text{probe}, t}$. Using continuous Ridge loss
    (MSE or cross-entropy) rather than discrete top-1 accuracy avoids quantization noise after a single gradient step.
- **Collapse Guard (Optional Penalty):**
    $r_t^{\text{collapse}} = -\lambda_{\text{rank}} \cdot \max(0, R_{\min} - R_{\text{holdout}, t})$. Penalizes
    representation collapse below a floor $R_{\min}$ without giving unbounded positive reward for inflating RankMe via
    noisy updates.
- **Total Step Reward:** $r_t = r_t^{\text{probe}} + r_t^{\text{collapse}}$ (standardized via running return
    normalization inside PPO).
- **Discount Factor:** High $\gamma \in [0.99, 0.995]$ and GAE $\lambda = 0.95$ so telescoping delta rewards do not
    over-incentivize myopic front-loading at the expense of late-stream stability.

### 3.5 Per-Step Execution Loop

```text
At episode reset:
  - Reset ViT-Tiny MAE to theta_0 and reset online EMA trackers
  - Sample stream regime (i.i.d. / weather-blocked / timeofday-blocked) & orthogonal RR target
  - Sample stratified holdout set (N=256-512) and compute initial holdout_probe_loss_0

For each incoming minibatch b_t:
  1. Forward + backward on unscaled L_batch(b_t)
  2. Compute raw batch_rankme, batch_loss, unscaled_grad_norm; update bias-corrected EMAs
  3. Form lean z-score vector x_t = [z_rankme, z_loss, z_grad_norm, w_{t-1}] (clipped SD >= sigma_min)
  4. Build actor state s_t = window([x_{t-H+1}, ..., x_t])
  5. Policy samples w_t ~ Beta(alpha, beta)
  6. If w_t >= tau_skip: scale grads/update by w_t and step optimizer; else zero grads
  7. Evaluate holdout (N=256-512) on orthogonal RR target: holdout_probe_loss, holdout_rankme
  8. Compute reward r_t from delta holdout_probe_loss (+ optional collapse guard)
  9. Store (s_t, w_t, log_prob, r_t, done) in PPO rollout buffer
```

______________________________________________________________________

## 4. RL Agent & Training Configuration

- **Algorithm:** PPO (clipped surrogate objective, entropy bonus to prevent premature collapse to $w_t \equiv 0$ or
    $w_t \equiv 1$).
    - *Fallback:* If PPO sample efficiency is too slow on full episodes, swap in **SAC** (off-policy replay buffer) using
        the exact same Gym/Gymnasium environment interface.
- **Policy / Value Architecture:** Lightweight 2-layer MLP (64–128 hidden units, LayerNorm + Tanh/SiLU) over the
    flattened window (or 1D Conv / GRU over the $H$-step history).
- **Parallelism:** ViT-Tiny uses ~1–2 GB VRAM at $B=256$; on a 24 GB L4, we can run **2–4 parallel environments**
    (sharing the in-RAM pre-resized dataset) to speed up PPO rollouts and stabilize gradients.

______________________________________________________________________

## 5. Colab Compute Budget & Execution Plan (~100 Credits)

### Data Engineering Prerequisite (Critical for Colab)

- **Pre-resize BDD100k once (on CPU)** from 1280×720 to `224×224` and pack into a single archive (`.tar` / `.npy` /
    WebDataset) on Google Drive (~1.5–2 GB).
- At Colab session start, copy and extract to **local SSD (`/content/`)** (or preload into High-RAM as uint8 tensors).
    Never decode 720p JPEGs from Google Drive inside the RL loop.

### Estimated Episode Cost (L4, `bf16`, ViT-Tiny)

- 275 training steps: **~5–10s**
- 275 every-batch holdout evals ($N_h = 256\text{–}512$): **~8–12s**
- **Total:** **~15–22 seconds/episode** (~160–240 episodes/hour; ~4–5 credits/hr on L4).

### Phased Rollout

| Phase | Budget | Goal & Exit Criteria |
| :- | :- | :- |
| **Phase 1: Data & Baselines** | ~5–10 credits (CPU / T4) | Pre-resize BDD100k; verify `MAE-Lite` ViT-Tiny checkpoint (+ decoder warmup if needed); sweep constant LRs ($w_t \equiv 1$) + random $w_t$ baseline. **Gate:** Confirm holdout Ridge probe loss measurably improves over 1 pass and is sensitive to LR / batch quality. |
| **Phase 2: Fast RL Prototype** | ~15–20 credits (L4) | Run PPO on a **15k-image subset** (~4–6s/episode). Verify 1-step reward SNR, confirm policy does not collapse to $w_t \equiv 0$ or hack RankMe, and compare grad-scaling vs. update-scaling under AdamW. |
| **Phase 3: Full BDD100k RL** | ~40–50 credits (L4) | Train PPO on full 70k passes (~1,500–2,000 episodes), checkpointing policy + logs to Drive every 50 episodes. Evaluate learned policy on **unseen holdout splits** and held-out BDD100k validation set against baselines. |
| **Buffer / Ablations** | ~20 credits | Test domain-ordered vs. i.i.d. streams, PPO vs. SAC, and ablation of input features (e.g., removing grad norm or relative surprise). |

______________________________________________________________________

## 6. Baselines to Beat

Every RL run should be benchmarked on the **same unseen holdout splits** against:

1. **No adaptation ($w_t \equiv 0$):** Pretrained $\theta_0$ performance (sanity floor).
1. **Constant full updates ($w_t \equiv 1$):** Standard continual adaptation at the tuned constant LR.
1. **Random scaling ($w_t \sim \text{Uniform}(0, 1)$):** Tests whether the policy is doing more than just lowering the
    effective LR by 0.5×.
1. **Simple heuristic:** e.g., downweighting batches with high `relative_surprise` or high `unscaled_grad_norm`.

______________________________________________________________________

## 7. Open Decisions to Finalize Before Coding

- [x] **Stream Ordering:** Equal blend of `i.i.d.`, `weather-blocked`, and `timeofday-blocked` streams (with randomized
    block order per episode).
- [x] **BDD100k Probe Targets:** Orthogonal to stream blocking (`weather-blocked` → `timeofday`, `timeofday-blocked` →
    `weather`, `i.i.d.` → random from `{timeofday, weather, scene}`).
- [x] **Holdout Split Strategy:** Stratified on the episode's orthogonal RR target ($N_h = 256\text{–}512$).
- [x] **Optimizer Scaling Rule:** Option 2 default (`update_scale`: AdamW with `lr_t = base_lr * w_t` +
    `skip_threshold=0.05` so rejected batches never enter $m_t, v_t$, configurable against `loss_scale` and
    `sgd_loss_scale`).
- [ ] **Episode LR Randomization:** Fixed constant $\eta$ across all training episodes vs. log-uniform per-episode
    $\eta$ randomization (to teach self-regulation across LR scales on new datasets).
- [ ] **Zero-Shot Transfer Benchmark:** Pick a small secondary dataset (e.g., EuroSAT or CIFAR-100 resized to 224×224)
    to test frozen-policy transfer after BDD100k training.
- [ ] **Checkpoint Verification:** Confirm whether `mae_tiny_400e.pth.tar` contains decoder weights (handled
    automatically by `cafl4ds.rl.checkpoint.load_vit_tiny_mae`).

______________________________________________________________________

## 8. Phase 1 Implementation Status & Commands

- **Package modules:** `cafl4ds/rl/` (`cache.py`, `streams.py`, `probes.py`, `online_stats.py`, `checkpoint.py`,
    `step.py`)
- **Scripts & Notebook:** `scripts/rl_prepare_bdd_cache.py`, `scripts/rl_phase1_baseline.py`,
    `notebooks/rl_phase1_colab.ipynb`
- **Unit tests:** `tests/unit/test_rl_phase1.py` (6/6 passing, `ruff` + `mypy` clean)

**Step 1 — Build pre-resized cache locally on CPU (free, before uploading to Drive):**

```bash
uv run python scripts/rl_prepare_bdd_cache.py \
  --bdd-root /Users/williammin/cafl4ds_datasets/BDD \
  --output-dir outputs/bdd100k_224_cache \
  --split train --img-size 224
```

**Step 2 — Run Phase 1 baseline sweep on Colab (L4) via `notebooks/rl_phase1_colab.ipynb`.**
