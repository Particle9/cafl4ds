"""TorchRL ``EnvBase`` environment for continual ViT-Tiny MAE adaptation on streaming BDD100k.

Implements:
- **Asymmetric observations:** ``observation`` contains strictly online, deployable z-score
  features ``[z_rankme, z_loss, z_grad_norm, prev_w]`` over a window ``H`` (zero holdout
  dependency); ``critic_obs`` appends training-time privileged holdout metrics for lower
  advantage variance (discarded at deployment).
- **Single-pass masked batch RankMe:** Computes ``batch_rankme`` from mean-pooled visible
  encoder tokens during the masked MAE forward pass (eliminating the redundant unmasked batch
  forward pass).
- **Pure potential-delta reward (no terminal bonus):** Normalized holdout Ridge probe delta
  plus capped RankMe collapse-potential delta (calibrated from P7.0.0 with ``R_min = 11.0``).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F  # noqa: N812 - conventional alias
from tensordict import TensorDict, TensorDictBase
from torchrl.data import Bounded, Composite, Unbounded
from torchrl.envs import EnvBase

from cafl4ds import measurements
from cafl4ds.rl.cache import BDDAttributeCache
from cafl4ds.rl.online_stats import OnlineZScoreTracker
from cafl4ds.rl.probes import HoldoutMetrics, ProbeType, evaluate_holdout
from cafl4ds.rl.step import ScalingMode, apply_scaled_step, grad_l2_norm
from cafl4ds.rl.streams import EpisodeSplit, StreamRegime, TargetAttr, sample_episode_split
from cafl4ds.ssl.mae import MAE


def rankme_collapse_potential(rankme: float, floor: float = 11.0) -> float:
    """Capped collapse potential ``Phi(R) in [-1, 0]`` (flat zero above ``floor``)."""
    if floor <= 0.0 or rankme >= floor:
        return 0.0
    return -max(0.0, (floor - rankme) / floor)


@dataclass
class EpisodeSummary:
    """Metrics recorded at the end of each continual-adaptation episode."""

    regime: StreamRegime
    target_name: str
    base_lr: float
    steps: int
    init_probe_loss: float
    final_probe_loss: float
    min_probe_loss: float
    init_probe_acc: float
    final_probe_acc: float
    init_rankme: float
    final_rankme: float
    min_rankme: float
    total_reward: float
    mean_action: float
    skip_fraction: float
    diverged: bool = False


class ContinualMAEEnv(EnvBase):  # type: ignore[misc]
    """TorchRL environment where one episode is a single streaming pass through BDD100k."""

    def __init__(
        self,
        mae: MAE,
        cache: BDDAttributeCache,
        base_lr: float = 3e-4,
        batch_size: int = 256,
        holdout_size: int = 256,
        window_size: int = 8,
        scaling_mode: ScalingMode = "update_scale",
        skip_threshold: float = 0.05,
        ridge_alpha: float = 1.0,
        probe_type: ProbeType = "ridge",
        probe_reg: float = 0.5,
        probe_reward_scale: float = 10.0,
        rankme_floor: float = 11.0,
        rankme_reward_scale: float = 2.0,
        divergence_loss_cap: float = 3.0,
        lr_random_range: tuple[float, float] | None = None,
        max_steps: int | None = None,
        model_device: torch.device | str = "cpu",
        rl_device: torch.device | str = "cpu",
        use_bf16: bool = False,
        amp_dtype: str | None = None,
        holdout_target_override: TargetAttr | None = None,
        seed: int = 0,
    ) -> None:
        """Build the continual-adaptation TorchRL environment.

        Args:
            mae: ViT-Tiny MAE model; its initial state dict is snapshotted as ``theta_0``.
            cache: Pre-resized BDD100k attribute cache.
            base_lr: Constant base learning rate (used directly when ``lr_random_range`` is None).
            batch_size: Incoming minibatch size ``B``.
            holdout_size: Stratified holdout size ``N_h`` (default ``256`` for fast Phase 2).
            window_size: Historical window length ``H`` for online z-scores.
            scaling_mode: Action application mode (default Option 2 ``"update_scale"``).
            skip_threshold: Skip ``optimizer.step()`` when ``w_t < skip_threshold``.
            ridge_alpha: L2 regularization strength for closed-form holdout Ridge probe.
            probe_type: Holdout probe head (``"ridge"`` or ``"logistic"`` softmax cross-entropy).
            probe_reg: L2 weight decay for ``probe_type="logistic"`` (default ``0.5``).
            probe_reward_scale: Multiplier on normalized probe loss delta (default ``10.0``).
            rankme_floor: Collapse-potential floor ``R_min`` (default ``11.0`` from P7.0.0).
            rankme_reward_scale: Multiplier on capped RankMe potential delta (default ``2.0``).
            divergence_loss_cap: Multiple of ``init_probe_loss`` above which an episode terminates
                cleanly as diverged (protects replay buffers from NaN/explosion at high base LR).
            lr_random_range: Optional ``(lr_min, lr_max)`` for log-uniform per-episode LR sampling.
            max_steps: Optional cap on batches per episode (for fast smoke tests).
            model_device: Device running ViT-Tiny MAE forward/backward and holdout probes.
            rl_device: Device storing TorchRL ``TensorDict`` observations/actions/rewards.
            use_bf16: Enable ``bf16`` autocast on CUDA for ViT-Tiny forward passes.
            amp_dtype: Explicit CUDA autocast precision (``"none"``, ``"bf16"``, or ``"fp16"``);
                overrides ``use_bf16`` when set (uses ``GradScaler`` for ``"fp16"`` on T4).
            holdout_target_override: Optional override for the global holdout probe attribute
                (e.g., ``"scene"`` on CIFAR-100 for 20-superclass probes across all regimes).
            seed: Initial RNG seed.
        """
        self._rl_device = torch.device(rl_device)
        self._model_device = torch.device(model_device)
        super().__init__(device=self._rl_device, batch_size=torch.Size([]))

        self.mae = mae.to(self._model_device)
        self._target_img_size = int(round(self.mae.encoder.num_patches**0.5)) * self.mae.encoder.patch_size
        self._base_state = copy.deepcopy(self.mae.state_dict())
        self.cache = cache
        self.base_lr = float(base_lr)
        self.mae_batch_size = int(batch_size)
        self.holdout_size = int(holdout_size)
        self.scaling_mode = scaling_mode
        self.skip_threshold = float(skip_threshold)
        self.ridge_alpha = float(ridge_alpha)
        self.probe_type: ProbeType = probe_type
        self.probe_reg = float(probe_reg)
        self.probe_reward_scale = float(probe_reward_scale)
        self.rankme_floor = float(rankme_floor)
        self.rankme_reward_scale = float(rankme_reward_scale)
        self.divergence_loss_cap = float(divergence_loss_cap)
        self.lr_random_range = lr_random_range
        self.max_steps = max_steps
        self.holdout_target_override = holdout_target_override
        self.use_bf16 = bool(use_bf16)
        if amp_dtype is None:
            self._amp_torch_dtype: torch.dtype | None = torch.bfloat16 if use_bf16 else None
        elif amp_dtype == "none":
            self._amp_torch_dtype = None
        elif amp_dtype == "bf16":
            self._amp_torch_dtype = torch.bfloat16
        elif amp_dtype == "fp16":
            self._amp_torch_dtype = torch.float16
        else:
            raise ValueError(f"Unsupported amp_dtype: {amp_dtype!r}")
        self._use_grad_scaler = self._amp_torch_dtype == torch.float16 and self._model_device.type == "cuda"
        self._scaler: torch.amp.GradScaler | None = torch.amp.GradScaler("cuda") if self._use_grad_scaler else None

        self.tracker = OnlineZScoreTracker(window_size=window_size, include_init_ratios=True)
        self._rng = np.random.default_rng(seed)
        self._next_regime: StreamRegime | None = None
        self._next_seed: int | None = None
        self._next_torch_seed: int | None = None
        self._next_holdout_size: int | None = None

        # Episode runtime state (populated on _reset).
        self._optimizer: torch.optim.Optimizer | None = None
        self._current_lr: float = self.base_lr
        self._split: EpisodeSplit | None = None
        self._batch_slices: list[np.ndarray] = []
        self._step_idx: int = 0
        self._holdout_imgs: torch.Tensor | None = None
        self._holdout_lbls: torch.Tensor | None = None
        self._init_metrics: HoldoutMetrics | None = None
        self._prev_metrics: HoldoutMetrics | None = None
        self._prev_phi: float = 0.0
        self._last_obs: np.ndarray = np.zeros(self.tracker.obs_dim, dtype=np.float32)
        self._ep_reward: float = 0.0
        self._ep_actions: list[float] = []
        self._ep_skips: int = 0
        self._ep_min_loss: float = float("inf")
        self._ep_min_rankme: float = float("inf")
        self.last_episode_summary: EpisodeSummary | None = None

        self._make_specs()

    @property
    def obs_dim(self) -> int:
        """Actor observation dimensionality (strictly online z-score window)."""
        return self.tracker.obs_dim

    @property
    def critic_obs_dim(self) -> int:
        """Critic observation dimensionality (online window + 3 privileged holdout scalars)."""
        return self.tracker.obs_dim + 3

    def restore_base_weights(self) -> None:
        """Restore the wrapped MAE back to the unmodified pretrained checkpoint snapshot."""
        self.mae.load_state_dict(self._base_state)

    def _make_specs(self) -> None:
        self.observation_spec = Composite(
            observation=Unbounded(shape=(self.obs_dim,), dtype=torch.float32, device=self._rl_device),
            critic_obs=Unbounded(shape=(self.critic_obs_dim,), dtype=torch.float32, device=self._rl_device),
            shape=torch.Size([]),
        )
        self.action_spec = Bounded(
            low=0.0,
            high=1.0,
            shape=(1,),
            dtype=torch.float32,
            device=self._rl_device,
        )
        self.reward_spec = Unbounded(shape=(1,), dtype=torch.float32, device=self._rl_device)

    def _set_seed(self, seed: int | None) -> None:
        if seed is not None:
            self._rng = np.random.default_rng(seed)

    def configure_next_episode(
        self,
        regime: StreamRegime | None = None,
        seed: int | None = None,
        torch_seed: int | None = None,
        holdout_size: int | None = None,
    ) -> None:
        """Optionally pin regime, split seed, PyTorch masking seed, and holdout size for the next ``reset()``."""
        self._next_regime = regime
        self._next_seed = seed
        self._next_torch_seed = torch_seed
        self._next_holdout_size = holdout_size

    def _autocast(self) -> torch.amp.autocast:
        if self._amp_torch_dtype is not None and self._model_device.type == "cuda":
            return torch.amp.autocast(device_type="cuda", dtype=self._amp_torch_dtype)
        return torch.amp.autocast(device_type="cpu", enabled=False)

    def _resize_if_needed(self, imgs: torch.Tensor) -> torch.Tensor:
        if imgs.shape[-1] != self._target_img_size or imgs.shape[-2] != self._target_img_size:
            return F.interpolate(
                imgs,
                size=(self._target_img_size, self._target_img_size),
                mode="bilinear",
                align_corners=False,
            )
        return imgs

    def _forward_backward_batch(self, batch_idx: np.ndarray) -> tuple[float, float, float]:
        """Run single-pass masked MAE forward+backward and return ``(batch_rankme, batch_loss, grad_norm)``."""
        assert self._optimizer is not None  # noqa: S101
        self.mae.train()
        self._optimizer.zero_grad(set_to_none=True)

        batch_f = self._resize_if_needed(
            self.cache.images[batch_idx].to(self._model_device, non_blocking=True).float().div_(255.0)
        )
        # Always enable grad for the inner ViT-Tiny MAE even if the outer RL collector uses torch.no_grad().
        with torch.enable_grad():
            with self._autocast():
                views = self.mae.augment(batch_f)
                latent, mask, ids_restore = self.mae.encoder.forward_encoder(views, mask_ratio=self.mae.mask_ratio)
                assert mask is not None and ids_restore is not None  # noqa: S101
                pred = self.mae.decoder(latent, ids_restore)
                target = self.mae._reconstruction_target(views)  # noqa: SLF001
                loss_per_patch = (pred - target).pow(2).mean(dim=-1)
                loss = (loss_per_patch * mask).sum() / mask.sum().clamp_min(1.0)

            if self._scaler is not None:
                self._scaler.scale(loss).backward()
                self._scaler.unscale_(self._optimizer)
            else:
                loss.backward()
        b_loss = float(loss.detach().item())
        g_norm = grad_l2_norm(self.mae.parameters())
        if not np.isfinite(b_loss):
            b_loss = 10.0
        if not np.isfinite(g_norm):
            g_norm = 100.0

        # Mean-pool visible patch tokens from the masked forward pass (zero extra forward pass).
        vis_pooled = latent[:, 1:, :].detach().float().mean(dim=1)
        b_rankme = measurements.rankme(vis_pooled) if torch.isfinite(vis_pooled).all() else 1.0
        return b_rankme, b_loss, g_norm

    def _build_critic_obs(self, obs_np: np.ndarray, hm: HoldoutMetrics, prev_loss: float) -> np.ndarray:
        assert self._init_metrics is not None  # noqa: S101
        init_l = max(self._init_metrics.probe_loss, 1e-6)
        priv = np.array(
            [
                hm.probe_loss / init_l,
                hm.rankme / 32.0,
                (prev_loss - hm.probe_loss) / init_l,
            ],
            dtype=np.float32,
        )
        return np.concatenate([obs_np, priv], axis=0)

    def _reset(self, tensordict: TensorDictBase | None = None) -> TensorDictBase:
        self.mae.load_state_dict(self._base_state)
        self.mae.to(self._model_device)
        self.mae.train()

        if self.lr_random_range is not None:
            lo, hi = self.lr_random_range
            self._current_lr = float(np.exp(self._rng.uniform(np.log(lo), np.log(hi))))
        else:
            self._current_lr = self.base_lr

        if self.scaling_mode == "sgd_loss_scale":
            self._optimizer = torch.optim.SGD(
                self.mae.parameters(), lr=self._current_lr, momentum=0.9, weight_decay=0.05
            )
        else:
            self._optimizer = torch.optim.AdamW(
                self.mae.parameters(), lr=self._current_lr, betas=(0.9, 0.95), weight_decay=0.05
            )

        if self._next_torch_seed is not None:
            torch.manual_seed(self._next_torch_seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(self._next_torch_seed)
        split_rng = np.random.default_rng(self._next_seed) if self._next_seed is not None else self._rng
        ep_holdout_size = self._next_holdout_size if self._next_holdout_size is not None else self.holdout_size
        self._split = sample_episode_split(
            self.cache,
            regime=self._next_regime,
            holdout_size=ep_holdout_size,
            rng=split_rng,
            holdout_target_override=self.holdout_target_override,
        )
        self._next_regime = None
        self._next_seed = None
        self._next_torch_seed = None
        self._next_holdout_size = None

        self._batch_slices = []
        n_train = len(self._split.train_indices)
        for start in range(0, n_train, self.mae_batch_size):
            sl = self._split.train_indices[start : start + self.mae_batch_size]
            if len(sl) >= 4:
                self._batch_slices.append(sl)
            if self.max_steps is not None and len(self._batch_slices) >= self.max_steps:
                break
        if not self._batch_slices:
            raise ValueError("Episode produced zero valid minibatches.")

        # Pre-stage holdout images directly on model_device once per episode (upsampling once if needed).
        self._holdout_imgs = self._resize_if_needed(
            self.cache.images[self._split.holdout_indices].to(self._model_device).float().div_(255.0)
        )
        self._holdout_lbls = self._split.holdout_labels.to(self._model_device)
        if self._use_grad_scaler:
            self._scaler = torch.amp.GradScaler("cuda")
        self._init_metrics = evaluate_holdout(
            self.mae,
            self._holdout_imgs,
            self._holdout_lbls,
            num_classes=self._split.num_classes,
            device=self._model_device,
            ridge_alpha=self.ridge_alpha,
            eval_batch_size=self.mae_batch_size,
            amp_dtype=self._amp_torch_dtype,
            probe_type=self.probe_type,
            probe_reg=self.probe_reg,
        )
        self._prev_metrics = self._init_metrics
        self._prev_phi = rankme_collapse_potential(self._init_metrics.rankme, floor=self.rankme_floor)
        self._step_idx = 0
        self._ep_reward = 0.0
        self._ep_actions = []
        self._ep_skips = 0
        self._ep_min_loss = self._init_metrics.probe_loss
        self._ep_min_rankme = self._init_metrics.rankme

        self.tracker.reset(init_action=1.0)
        b_rm, b_loss, g_norm = self._forward_backward_batch(self._batch_slices[0])
        obs_np = self.tracker.observe(batch_rankme=b_rm, batch_loss=b_loss, unscaled_grad_norm=g_norm)
        self._last_obs = obs_np
        critic_np = self._build_critic_obs(obs_np, self._init_metrics, self._init_metrics.probe_loss)

        return TensorDict(
            {
                "observation": torch.from_numpy(obs_np).to(self._rl_device),
                "critic_obs": torch.from_numpy(critic_np).to(self._rl_device),
            },
            batch_size=torch.Size([]),
            device=self._rl_device,
        )

    def _apply_fp16_scaled_step(self, w_t: float) -> bool:
        """Apply scaled optimizer step through ``GradScaler`` for fp16 Tensor Core training on T4."""
        assert self._optimizer is not None and self._scaler is not None  # noqa: S101
        if w_t < self.skip_threshold:
            self._optimizer.zero_grad(set_to_none=True)
            self._scaler.update()
            return False

        params = [p for p in self.mae.parameters() if p.grad is not None]
        if self.scaling_mode == "update_scale":
            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
            for group in self._optimizer.param_groups:
                group["lr"] = self._current_lr * w_t
            self._scaler.step(self._optimizer)
            self._scaler.update()
            for group in self._optimizer.param_groups:
                group["lr"] = self._current_lr
        else:
            for p in params:
                assert p.grad is not None  # noqa: S101
                p.grad.mul_(w_t)
            torch.nn.utils.clip_grad_norm_(params, max_norm=1.0)
            self._scaler.step(self._optimizer)
            self._scaler.update()

        self._optimizer.zero_grad(set_to_none=True)
        return True

    def _step(self, tensordict: TensorDictBase) -> TensorDictBase:
        assert self._optimizer is not None  # noqa: S101
        assert self._split is not None  # noqa: S101
        assert self._holdout_imgs is not None and self._holdout_lbls is not None  # noqa: S101
        assert self._init_metrics is not None and self._prev_metrics is not None  # noqa: S101

        w_t = float(tensordict["action"].reshape(-1)[0].item())
        w_t = max(0.0, min(1.0, w_t))
        if self._scaler is not None:
            stepped = self._apply_fp16_scaled_step(w_t)
        else:
            stepped = apply_scaled_step(
                optimizer=self._optimizer,
                parameters=self.mae.parameters(),
                w_t=w_t,
                base_lr=self._current_lr,
                scaling_mode=self.scaling_mode,
                skip_threshold=self.skip_threshold,
            )
        self.tracker.record_action(w_t)
        self._ep_actions.append(w_t)
        if not stepped:
            self._ep_skips += 1

        hm = evaluate_holdout(
            self.mae,
            self._holdout_imgs,
            self._holdout_lbls,
            num_classes=self._split.num_classes,
            device=self._model_device,
            ridge_alpha=self.ridge_alpha,
            eval_batch_size=self.mae_batch_size,
            amp_dtype=self._amp_torch_dtype,
            probe_type=self.probe_type,
            probe_reg=self.probe_reg,
        )

        # Divergence / NaN guard: cap loss and cleanly terminate if high LR blows up weights or probe.
        init_l = max(self._init_metrics.probe_loss, 1e-6)
        max_allowed_loss = self.divergence_loss_cap * init_l
        diverged = (
            (not np.isfinite(hm.probe_loss)) or (not np.isfinite(hm.rankme)) or (hm.probe_loss > max_allowed_loss)
        )
        bad_loss = (not np.isfinite(hm.probe_loss)) or (hm.probe_loss > max_allowed_loss)
        safe_loss = max_allowed_loss if bad_loss else hm.probe_loss
        safe_rm = 1.0 if not np.isfinite(hm.rankme) else hm.rankme
        safe_acc = 0.0 if diverged else hm.probe_acc
        hm_safe = HoldoutMetrics(probe_loss=safe_loss, probe_acc=safe_acc, rankme=safe_rm)

        # Pure potential-delta reward (normalized probe loss + capped RankMe potential).
        probe_reward = self.probe_reward_scale * (self._prev_metrics.probe_loss - hm_safe.probe_loss) / init_l
        phi_now = rankme_collapse_potential(hm_safe.rankme, floor=self.rankme_floor)
        rank_reward = self.rankme_reward_scale * (phi_now - self._prev_phi)
        reward = float(probe_reward + rank_reward)

        prev_loss = self._prev_metrics.probe_loss
        self._prev_metrics = hm_safe
        self._prev_phi = phi_now
        self._ep_reward += reward
        self._ep_min_loss = min(self._ep_min_loss, hm_safe.probe_loss)
        self._ep_min_rankme = min(self._ep_min_rankme, hm_safe.rankme)
        self._step_idx += 1

        done = diverged or (self._step_idx >= len(self._batch_slices))
        if not done:
            b_rm, b_loss, g_norm = self._forward_backward_batch(self._batch_slices[self._step_idx])
            obs_np = self.tracker.observe(batch_rankme=b_rm, batch_loss=b_loss, unscaled_grad_norm=g_norm)
            self._last_obs = obs_np
        else:
            obs_np = self._last_obs
            n_steps = max(len(self._ep_actions), 1)
            self.last_episode_summary = EpisodeSummary(
                regime=self._split.regime,
                target_name=self._split.target_name,
                base_lr=self._current_lr,
                steps=self._step_idx,
                init_probe_loss=self._init_metrics.probe_loss,
                final_probe_loss=hm_safe.probe_loss,
                min_probe_loss=self._ep_min_loss,
                init_probe_acc=self._init_metrics.probe_acc,
                final_probe_acc=hm_safe.probe_acc,
                init_rankme=self._init_metrics.rankme,
                final_rankme=hm_safe.rankme,
                min_rankme=self._ep_min_rankme,
                total_reward=self._ep_reward,
                mean_action=float(np.mean(self._ep_actions)),
                skip_fraction=float(self._ep_skips / n_steps),
                diverged=diverged,
            )

        critic_np = self._build_critic_obs(obs_np, hm_safe, prev_loss)
        return TensorDict(
            {
                "observation": torch.from_numpy(obs_np).to(self._rl_device),
                "critic_obs": torch.from_numpy(critic_np).to(self._rl_device),
                "reward": torch.tensor([reward], dtype=torch.float32, device=self._rl_device),
                "done": torch.tensor([done], dtype=torch.bool, device=self._rl_device),
                "terminated": torch.tensor([done], dtype=torch.bool, device=self._rl_device),
            },
            batch_size=torch.Size([]),
            device=self._rl_device,
        )
