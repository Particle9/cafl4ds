"""Phase 1 baseline sweep: constant LR (w=1), no-adapt (w=0), and random scaling (w~U(0,1)).

Runs every-batch holdout Ridge Regression + RankMe evaluation across the three blended
stream regimes (``iid``, ``weather_blocked``, ``timeofday_blocked``) with orthogonal probe
targets. Designed to validate the Phase 1 gate before spending Colab credits on PPO.

Example (Colab L4 with pre-resized cache and MAE-Lite checkpoint):
    python scripts/rl_phase1_baseline.py \
        --cache-dir /content/bdd100k_224_cache \
        --checkpoint /content/drive/MyDrive/mae_tiny_400e.pth.tar \
        --lrs 1e-5 3e-5 1e-4 3e-4 1e-3 \
        --bf16 --output outputs/phase1_baselines.json

Example (fast local CPU smoke test on synthetic data):
    python scripts/rl_phase1_baseline.py --synthetic --max-steps 8 --lrs 1e-4 3e-4
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from loguru import logger

from cafl4ds import measurements
from cafl4ds.rl.cache import BDDAttributeCache, load_bdd_cache, make_synthetic_bdd_cache
from cafl4ds.rl.checkpoint import load_vit_tiny_mae, warmup_mae_decoder
from cafl4ds.rl.online_stats import OnlineZScoreTracker
from cafl4ds.rl.probes import evaluate_holdout
from cafl4ds.rl.step import ScalingMode, apply_scaled_step, grad_l2_norm
from cafl4ds.rl.streams import ALL_REGIMES, StreamRegime, sample_episode_split
from cafl4ds.ssl.mae import MAE


def run_single_episode(
    base_state_dict: dict[str, torch.Tensor],
    mae: MAE,
    cache: BDDAttributeCache,
    regime: StreamRegime,
    base_lr: float,
    policy_mode: str,
    batch_size: int,
    holdout_size: int,
    scaling_mode: ScalingMode,
    skip_threshold: float,
    ridge_alpha: float,
    device: torch.device,
    use_bf16: bool,
    seed: int,
    max_steps: int | None = None,
) -> dict[str, Any]:
    """Run one continual-adaptation pass under a baseline policy and collect every-batch metrics."""
    mae.load_state_dict(base_state_dict)
    mae.to(device)
    mae.train()

    rng = np.random.default_rng(seed)
    split = sample_episode_split(cache, regime=regime, holdout_size=holdout_size, rng=rng)
    holdout_imgs = cache.images[split.holdout_indices]
    holdout_lbls = split.holdout_labels

    if scaling_mode == "sgd_loss_scale":
        optimizer: torch.optim.Optimizer = torch.optim.SGD(
            mae.parameters(), lr=base_lr, momentum=0.9, weight_decay=0.05
        )
    else:
        optimizer = torch.optim.AdamW(mae.parameters(), lr=base_lr, betas=(0.9, 0.95), weight_decay=0.05)

    tracker = OnlineZScoreTracker(window_size=8)
    init_metrics = evaluate_holdout(
        mae,
        holdout_imgs,
        holdout_lbls,
        num_classes=split.num_classes,
        device=device,
        ridge_alpha=ridge_alpha,
        eval_batch_size=batch_size,
        use_bf16=use_bf16,
    )

    autocast_ctx = (
        torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16)
        if use_bf16 and device.type == "cuda"
        else torch.amp.autocast(device_type="cpu", enabled=False)
    )

    prev_probe_loss = init_metrics.probe_loss
    probe_losses = [init_metrics.probe_loss]
    probe_accs = [init_metrics.probe_acc]
    holdout_rankmes = [init_metrics.rankme]
    step_rewards: list[float] = []
    batch_losses: list[float] = []
    grad_norms: list[float] = []
    actions: list[float] = []
    z_history: list[list[float]] = []

    t0 = time.perf_counter()
    num_train = len(split.train_indices)
    step_idx = 0
    for start in range(0, num_train, batch_size):
        if max_steps is not None and step_idx >= max_steps:
            break
        batch_idx = split.train_indices[start : start + batch_size]
        if len(batch_idx) < 4:
            continue

        batch_f = cache.images[batch_idx].to(device, non_blocking=True).float().div_(255.0)
        optimizer.zero_grad(set_to_none=True)

        with autocast_ctx:
            loss = mae.training_step(batch_f)
        loss.backward()

        b_loss = float(loss.detach().item())
        g_norm = grad_l2_norm(mae.parameters())
        with torch.no_grad(), autocast_ctx:
            b_z = mae.encoder.embed(batch_f).float()
        b_rankme = measurements.rankme(b_z)

        obs = tracker.observe(batch_rankme=b_rankme, batch_loss=b_loss, unscaled_grad_norm=g_norm)
        z_history.append(obs[-tracker.step_dim :].tolist())

        if policy_mode == "zero":
            w_t = 0.0
        elif policy_mode == "ones":
            w_t = 1.0
        elif policy_mode == "uniform":
            w_t = float(rng.uniform(0.0, 1.0))
        else:
            raise ValueError(f"Unknown policy_mode: {policy_mode!r}")

        apply_scaled_step(
            optimizer=optimizer,
            parameters=mae.parameters(),
            w_t=w_t,
            base_lr=base_lr,
            scaling_mode=scaling_mode,
            skip_threshold=skip_threshold,
        )
        tracker.record_action(w_t)

        hm = evaluate_holdout(
            mae,
            holdout_imgs,
            holdout_lbls,
            num_classes=split.num_classes,
            device=device,
            ridge_alpha=ridge_alpha,
            eval_batch_size=batch_size,
            use_bf16=use_bf16,
        )
        reward = prev_probe_loss - hm.probe_loss
        prev_probe_loss = hm.probe_loss

        probe_losses.append(hm.probe_loss)
        probe_accs.append(hm.probe_acc)
        holdout_rankmes.append(hm.rankme)
        step_rewards.append(reward)
        batch_losses.append(b_loss)
        grad_norms.append(g_norm)
        actions.append(w_t)
        step_idx += 1

    elapsed = time.perf_counter() - t0
    return {
        "regime": regime,
        "target_name": split.target_name,
        "num_classes": split.num_classes,
        "policy_mode": policy_mode,
        "base_lr": base_lr,
        "scaling_mode": scaling_mode,
        "steps": step_idx,
        "elapsed_sec": round(elapsed, 2),
        "init_probe_loss": init_metrics.probe_loss,
        "final_probe_loss": probe_losses[-1],
        "delta_probe_loss": init_metrics.probe_loss - probe_losses[-1],
        "init_probe_acc": init_metrics.probe_acc,
        "final_probe_acc": probe_accs[-1],
        "init_rankme": init_metrics.rankme,
        "final_rankme": holdout_rankmes[-1],
        "mean_step_reward": float(np.mean(step_rewards)) if step_rewards else 0.0,
        "std_step_reward": float(np.std(step_rewards)) if step_rewards else 0.0,
        "mean_grad_norm": float(np.mean(grad_norms)) if grad_norms else 0.0,
        "mean_action": float(np.mean(actions)) if actions else 0.0,
        "probe_losses": probe_losses,
        "probe_accs": probe_accs,
        "holdout_rankmes": holdout_rankmes,
    }


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Phase 1 constant-LR & baseline sweep for ViT-Tiny MAE.")
    parser.add_argument("--cache-dir", type=Path, default=None, help="Path to pre-resized BDD100k cache.")
    parser.add_argument("--checkpoint", type=Path, default=None, help="Path to MAE-Lite or episode-0 checkpoint.")
    parser.add_argument("--synthetic", action="store_true", help="Run on synthetic data for fast local smoke test.")
    parser.add_argument("--max-images", type=int, default=None, help="Optional image cap (e.g. 15000 for fast run).")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--holdout-size", type=int, default=512)
    parser.add_argument("--lrs", type=float, nargs="+", default=[1e-5, 3e-5, 1e-4, 3e-4, 1e-3])
    parser.add_argument("--regimes", nargs="+", choices=ALL_REGIMES, default=list(ALL_REGIMES))
    parser.add_argument(
        "--scaling-mode",
        choices=("update_scale", "loss_scale", "sgd_loss_scale"),
        default="update_scale",
    )
    parser.add_argument("--skip-threshold", type=float, default=0.05)
    parser.add_argument("--ridge-alpha", type=float, default=1.0)
    parser.add_argument("--warmup-decoder-steps", type=int, default=200)
    parser.add_argument("--save-episode0", type=Path, default=None, help="Save warmed-up episode-0 checkpoint here.")
    parser.add_argument("--max-steps", type=int, default=None, help="Optional cap on batches per episode.")
    parser.add_argument("--bf16", action="store_true", help="Enable bf16 autocast on CUDA.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, default=Path("outputs/phase1_baselines.json"))
    return parser.parse_args()


def main() -> None:
    """Execute the Phase 1 baseline sweep and save JSON results."""
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Running Phase 1 baselines on device={device} (bf16={args.bf16})")

    if args.synthetic:
        img_size = 32
        patch_size = 8
        cache = make_synthetic_bdd_cache(num_images=512, img_size=img_size, seed=args.seed)
        batch_size = min(args.batch_size, 32)
        holdout_size = min(args.holdout_size, 128)
        mae, has_decoder = load_vit_tiny_mae(
            checkpoint_path=None,
            img_size=img_size,
            patch_size=patch_size,
            embed_dim=64,
            depth=2,
            num_heads=4,
            decoder_dim=32,
            decoder_depth=1,
            decoder_heads=4,
        )
    else:
        if args.cache_dir is None:
            raise ValueError("Pass --cache-dir (or --synthetic for a smoke test).")
        cache = load_bdd_cache(args.cache_dir, max_images=args.max_images)
        batch_size = args.batch_size
        holdout_size = args.holdout_size
        mae, has_decoder = load_vit_tiny_mae(checkpoint_path=args.checkpoint, img_size=args.img_size)
        if not has_decoder and args.warmup_decoder_steps > 0:
            logger.info(f"Running one-time decoder warmup ({args.warmup_decoder_steps} steps)...")
            warmup_mae_decoder(
                mae,
                cache.images,
                steps=args.warmup_decoder_steps,
                batch_size=batch_size,
                device=device,
                use_bf16=args.bf16,
                save_path=args.save_episode0,
            )

    base_state = copy.deepcopy(mae.state_dict())
    results: list[dict[str, Any]] = []

    for regime in args.regimes:
        # No-adaptation sanity floor (w=0) once per regime.
        res_zero = run_single_episode(
            base_state_dict=base_state,
            mae=mae,
            cache=cache,
            regime=regime,
            base_lr=args.lrs[0],
            policy_mode="zero",
            batch_size=batch_size,
            holdout_size=holdout_size,
            scaling_mode=args.scaling_mode,
            skip_threshold=args.skip_threshold,
            ridge_alpha=args.ridge_alpha,
            device=device,
            use_bf16=args.bf16,
            seed=args.seed,
            max_steps=args.max_steps,
        )
        results.append(res_zero)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
        logger.info(
            f"[{regime} | target={res_zero['target_name']}] w=0 floor: "
            f"probe_loss={res_zero['final_probe_loss']:.4f} acc={res_zero['final_probe_acc']:.3f} "
            f"rankme={res_zero['final_rankme']:.1f} ({res_zero['elapsed_sec']}s)"
        )

        for lr in args.lrs:
            for mode in ("ones", "uniform"):
                res = run_single_episode(
                    base_state_dict=base_state,
                    mae=mae,
                    cache=cache,
                    regime=regime,
                    base_lr=lr,
                    policy_mode=mode,
                    batch_size=batch_size,
                    holdout_size=holdout_size,
                    scaling_mode=args.scaling_mode,
                    skip_threshold=args.skip_threshold,
                    ridge_alpha=args.ridge_alpha,
                    device=device,
                    use_bf16=args.bf16,
                    seed=args.seed,
                    max_steps=args.max_steps,
                )
                results.append(res)
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
                logger.info(
                    f"[{regime} | {mode:7s} | lr={lr:.1e}] "
                    f"probe_loss {res['init_probe_loss']:.4f}->{res['final_probe_loss']:.4f} "
                    f"(delta={res['delta_probe_loss']:+.4f}) "
                    f"acc={res['final_probe_acc']:.3f} rankme={res['final_rankme']:.1f} "
                    f"({res['elapsed_sec']}s)"
                )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info(f"Saved Phase 1 baseline results to {args.output}")


if __name__ == "__main__":
    main()
