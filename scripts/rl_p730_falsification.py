"""P7.3.0: Fast falsification benchmark — Open-loop cosine/linear schedules & online heuristic vs. RL.

Evaluates open-loop LR-scaling schedules (cosine decay, warmup+cosine, horizon-mismatched cosine)
and a simple holdout-free online heuristic on the exact same seeded 61k train and untouched 8.8k
val suites used in P7.2.0 and P7.2.1.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from loguru import logger

from cafl4ds.rl.cache import BDDAttributeCache, load_bdd_cache, make_synthetic_bdd_cache
from cafl4ds.rl.checkpoint import load_vit_tiny_mae
from cafl4ds.rl.env import ContinualMAEEnv, EpisodeSummary
from cafl4ds.rl.streams import ALL_REGIMES, StreamRegime

PolicyFn = Callable[[int, int, np.ndarray], float]


def make_cosine_policy(w_max: float, w_min: float = 0.05, horizon_override: int | None = None) -> PolicyFn:
    """Open-loop cosine decay from ``w_max`` to ``w_min`` over episode horizon ``T`` (or fixed ``horizon_override``)."""

    def _policy(step_idx: int, total_steps: int, _obs: np.ndarray) -> float:
        denom = max(1, (horizon_override if horizon_override is not None else total_steps) - 1)
        prog = min(1.0, max(0.0, step_idx / denom))
        return float(w_min + 0.5 * (w_max - w_min) * (1.0 + math.cos(math.pi * prog)))

    return _policy


def make_warmup_cosine_policy(w_max: float, w_min: float = 0.05, warmup_frac: float = 0.05) -> PolicyFn:
    """Open-loop linear warmup followed by cosine decay to ``w_min``."""

    def _policy(step_idx: int, total_steps: int, _obs: np.ndarray) -> float:
        warmup = max(2, int(round(total_steps * warmup_frac)))
        if step_idx < warmup:
            return float(w_min + (w_max - w_min) * ((step_idx + 1) / warmup))
        denom = max(1, total_steps - warmup - 1)
        prog = min(1.0, max(0.0, (step_idx - warmup) / denom))
        return float(w_min + 0.5 * (w_max - w_min) * (1.0 + math.cos(math.pi * prog)))

    return _policy


def make_online_heuristic_policy() -> PolicyFn:
    """Simple 5-line holdout-free closed-loop heuristic using the latest 6D online feature slice.

    Actor observation layout (latest 6 scalars):
    ``[z_rankme, z_loss, z_grad_norm, loss_to_init, grad_to_init, prev_w]``.
    """

    def _policy(_step_idx: int, _total_steps: int, obs: np.ndarray) -> float:
        z_rm, z_loss, _z_grad, _loss_to_init, grad_to_init, _prev_w = obs[-6:]
        w_phase = 0.10 + 0.55 * float(np.clip(grad_to_init, 0.0, 1.2))
        div_mult = float(np.clip(1.0 + 0.15 * float(z_rm), 0.5, 1.4))
        loss_mult = 0.5 if float(z_loss) > 2.0 else 1.0
        return float(np.clip(w_phase * div_mult * loss_mult, 0.0, 1.0))

    return _policy


def _run_policy_episode(
    env: ContinualMAEEnv,
    policy_fn: PolicyFn,
    regime: StreamRegime,
    seed: int,
    eval_holdout_size: int,
) -> EpisodeSummary:
    """Run one seeded deterministic episode under ``policy_fn``."""
    env.configure_next_episode(regime=regime, seed=seed, torch_seed=seed, holdout_size=eval_holdout_size)
    td = env.reset()
    assert env._split is not None  # noqa: S101, SLF001
    n_stream = len(env._split.train_indices)  # noqa: SLF001
    est_steps = max(1, math.ceil(n_stream / env.mae_batch_size))
    if env.max_steps is not None:
        est_steps = min(est_steps, env.max_steps)

    step_idx = 0
    while True:
        obs_np = td["observation"].detach().cpu().numpy()
        w_val = float(np.clip(policy_fn(step_idx, est_steps, obs_np), 0.0, 1.0))
        td["action"] = torch.tensor([w_val], dtype=torch.float32, device=env._rl_device)  # noqa: SLF001
        out = env.step(td)
        step_idx += 1
        if bool(out["next", "done"].item()):
            break
        td = out["next"]
    assert env.last_episode_summary is not None  # noqa: S101
    return env.last_episode_summary


def _summary_to_row(summary: EpisodeSummary, seed: int) -> dict[str, Any]:
    row = asdict(summary)
    row["seed"] = seed
    row["norm_delta_loss"] = float(
        (summary.init_probe_loss - summary.final_probe_loss) / max(summary.init_probe_loss, 1e-6)
    )
    return row


def _summarize_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    by_regime: dict[str, dict[str, float]] = {}
    for reg in ALL_REGIMES:
        sub = [r for r in runs if r["regime"] == reg]
        if sub:
            by_regime[reg] = {
                "mean_reward": float(np.mean([r["total_reward"] for r in sub])),
                "mean_norm_delta_loss": float(np.mean([r["norm_delta_loss"] for r in sub])),
                "mean_final_acc": float(np.mean([r["final_probe_acc"] for r in sub])),
                "mean_min_rankme": float(np.mean([r["min_rankme"] for r in sub])),
                "mean_final_rankme": float(np.mean([r["final_rankme"] for r in sub])),
                "mean_action": float(np.mean([r["mean_action"] for r in sub])),
            }
    return {
        "mean_reward": float(np.mean([r["total_reward"] for r in runs])),
        "mean_norm_delta_loss": float(np.mean([r["norm_delta_loss"] for r in runs])),
        "mean_final_acc": float(np.mean([r["final_probe_acc"] for r in runs])),
        "mean_min_rankme": float(np.mean([r["min_rankme"] for r in runs])),
        "mean_final_rankme": float(np.mean([r["final_rankme"] for r in runs])),
        "mean_action": float(np.mean([r["mean_action"] for r in runs])),
        "mean_skip_fraction": float(np.mean([r["skip_fraction"] for r in runs])),
        "by_regime": by_regime,
        "runs": runs,
    }


def _evaluate_suite(
    env: ContinualMAEEnv,
    policies: list[tuple[str, PolicyFn]],
    eval_seeds: list[int],
    eval_holdout_size: int,
    tag: str,
    save_cb: Callable[[str, dict[str, Any]], None],
) -> dict[str, Any]:
    suite: dict[str, Any] = {}
    for label, fn in policies:
        t0 = time.perf_counter()
        runs = [
            _summary_to_row(_run_policy_episode(env, fn, reg, s, eval_holdout_size), s)
            for reg in ALL_REGIMES
            for s in eval_seeds
        ]
        summary = _summarize_runs(runs)
        suite[label] = summary
        save_cb(label, summary)
        dt = time.perf_counter() - t0
        logger.info(
            f"  [{tag} {label:16s}] R={summary['mean_reward']:+.3f} "
            f"dL={summary['mean_norm_delta_loss']:+.3f} acc={summary['mean_final_acc']:.3f} "
            f"finRM={summary['mean_final_rankme']:.1f} minRM={summary['mean_min_rankme']:.1f} "
            f"w={summary['mean_action']:.3f} ({dt:.1f}s)"
        )
    return suite


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="P7.3.0 fast falsification: cosine & heuristic vs. RL.")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--val-cache-dir", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--eval-holdout-size", type=int, default=512)
    parser.add_argument("--base-lr", type=float, default=5e-3)
    parser.add_argument("--skip-threshold", type=float, default=0.01)
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=[9001, 9002])
    parser.add_argument("--amp-dtype", choices=("none", "bf16", "fp16"), default="bf16")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--output", type=Path, default=Path("/content/p730_out/results.json"))
    return parser.parse_args()


def main() -> None:
    """Run P7.3.0 falsification suite on train and optional untouched val caches."""
    args = parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    model_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    val_cache: BDDAttributeCache | None
    if args.synthetic:
        train_cache = make_synthetic_bdd_cache(num_images=512, img_size=32, seed=0)
        val_cache = make_synthetic_bdd_cache(num_images=256, img_size=32, seed=1)
        batch_size = 32
        eval_holdout_size = 64
        max_steps = args.max_steps or 6
        mae, _ = load_vit_tiny_mae(
            checkpoint_path=None,
            img_size=32,
            patch_size=8,
            embed_dim=64,
            depth=2,
            num_heads=4,
            decoder_dim=32,
            decoder_depth=1,
            decoder_heads=4,
        )
    else:
        if args.cache_dir is None:
            raise ValueError("Pass --cache-dir (or --synthetic).")
        train_cache = load_bdd_cache(args.cache_dir)
        val_cache = load_bdd_cache(args.val_cache_dir) if args.val_cache_dir is not None else None
        batch_size = args.batch_size
        eval_holdout_size = args.eval_holdout_size
        max_steps = args.max_steps
        mae, _ = load_vit_tiny_mae(checkpoint_path=args.checkpoint, img_size=args.img_size)

    amp_str = None if args.amp_dtype == "none" else args.amp_dtype
    train_env = ContinualMAEEnv(
        mae=mae,
        cache=train_cache,
        base_lr=args.base_lr,
        batch_size=batch_size,
        holdout_size=eval_holdout_size,
        window_size=8,
        scaling_mode="update_scale",
        skip_threshold=args.skip_threshold,
        ridge_alpha=1.0,
        probe_reward_scale=10.0,
        rankme_floor=11.0,
        rankme_reward_scale=2.0,
        max_steps=max_steps,
        model_device=model_device,
        rl_device="cpu",
        amp_dtype=amp_str,
        seed=0,
    )

    train_policies: list[tuple[str, PolicyFn]] = [
        ("cosine_1.0", make_cosine_policy(1.0, 0.05)),
        ("cosine_0.8", make_cosine_policy(0.8, 0.05)),
        ("cosine_0.6", make_cosine_policy(0.6, 0.05)),
        ("cosine_0.4", make_cosine_policy(0.4, 0.05)),
        ("warmup_cos_0.8", make_warmup_cosine_policy(0.8, 0.05, warmup_frac=0.05)),
        ("cos_0.8_T60", make_cosine_policy(0.8, 0.05, horizon_override=60)),
        ("heuristic_v1", make_online_heuristic_policy()),
    ]

    results: dict[str, Any] = {
        "config": {
            "base_lr": args.base_lr,
            "skip_threshold": args.skip_threshold,
            "eval_seeds": args.eval_seeds,
            "eval_holdout_size": eval_holdout_size,
            "amp_dtype": args.amp_dtype,
        },
        "train_eval": {},
        "val_eval": {},
    }

    def _save_train(label: str, summary: dict[str, Any]) -> None:
        results["train_eval"][label] = summary
        args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    logger.info(f"P7.3.0 train eval ({len(train_policies)} policies, seeds={args.eval_seeds})...")
    _evaluate_suite(train_env, train_policies, args.eval_seeds, eval_holdout_size, "TRAIN", _save_train)

    if val_cache is not None:
        train_env.restore_base_weights()
        val_env = ContinualMAEEnv(
            mae=mae,
            cache=val_cache,
            base_lr=args.base_lr,
            batch_size=batch_size,
            holdout_size=eval_holdout_size,
            window_size=8,
            scaling_mode="update_scale",
            skip_threshold=args.skip_threshold,
            ridge_alpha=1.0,
            probe_reward_scale=10.0,
            rankme_floor=11.0,
            rankme_reward_scale=2.0,
            max_steps=max_steps,
            model_device=model_device,
            rl_device="cpu",
            amp_dtype=amp_str,
            seed=0,
        )
        val_policies: list[tuple[str, PolicyFn]] = [
            ("cosine_1.0", make_cosine_policy(1.0, 0.05)),
            ("cosine_0.8", make_cosine_policy(0.8, 0.05)),
            ("cosine_0.6", make_cosine_policy(0.6, 0.05)),
            ("cosine_0.4", make_cosine_policy(0.4, 0.05)),
            ("warmup_cos_0.8", make_warmup_cosine_policy(0.8, 0.05, warmup_frac=0.09)),
            ("cos_0.8_T240", make_cosine_policy(0.8, 0.05, horizon_override=240)),
            ("heuristic_v1", make_online_heuristic_policy()),
        ]

        def _save_val(label: str, summary: dict[str, Any]) -> None:
            results["val_eval"][label] = summary
            args.output.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

        logger.info(f"P7.3.0 untouched val eval ({len(val_policies)} policies, seeds={args.eval_seeds})...")
        _evaluate_suite(val_env, val_policies, args.eval_seeds, eval_holdout_size, "VAL", _save_val)

    logger.info(f"P7.3.0 complete! Saved to {args.output}")


if __name__ == "__main__":
    main()
