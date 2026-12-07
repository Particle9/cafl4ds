"""Phase 2 TorchRL Asymmetric Beta-PPO training script for continual ViT-Tiny MAE adaptation.

Runs on the fast 15k-image BDD100k prototype (``holdout_size=256``, ``base_lr=3e-4``,
single-pass masked-token batch RankMe, pure potential-delta reward with ``gamma=0.998``)
and periodically evaluates the frozen deterministic actor against matched ``ones``,
``uniform``, and ``zero`` baselines across all three blended stream regimes.

Example (Colab L4):
    python -u scripts/rl_phase2_train.py \
        --cache-dir /content/bdd100k_224_cache \
        --checkpoint /content/mae_tiny_400e.pth.tar \
        --max-images 15000 --holdout-size 256 --base-lr 3e-4 \
        --episodes 240 --episodes-per-update 6 --eval-every 30 \
        --bf16 --output-dir /content/phase2_out

Example (fast local CPU smoke test):
    python scripts/rl_phase2_train.py --synthetic --max-steps 4 --episodes 6 --episodes-per-update 3 --eval-every 3
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from loguru import logger
from tensordict import TensorDict
from tensordict.nn import InteractionType, set_interaction_type
from torchrl.envs.utils import step_mdp
from torchrl.modules import ProbabilisticActor

from cafl4ds.rl.cache import load_bdd_cache, make_synthetic_bdd_cache
from cafl4ds.rl.checkpoint import load_vit_tiny_mae
from cafl4ds.rl.env import ContinualMAEEnv, EpisodeSummary
from cafl4ds.rl.ppo import build_asymmetric_ppo, ppo_update_batch, save_ppo_checkpoint
from cafl4ds.rl.step import ScalingMode
from cafl4ds.rl.streams import ALL_REGIMES, StreamRegime


def collect_episode(
    env: ContinualMAEEnv,
    actor: ProbabilisticActor,
    regime: StreamRegime | None = None,
    seed: int | None = None,
    deterministic: bool = False,
) -> tuple[TensorDict, EpisodeSummary]:
    """Roll out one full episode in ``env`` and return ``(stacked_transitions_td, summary)``."""
    env.configure_next_episode(regime=regime, seed=seed)
    td = env.reset()
    transitions: list[TensorDict] = []

    mode = InteractionType.DETERMINISTIC if deterministic else InteractionType.RANDOM
    with set_interaction_type(mode):
        while True:
            with torch.no_grad():
                td = actor(td)
            step_out = env.step(td)
            transitions.append(step_out.clone())
            done = bool(step_out["next", "done"].item())
            if done:
                break
            td = step_mdp(step_out)

    assert env.last_episode_summary is not None  # noqa: S101
    return TensorDict.stack(transitions, dim=0), env.last_episode_summary


def run_fixed_baseline(
    env: ContinualMAEEnv,
    policy_mode: str,
    regime: StreamRegime,
    seed: int,
) -> EpisodeSummary:
    """Evaluate a non-RL baseline (``zero``, ``ones``, ``uniform``) on the exact same episode split."""
    env.configure_next_episode(regime=regime, seed=seed)
    td = env.reset()
    if policy_mode == "zero":
        assert env._split is not None and env._init_metrics is not None  # noqa: SLF001, S101
        im = env._init_metrics  # noqa: SLF001
        return EpisodeSummary(
            regime=env._split.regime,  # noqa: SLF001
            target_name=env._split.target_name,  # noqa: SLF001
            base_lr=env._current_lr,  # noqa: SLF001
            steps=len(env._batch_slices),  # noqa: SLF001
            init_probe_loss=im.probe_loss,
            final_probe_loss=im.probe_loss,
            min_probe_loss=im.probe_loss,
            init_probe_acc=im.probe_acc,
            final_probe_acc=im.probe_acc,
            init_rankme=im.rankme,
            final_rankme=im.rankme,
            min_rankme=im.rankme,
            total_reward=0.0,
            mean_action=0.0,
            skip_fraction=1.0,
        )

    rng = np.random.default_rng(seed + 10_000)

    while True:
        if policy_mode == "ones":
            w = 1.0
        elif policy_mode == "uniform":
            w = float(rng.uniform(0.0, 1.0))
        else:
            raise ValueError(f"Unknown baseline policy_mode: {policy_mode!r}")
        td["action"] = torch.tensor([w], dtype=torch.float32, device=env.device)
        step_out = env.step(td)
        if bool(step_out["next", "done"].item()):
            break
        td = step_mdp(step_out)

    assert env.last_episode_summary is not None  # noqa: S101
    return env.last_episode_summary


def evaluate_actor_suite(
    env: ContinualMAEEnv,
    actor: ProbabilisticActor,
    eval_seeds: list[int],
) -> dict[str, Any]:
    """Evaluate deterministic PPO actor on all 3 regimes × ``eval_seeds``."""
    per_run: list[dict[str, Any]] = []
    for regime in ALL_REGIMES:
        for s in eval_seeds:
            _, summary = collect_episode(env, actor, regime=regime, seed=s, deterministic=True)
            row = asdict(summary)
            row["seed"] = s
            row["norm_delta_loss"] = (summary.init_probe_loss - summary.final_probe_loss) / max(
                summary.init_probe_loss, 1e-6
            )
            per_run.append(row)

    return {
        "mean_reward": float(np.mean([r["total_reward"] for r in per_run])),
        "mean_norm_delta_loss": float(np.mean([r["norm_delta_loss"] for r in per_run])),
        "mean_final_acc": float(np.mean([r["final_probe_acc"] for r in per_run])),
        "mean_min_rankme": float(np.mean([r["min_rankme"] for r in per_run])),
        "mean_action": float(np.mean([r["mean_action"] for r in per_run])),
        "mean_skip_fraction": float(np.mean([r["skip_fraction"] for r in per_run])),
        "runs": per_run,
    }


def evaluate_baseline_suite(env: ContinualMAEEnv, eval_seeds: list[int]) -> dict[str, dict[str, Any]]:
    """Run matched ``zero``, ``ones``, and ``uniform`` baselines on the exact eval suite."""
    suite: dict[str, dict[str, Any]] = {}
    for mode in ("zero", "ones", "uniform"):
        runs: list[dict[str, Any]] = []
        for regime in ALL_REGIMES:
            for s in eval_seeds:
                summary = run_fixed_baseline(env, policy_mode=mode, regime=regime, seed=s)
                row = asdict(summary)
                row["seed"] = s
                row["norm_delta_loss"] = (summary.init_probe_loss - summary.final_probe_loss) / max(
                    summary.init_probe_loss, 1e-6
                )
                runs.append(row)
        suite[mode] = {
            "mean_reward": float(np.mean([r["total_reward"] for r in runs])),
            "mean_norm_delta_loss": float(np.mean([r["norm_delta_loss"] for r in runs])),
            "mean_final_acc": float(np.mean([r["final_probe_acc"] for r in runs])),
            "mean_min_rankme": float(np.mean([r["min_rankme"] for r in runs])),
            "mean_action": float(np.mean([r["mean_action"] for r in runs])),
            "runs": runs,
        }
        st = suite[mode]
        logger.info(
            f"  baseline[{mode:7s}] reward={st['mean_reward']:+.3f} "
            f"norm_dL={st['mean_norm_delta_loss']:+.3f} "
            f"acc={st['mean_final_acc']:.3f} min_RM={st['mean_min_rankme']:.1f}"
        )
    return suite


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Phase 2 TorchRL Asymmetric Beta-PPO training.")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--synthetic", action="store_true", help="Fast CPU smoke test on synthetic data.")
    parser.add_argument("--max-images", type=int, default=15000)
    parser.add_argument("--img-size", type=int, default=224)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--holdout-size", type=int, default=256)
    parser.add_argument("--window-size", type=int, default=8)
    parser.add_argument("--base-lr", type=float, default=3e-4)
    parser.add_argument(
        "--scaling-mode",
        choices=("update_scale", "loss_scale", "sgd_loss_scale"),
        default="update_scale",
    )
    parser.add_argument("--skip-threshold", type=float, default=0.05)
    parser.add_argument("--ridge-alpha", type=float, default=1.0)
    parser.add_argument("--probe-reward-scale", type=float, default=10.0)
    parser.add_argument("--rankme-floor", type=float, default=11.0)
    parser.add_argument("--rankme-reward-scale", type=float, default=2.0)
    parser.add_argument("--episodes", type=int, default=240)
    parser.add_argument("--episodes-per-update", type=int, default=6)
    parser.add_argument("--eval-every", type=int, default=30)
    parser.add_argument("--eval-seeds", type=int, nargs="+", default=[9001, 9002])
    parser.add_argument("--hidden-dim", type=int, default=64)
    parser.add_argument("--gamma", type=float, default=0.998)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-epsilon", type=float, default=0.2)
    parser.add_argument("--entropy-coeff", type=float, default=0.01)
    parser.add_argument("--ppo-lr", type=float, default=3e-4)
    parser.add_argument("--ppo-epochs", type=int, default=4)
    parser.add_argument("--minibatch-size", type=int, default=64)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--bf16", action="store_true")
    parser.add_argument("--amp-dtype", choices=("none", "bf16", "fp16"), default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/phase2_ppo"))
    return parser.parse_args()


def _save_history(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def main() -> None:
    """Run Phase 2 Asymmetric Beta-PPO training and matched evaluation."""
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    model_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rl_device = torch.device("cpu")  # 32D MLP updates are tiny and fast on CPU without device thrashing.
    amp_dtype = args.amp_dtype if args.amp_dtype is not None else ("bf16" if args.bf16 else "none")
    logger.info(f"Phase 2 TorchRL PPO starting on model_device={model_device} (amp_dtype={amp_dtype})")

    if args.synthetic:
        img_size, patch_size = 32, 8
        cache = make_synthetic_bdd_cache(num_images=384, img_size=img_size, seed=args.seed)
        batch_size = min(args.batch_size, 32)
        holdout_size = min(args.holdout_size, 64)
        mae, _ = load_vit_tiny_mae(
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
        mae, has_dec = load_vit_tiny_mae(checkpoint_path=args.checkpoint, img_size=args.img_size)
        if not has_dec:
            logger.warning("Checkpoint had no pretrained decoder; continual adaptation may be noisy.")

    scaling_mode: ScalingMode = args.scaling_mode
    env = ContinualMAEEnv(
        mae=mae,
        cache=cache,
        base_lr=args.base_lr,
        batch_size=batch_size,
        holdout_size=holdout_size,
        window_size=args.window_size,
        scaling_mode=scaling_mode,
        skip_threshold=args.skip_threshold,
        ridge_alpha=args.ridge_alpha,
        probe_reward_scale=args.probe_reward_scale,
        rankme_floor=args.rankme_floor,
        rankme_reward_scale=args.rankme_reward_scale,
        max_steps=args.max_steps,
        model_device=model_device,
        rl_device=rl_device,
        amp_dtype=amp_dtype,
        seed=args.seed,
    )

    actor, critic, advantage_module, loss_module, optimizer = build_asymmetric_ppo(
        obs_dim=env.obs_dim,
        critic_obs_dim=env.critic_obs_dim,
        hidden_dim=args.hidden_dim,
        gamma=args.gamma,
        gae_lambda=args.gae_lambda,
        clip_epsilon=args.clip_epsilon,
        entropy_coeff=args.entropy_coeff,
        lr=args.ppo_lr,
        device=rl_device,
    )

    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    history_path = args.output_dir / "phase2_history.json"
    history: dict[str, Any] = {
        "config": config,
        "baselines": {},
        "updates": [],
        "evals": [],
    }

    # 1. Establish matched baselines on the unseen eval suite before RL training.
    logger.info(f"Running matched baselines on eval_seeds={args.eval_seeds} x 3 regimes...")
    baselines = evaluate_baseline_suite(env, eval_seeds=args.eval_seeds)
    history["baselines"] = baselines
    for name, stats in baselines.items():
        logger.info(
            f"  baseline[{name:7s}] reward={stats['mean_reward']:+.3f} "
            f"norm_dL={stats['mean_norm_delta_loss']:+.3f} "
            f"acc={stats['mean_final_acc']:.3f} min_RM={stats['mean_min_rankme']:.1f}"
        )

    # 2. Initial (ep=0) eval of untrained actor.
    eval0 = evaluate_actor_suite(env, actor, eval_seeds=args.eval_seeds)
    eval0["episode"] = 0
    history["evals"].append(eval0)
    logger.info(
        f"  eval[ep=  0] reward={eval0['mean_reward']:+.3f} "
        f"norm_dL={eval0['mean_norm_delta_loss']:+.3f} "
        f"acc={eval0['mean_final_acc']:.3f} mean_w={eval0['mean_action']:.3f} "
        f"skip={eval0['mean_skip_fraction']:.2f}"
    )
    _save_history(history_path, history)

    best_eval_reward = eval0["mean_reward"]
    total_episodes = 0
    update_idx = 0
    t_start = time.perf_counter()

    while total_episodes < args.episodes:
        batch_rollouts: list[TensorDict] = []
        batch_summaries: list[EpisodeSummary] = []
        t_batch = time.perf_counter()

        for _i in range(args.episodes_per_update):
            if total_episodes >= args.episodes:
                break
            # Cycle regimes evenly across every PPO update batch so all 3 regimes stay balanced.
            regime = ALL_REGIMES[total_episodes % len(ALL_REGIMES)]
            ep_td, summary = collect_episode(env, actor, regime=regime, deterministic=False)
            batch_rollouts.append(ep_td)
            batch_summaries.append(summary)
            total_episodes += 1

        ppo_stats = ppo_update_batch(
            rollouts=batch_rollouts,
            advantage_module=advantage_module,
            loss_module=loss_module,
            optimizer=optimizer,
            ppo_epochs=args.ppo_epochs,
            minibatch_size=args.minibatch_size,
        )
        update_idx += 1
        batch_sec = time.perf_counter() - t_batch
        sec_per_ep = batch_sec / max(len(batch_summaries), 1)
        norm_deltas = [(s.init_probe_loss - s.final_probe_loss) / max(s.init_probe_loss, 1e-6) for s in batch_summaries]

        update_row = {
            "update": update_idx,
            "episode": total_episodes,
            "elapsed_sec": round(time.perf_counter() - t_start, 1),
            "sec_per_ep": round(sec_per_ep, 2),
            "mean_reward": float(np.mean([s.total_reward for s in batch_summaries])),
            "mean_norm_delta_loss": float(np.mean(norm_deltas)),
            "mean_final_acc": float(np.mean([s.final_probe_acc for s in batch_summaries])),
            "mean_min_rankme": float(np.mean([s.min_rankme for s in batch_summaries])),
            "mean_action": float(np.mean([s.mean_action for s in batch_summaries])),
            "mean_skip_fraction": float(np.mean([s.skip_fraction for s in batch_summaries])),
            **ppo_stats,
        }
        history["updates"].append(update_row)
        logger.info(
            f"[upd={update_idx:3d} ep={total_episodes:3d}/{args.episodes}] "
            f"R={update_row['mean_reward']:+.3f} norm_dL={update_row['mean_norm_delta_loss']:+.3f} "
            f"acc={update_row['mean_final_acc']:.3f} min_RM={update_row['mean_min_rankme']:.1f} "
            f"w={update_row['mean_action']:.3f} skip={update_row['mean_skip_fraction']:.2f} "
            f"kl={update_row['kl_approx']:.4f} ({sec_per_ep:.1f}s/ep)"
        )

        save_ppo_checkpoint(args.output_dir / "phase2_ppo_latest.pt", actor, critic, optimizer, total_episodes, config)

        if total_episodes % args.eval_every == 0 or total_episodes >= args.episodes:
            ev = evaluate_actor_suite(env, actor, eval_seeds=args.eval_seeds)
            ev["episode"] = total_episodes
            history["evals"].append(ev)
            logger.info(
                f"  >>> EVAL[ep={total_episodes:3d}] reward={ev['mean_reward']:+.3f} "
                f"(ones={baselines['ones']['mean_reward']:+.3f}, unif={baselines['uniform']['mean_reward']:+.3f}) "
                f"norm_dL={ev['mean_norm_delta_loss']:+.3f} acc={ev['mean_final_acc']:.3f} "
                f"min_RM={ev['mean_min_rankme']:.1f} mean_w={ev['mean_action']:.3f}"
            )
            if ev["mean_reward"] >= best_eval_reward:
                best_eval_reward = ev["mean_reward"]
                save_ppo_checkpoint(
                    args.output_dir / "phase2_ppo_best.pt", actor, critic, optimizer, total_episodes, config
                )

        _save_history(history_path, history)

    logger.info(f"Phase 2 PPO complete! Saved history to {history_path}")


if __name__ == "__main__":
    main()
