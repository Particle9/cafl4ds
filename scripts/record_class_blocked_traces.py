"""Record per-step continual-adaptation trajectories on class-blocked BDD100k val streams."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tensordict import TensorDict
from tensordict.nn import InteractionType, set_interaction_type
from torchrl.modules import ProbabilisticActor

from cafl4ds.rl.cache import load_bdd_cache
from cafl4ds.rl.checkpoint import load_vit_tiny_mae
from cafl4ds.rl.env import ContinualMAEEnv
from cafl4ds.rl.sac import build_asymmetric_sac
from cafl4ds.rl.streams import StreamRegime

ARTIFACTS = Path("docs/experiments/phase7/artifacts")
OUT_JSON = ARTIFACTS / "P7.2.1" / "class_blocked_val_traces.json"


def _load_sac_actor(ckpt_path: Path, min_alpha: float) -> ProbabilisticActor:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    bundle = build_asymmetric_sac(obs_dim=48, critic_obs_dim=51, device="cpu", min_alpha=min_alpha)
    bundle.actor.load_state_dict(ckpt["actor_state_dict"])
    bundle.actor.eval()
    return bundle.actor


def _record_episode(
    env: ContinualMAEEnv,
    regime: StreamRegime,
    seed: int,
    policy_name: str,
    const_w: float | None = None,
    actor: ProbabilisticActor | None = None,
) -> dict[str, Any]:
    """Run one seeded episode and capture full per-step loss, accuracy, RankMe, reward, and action."""
    t0 = time.perf_counter()
    env.configure_next_episode(regime=regime, seed=seed, torch_seed=seed, holdout_size=512)
    td = env.reset()
    assert env._split is not None  # noqa: S101, SLF001
    assert env._init_metrics is not None  # noqa: S101, SLF001

    init_loss = float(env._init_metrics.probe_loss)  # noqa: SLF001
    init_acc = float(env._init_metrics.probe_acc)  # noqa: SLF001
    init_rm = float(env._init_metrics.rankme)  # noqa: SLF001

    # Extract per-batch block label for domain-boundary shading.
    attr_arr = env.cache.weather if regime == "weather_blocked" else env.cache.timeofday
    names_map = env.cache.weather_names if regime == "weather_blocked" else env.cache.timeofday_names
    train_idx = env._split.train_indices  # noqa: SLF001
    bs = env.mae_batch_size
    n_batches = len(train_idx) // bs
    batch_blocks: list[str] = []
    for b in range(n_batches):
        b_idx = train_idx[b * bs : (b + 1) * bs]
        vals, counts = np.unique(attr_arr[b_idx].numpy(), return_counts=True)
        dom_cls = int(vals[int(np.argmax(counts))])
        batch_blocks.append(str(names_map[dom_cls]))

    steps_t = [0]
    probe_loss = [init_loss]
    probe_loss_ratio = [1.0]
    probe_acc = [init_acc]
    rankme = [init_rm]
    cum_reward = [0.0]
    actions: list[float] = []
    step_rewards: list[float] = []

    step_i = 0
    total_r = 0.0
    while True:
        if actor is not None:
            with torch.no_grad(), set_interaction_type(InteractionType.DETERMINISTIC):
                act_td = actor(TensorDict({"observation": td["observation"]}, batch_size=torch.Size([])))
            w_val = float(act_td["action"].item())
        else:
            assert const_w is not None  # noqa: S101
            w_val = float(const_w)

        td["action"] = torch.tensor([w_val], dtype=torch.float32)
        out = env.step(td)
        nxt = out["next"]
        r_t = float(nxt["reward"].item())
        total_r += r_t
        step_i += 1

        # Read exact holdout metrics stored on env._prev_metrics after _step()
        assert env._prev_metrics is not None  # noqa: S101, SLF001
        hm = env._prev_metrics  # noqa: SLF001
        steps_t.append(step_i)
        probe_loss.append(float(hm.probe_loss))
        probe_loss_ratio.append(float(hm.probe_loss / max(init_loss, 1e-8)))
        probe_acc.append(float(hm.probe_acc))
        rankme.append(float(hm.rankme))
        cum_reward.append(float(total_r))
        actions.append(w_val)
        step_rewards.append(r_t)

        if bool(nxt["done"].item()):
            break
        td = nxt

    dt = time.perf_counter() - t0
    print(
        f"  [{regime:18s} | {policy_name:10s}] steps={step_i} R={total_r:+.3f} "
        f"finL/L0={probe_loss_ratio[-1]:.3f} finRM={rankme[-1]:.1f} mean_w={np.mean(actions):.3f} ({dt:.1f}s)",
        flush=True,
    )
    return {
        "policy": policy_name,
        "regime": regime,
        "seed": seed,
        "target_name": env._split.target_name,  # noqa: SLF001
        "batch_blocks": batch_blocks[:step_i],
        "steps": steps_t,
        "probe_loss": probe_loss,
        "probe_loss_ratio": probe_loss_ratio,
        "probe_acc": probe_acc,
        "rankme": rankme,
        "cum_reward": cum_reward,
        "actions": actions,
        "step_rewards": step_rewards,
        "total_reward": float(total_r),
        "mean_action": float(np.mean(actions)),
    }


def main() -> None:
    """Record step-level class-blocked trajectories on untouched BDD100k val cache."""
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    cache = load_bdd_cache("outputs/bdd100k_224_val_cache")
    mae, _ = load_vit_tiny_mae("outputs/mae_tiny_400e.pth.tar", img_size=224)
    env = ContinualMAEEnv(
        mae=mae,
        cache=cache,
        base_lr=5e-3,
        batch_size=256,
        holdout_size=512,
        window_size=8,
        scaling_mode="update_scale",
        skip_threshold=0.01,
        ridge_alpha=1.0,
        probe_reward_scale=10.0,
        rankme_floor=11.0,
        rankme_reward_scale=2.0,
        model_device="cpu",
        rl_device="cpu",
        seed=0,
    )

    actor_720 = _load_sac_actor(ARTIFACTS / "P7.2.0_sac_best.pt", min_alpha=0.05)
    actor_721 = _load_sac_actor(ARTIFACTS / "P7.2.1_sac_best.pt", min_alpha=0.003)

    policies: list[tuple[str, float | None, ProbabilisticActor | None]] = [
        ("w=0.1", 0.1, None),
        ("w=0.4", 0.4, None),
        ("w=1.0", 1.0, None),
        ("P7.2.0 SAC", None, actor_720),
        ("P7.2.1 SAC", None, actor_721),
    ]

    regimes: tuple[StreamRegime, ...] = ("weather_blocked", "timeofday_blocked")
    out: dict[str, dict[str, Any]] = {}
    for reg in regimes:
        out[reg] = {}
        for pname, cw, act in policies:
            out[reg][pname] = _record_episode(env, reg, seed=9001, policy_name=pname, const_w=cw, actor=act)
            OUT_JSON.write_text(json.dumps(out, indent=2), encoding="utf-8")

    print(f"Saved class-blocked step traces to {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
