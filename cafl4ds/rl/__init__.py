"""RL-controlled continual adaptation for ViT-Tiny MAE on streaming BDD100k."""

from cafl4ds.rl.cache import BDDAttributeCache, build_bdd_cache, load_bdd_cache, make_synthetic_bdd_cache
from cafl4ds.rl.checkpoint import load_vit_tiny_mae, warmup_mae_decoder
from cafl4ds.rl.online_stats import OnlineZScoreTracker
from cafl4ds.rl.probes import HoldoutMetrics, evaluate_holdout, ridge_probe_loss
from cafl4ds.rl.step import ScalingMode, apply_scaled_step, grad_l2_norm
from cafl4ds.rl.streams import EpisodeSplit, StreamRegime, sample_episode_split

__all__ = [
    "BDDAttributeCache",
    "EpisodeSplit",
    "HoldoutMetrics",
    "OnlineZScoreTracker",
    "ScalingMode",
    "StreamRegime",
    "apply_scaled_step",
    "build_bdd_cache",
    "evaluate_holdout",
    "grad_l2_norm",
    "load_bdd_cache",
    "load_vit_tiny_mae",
    "make_synthetic_bdd_cache",
    "ridge_probe_loss",
    "sample_episode_split",
    "warmup_mae_decoder",
]
