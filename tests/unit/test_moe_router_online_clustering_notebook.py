"""Check ordered domain shifts, online clustering updates and checkpoint replay against independent references."""

import ast
import copy
import hashlib
import json
import ssl
import urllib.error
from itertools import groupby
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
import pytest
import torch
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import MiniBatchKMeans

from . import test_moe_router_dino_notebook as base_tests

NOTEBOOK = Path(__file__).resolve().parents[2] / "notebooks/moe_router_online_clustering_comparison.ipynb"
METHODS = [
    "frozen_gmm",
    "gmm_fixed",
    "gmm_dynamic",
    "minibatch_kmeans",
    "ema_kmeans",
    "spherical_kmeans",
    "dpmeans",
    "periodic_offline_gmm",
]


def test_notebook_code_and_output_location() -> None:
    """Validate notebook code without requiring the user's executed cells to be reset."""
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if cell["cell_type"] == "code":
            ast.parse("".join(cell["source"]))
    sources = "\n".join("".join(cell["source"]) for cell in notebook["cells"])
    assert "outputs/moe-router-online-clustering" in sources


@pytest.fixture
def online_notebook(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Reuse the definition-only loader against the new standalone notebook without loading a teacher."""
    monkeypatch.setattr(base_tests, "NOTEBOOK", NOTEBOOK)
    definition_loader = base_tests.dino_notebook.__wrapped__  # type: ignore[attr-defined]  # Pytest exposes this at runtime.
    ns: dict[str, Any] = definition_loader()
    ns.update(
        groupby=groupby,
        linear_sum_assignment=linear_sum_assignment,
        novelty_quantile=0.95,
        offline_phase_sample_limit=32,
        dpmeans_settings={"birth_distance_squared": 0.8, "min_novel_patches": 1, "min_novel_fraction": 0.01},
        cluster_seed=13,
    )
    return ns


def method_model(ns: dict[str, Any], algorithm: str) -> torch.nn.Module:
    """Use the same actual MoE and prototype initialization across algorithms."""
    model, shared = base_tests.adaptive_model_and_state(ns)
    ns["adaptive_settings"].update(initial_experts=2, min_experts=2, max_experts=3)
    shared["projection"] = {"mean": [0.0] * 384, "components": np.eye(16, 384).tolist()}
    rng = np.random.default_rng(4)
    warm = rng.normal(size=(4, 8, 27))
    state = ns["initialize_method_state"](shared, algorithm, warm)
    model.online_spec = {
        "name": algorithm,
        "kind": "moe",
        "mode": "adaptive",
        "distance": "dino_adaptive",
        "algorithm": algorithm,
        "num_experts": 2,
        "guidance_weight": 0.01,
    }
    model.adaptive_state = state
    model.augment = torch.nn.Identity()
    return model


def test_capacity_baselines_add_missing_counts_and_preserve_checkpoint_specs(online_notebook: dict[str, Any]) -> None:
    """Legacy labels/specs must survive; coincident capacities must not create duplicate models."""
    legacy = [
        {"name": "dense", "kind": "dense", "mode": "dense", "num_experts": 0, "guidance_weight": 0.0},
        {"name": "self_k4", "label": "Self-routing (median K=4)", "mode": "self", "num_experts": 4},
        {"name": "self_k10", "label": "Self-routing (max K=10)", "mode": "self", "num_experts": 10},
    ]
    original = copy.deepcopy(legacy)
    capacity = pd.DataFrame({"arm": ["gmm_dynamic"] * 4, "active_experts": [2, 2, 2, 10]})
    specs, roles = online_notebook["capacity_baseline_specs"](capacity, legacy)
    assert legacy == original
    assert specs[:3] == original
    assert [spec["name"] for spec in specs] == ["dense", "self_k4", "self_k10", "self_k2"]
    assert specs[-1]["mode"] == "self" and specs[-1]["guidance_weight"] == 0
    assert roles.num_experts.tolist() == [2, 4, 10]
    constant = pd.DataFrame({"arm": ["gmm_fixed"] * 2, "active_experts": [4, 4]})
    collapsed, roles = online_notebook["capacity_baseline_specs"](constant, legacy[:1])
    assert [spec["name"] for spec in collapsed] == ["dense", "self_k4"]
    assert roles.arm.tolist() == ["self_k4"] * 3


def test_regime_major_stream_and_first_exposure_flags(online_notebook: dict[str, Any]) -> None:
    """Scene order never interleaves regimes, and a repeated epoch does not claim unseen situations."""
    ns = online_notebook
    rows = [
        {"regime": regime, "scene": scene, "clip_id": str(i), "path": str(i)}
        for i, (regime, scene) in enumerate(
            [
                ("night", "highway"),
                ("daytime", "city street"),
                ("dawn/dusk", "city street"),
                ("daytime", "highway"),
                ("night", "city street"),
                ("daytime", "highway"),
            ]
        )
    ]
    ordered, batches, phases = ns["build_situation_stream"](
        rows,
        ["daytime", "dawn/dusk", "night"],
        ["highway", "city street"],
        2,
    )
    assert [row["regime"] for row in ordered] == ["daytime"] * 3 + ["dawn/dusk"] + ["night"] * 2
    assert [row["scene"] for row in ordered[:3]] == ["highway", "highway", "city street"]
    assert sorted(i for batch in batches for i in batch) == list(range(len(rows)))
    assert all(len({(ordered[i]["regime"], ordered[i]["scene"]) for i in batch}) == 1 for batch in batches)
    ns.update(stream_phases=phases, steps_per_epoch=len(batches))
    first = ns["situation_context"](0)
    assert first["new_regime_at_entry"] and first["new_location_at_entry"] and first["first_exposure_now"]
    next_scene = ns["situation_context"](1)
    assert not next_scene["new_regime_at_entry"] and next_scene["new_location_at_entry"]
    assert not next_scene["calibration_seen"]
    repeated = ns["situation_context"](len(batches))
    assert not repeated["new_regime_at_entry"] and not repeated["new_combination_at_entry"]
    assert not repeated["first_exposure_now"]


def test_unlabeled_bdd_regimes_are_audited_without_changing_known_order(online_notebook: dict[str, Any]) -> None:
    """Real BDD missing-label values do not crash the Day/Dusk/Night stream or get relabeled."""
    ns = online_notebook
    regimes = ["daytime", "dawn/dusk", "night"]
    labels = ["night", "undefined", "daytime", "unknown", "dawn/dusk", None, ""]
    rows = [
        {"regime": regime, "scene": "highway", "clip_id": str(i), "path": str(i)} for i, regime in enumerate(labels)
    ]
    rows.append({"scene": "highway", "clip_id": "missing", "path": "missing"})
    originals = copy.deepcopy(rows)
    kept, excluded = ns["partition_stream_regimes"](rows, regimes)
    assert [r["regime"] for r in kept] == ["night", "daytime", "dawn/dusk"]
    assert [r.get("regime") for r in excluded] == ["undefined", "unknown", None, "", None]
    ordered, batches, phases = ns["build_situation_stream"](rows, regimes, ["highway"], 2)
    assert [r["regime"] for r in ordered] == regimes
    assert [p["regime"] for p in phases] == regimes
    assert sum(map(len, batches)) == 3
    assert rows == originals


def test_unexpected_regime_still_fails_and_empty_known_stream_is_clear(online_notebook: dict[str, Any]) -> None:
    """Ignore only known unlabeled markers; configuration errors and empty eligible data remain visible."""
    ns = online_notebook
    with pytest.raises(ValueError, match="daytiem"):
        ns["build_situation_stream"](
            [{"regime": "daytiem", "scene": "highway", "clip_id": "x", "path": "x"}],
            ["daytime", "dawn/dusk", "night"],
            ["highway"],
            2,
        )
    with pytest.raises(ValueError, match="stream is empty"):
        ns["build_situation_stream"](
            [{"regime": "undefined", "scene": "highway", "clip_id": "x", "path": "x"}],
            ["daytime", "dawn/dusk", "night"],
            ["highway"],
            2,
        )


def test_stream_cell_saves_exclusion_audit_and_is_repeatable(
    online_notebook: dict[str, Any],
    tmp_path: Path,
) -> None:
    """Execute the actual failed cell twice; unknown rows stay out of training and remain in the audit."""
    ns = online_notebook
    rows = [
        {"regime": label, "scene": "highway", "clip_id": str(i), "path": str(i)}
        for i, label in enumerate(["night", "undefined", "daytime", "unknown", "dawn/dusk"])
    ]
    ns.update(
        records={"train": rows},
        frames={"train": pd.DataFrame(rows)},
        run_dir=tmp_path,
        batch_size=2,
        epochs=1,
        max_steps_per_epoch=None,
        stream_regime_order=["daytime", "dawn/dusk", "night"],
        stream_scene_order=["highway"],
        protocol={"data_ids": {}},
        show=lambda _value: None,
    )
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cell = next(c for c in notebook["cells"] if c["id"] == "situation-stream")
    code = compile("from __future__ import annotations\n" + "".join(cell["source"]), str(NOTEBOOK), "exec")
    for _ in range(2):
        exec(code, ns)  # noqa: S102 - exercise actual notebook setup without dataset/model loading.
        assert [row["regime"] for row in ns["records"]["train"]] == ["daytime", "dawn/dusk", "night"]
        assert ns["total_updates"] == 3
        assert ns["protocol"]["stream"]["excluded_unlabeled_regimes"] == {"undefined": 1, "unknown": 1}
        audit = pd.read_csv(tmp_path / "excluded_unlabeled_training_regimes.csv")
        assert audit["clip_id"].astype(str).tolist() == ["1", "3"]


def test_verified_dino_download_checks_hash_and_reuses_cache(
    online_notebook: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """The checkpoint must pass its pinned hash, and a verified local cache avoids another download."""
    payload = b"verified DINO checkpoint test"
    expected = hashlib.sha256(payload).hexdigest()
    calls: list[tuple[str, str, bool]] = []

    def download(url: str, destination: str, hash_prefix: str, progress: bool) -> None:
        calls.append((url, hash_prefix, progress))
        Path(destination).write_bytes(payload)

    monkeypatch.setattr(torch.hub, "download_url_to_file", download)
    target = tmp_path / "weights.bin"
    url = "https://huggingface.co/test/weights.bin"
    assert online_notebook["verified_weight_file"](url, expected, target) == target
    assert online_notebook["verified_weight_file"](url, expected, target) == target
    assert calls == [(url, expected, True)]
    target.write_bytes(b"corrupt")
    with pytest.raises(ValueError, match="checksum mismatch"):
        online_notebook["verified_weight_file"](url, expected, target)
    assert len(calls) == 1


def test_expired_dino_certificate_is_not_bypassed(
    online_notebook: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """An invalid certificate retains its underlying exception and gives a local-checkpoint recovery path."""

    def download(*_args: object, **_kwargs: object) -> None:
        raise urllib.error.URLError(ssl.SSLCertVerificationError("certificate has expired"))

    monkeypatch.setattr(torch.hub, "download_url_to_file", download)
    target = tmp_path / "weights.bin"
    with pytest.raises(RuntimeError, match="dino_weights_path") as error:
        online_notebook["verified_weight_file"]("https://example.com/weights", "0" * 64, target)
    assert isinstance(error.value.__cause__, urllib.error.URLError)
    assert not target.exists()


def test_meta_dino_tensor_translation_preserves_qkv_order(online_notebook: dict[str, Any]) -> None:
    """Check the independently constructed Meta naming schema, concatenation order and rejection of extra tensors."""
    weights = {
        key: torch.ones(2)
        for key in [
            "embeddings.cls_token",
            "embeddings.mask_token",
            "embeddings.position_embeddings",
            "embeddings.patch_embeddings.projection.weight",
            "embeddings.patch_embeddings.projection.bias",
            "layernorm.weight",
            "layernorm.bias",
        ]
    }
    for block in range(12):
        prefix = f"encoder.layer.{block}."
        for layer in ["norm1", "norm2", "mlp.fc1", "mlp.fc2", "attention.output.dense"]:
            for suffix in ["weight", "bias"]:
                weights[prefix + f"{layer}.{suffix}"] = torch.ones(2)
        for scale in [1, 2]:
            weights[prefix + f"layer_scale{scale}.lambda1"] = torch.ones(2)
        for i, part in enumerate(["query", "key", "value"], 1):
            for suffix in ["weight", "bias"]:
                weights[prefix + f"attention.attention.{part}.{suffix}"] = torch.full((2,), float(i))
    converted = online_notebook["meta_to_torchhub_dino"](weights)
    assert len(converted) == 175
    assert converted["cls_token"] is weights["embeddings.cls_token"]
    for block in range(12):
        torch.testing.assert_close(
            converted[f"blocks.{block}.attn.qkv.weight"], torch.tensor([1.0, 1.0, 2.0, 2.0, 3.0, 3.0])
        )
    with pytest.raises(ValueError, match="Unexpected tensors"):
        online_notebook["meta_to_torchhub_dino"]({**weights, "unexpected": torch.ones(1)})


@pytest.mark.parametrize("local_override", [True, False])
def test_dino_loader_uses_verified_weights_without_publicfiles_request(
    online_notebook: dict[str, Any],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    local_override: bool,
) -> None:
    """Both an explicit local file and the default verified checkpoint load with Torch Hub downloads disabled."""
    ns = online_notebook
    path = tmp_path / "weights.pt"
    teacher = torch.nn.Linear(2, 2)
    torch.save(teacher.state_dict(), path)
    sources: list[tuple[str, str, dict[str, object]]] = []

    def hub_load(repo_or_dir: str, name: str, **kwargs: object) -> torch.nn.Module:
        sources.append((repo_or_dir, name, kwargs))
        assert kwargs["pretrained"] is False
        return torch.nn.Linear(2, 2)

    def checkpoint() -> Path:
        assert not local_override
        return path

    monkeypatch.setattr(torch.hub, "load", hub_load)
    ns.update(
        dino_weights_path=str(path) if local_override else None,
        dino_local_repo=None,
        device=torch.device("cpu"),
        meta_dino_checkpoint=checkpoint,
    )
    loaded, fingerprint = ns["load_dino_teacher"]()
    assert not loaded.training and all(not p.requires_grad for p in loaded.parameters())
    assert len(fingerprint) == 64 and len(sources) == 1
    for key, value in teacher.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[key], value)


def test_minibatch_running_mean_matches_sklearn_partial_fit(online_notebook: dict[str, Any]) -> None:
    """With prototype pseudo-counts and reassignment disabled, updates match sklearn mini-batch k-means."""
    ns = online_notebook
    model = method_model(ns, "minibatch_kmeans")
    optimizer = torch.optim.AdamW(model.parameters())
    initial = np.asarray(model.adaptive_state["recipe"]["centers"])
    reference = MiniBatchKMeans(n_clusters=2, init=initial, n_init=1, reassignment_ratio=0, random_state=13)
    reference.partial_fit(initial)
    rng = np.random.default_rng(5)
    for step in range(1, 4):
        raw = rng.normal(size=(2, 8, 27)) + step * 0.1
        values = ns["scaled_features"](raw, model.adaptive_state["recipe"]).reshape(-1, 16)
        reference.partial_fit(values)
        ns["update_online_method"](model, optimizer, torch.tensor(raw), step, torch.tensor([0.5, 0.5]))
        np.testing.assert_allclose(model.adaptive_state["recipe"]["centers"], reference.cluster_centers_, atol=1e-10)


@pytest.mark.parametrize("algorithm", ["ema_kmeans", "spherical_kmeans"])
def test_ema_updates_and_soft_targets(online_notebook: dict[str, Any], algorithm: str) -> None:
    """Verify target probabilities from an independent distance/softmax reference and bounded centroid updates."""
    ns = online_notebook
    model = method_model(ns, algorithm)
    optimizer = torch.optim.AdamW(model.parameters())
    raw = torch.randn(3, 8, 27, dtype=torch.float64)
    recipe = model.adaptive_state["recipe"]
    before = np.asarray(recipe["centers"]).copy()
    values = ns["scaled_features"](raw.numpy(), recipe).reshape(-1, 16)
    centers = np.asarray(recipe["centers"])
    if algorithm == "spherical_kmeans":
        values /= np.linalg.norm(values, axis=-1, keepdims=True)
        centers = centers / np.linalg.norm(centers, axis=-1, keepdims=True)
        distance = np.maximum(1 - values @ centers.T, 0)
    else:
        distance = np.square(values[:, None] - centers).sum(-1)
    logits = -distance / (2 * recipe["target_scale"])
    expected = np.exp(logits - logits.max(-1, keepdims=True))
    expected /= expected.sum(-1, keepdims=True)
    actual = ns["centroid_targets"](recipe, raw).numpy().reshape(-1, 2)
    np.testing.assert_allclose(actual, expected, atol=1e-10)
    ns["update_online_method"](model, optimizer, raw, 1, torch.tensor([0.5, 0.5]))
    after = np.asarray(model.adaptive_state["recipe"]["centers"])
    assert np.linalg.norm(after - before) > 0
    if algorithm == "spherical_kmeans":
        np.testing.assert_allclose(np.linalg.norm(after, axis=-1), 1.0, atol=1e-10)


def test_bounded_dpmeans_birth_and_prune(online_notebook: dict[str, Any]) -> None:
    """Sustained novelty adds a real expert, low usage removes one, and bounds prevent further changes."""
    ns = online_notebook
    model = method_model(ns, "dpmeans")
    model.adaptive_state["settings"].update(structure_start=1, structure_interval=1, cooldown_steps=1, patience=1)
    ns["dpmeans_settings"].update(birth_distance_squared=0.0)
    optimizer = torch.optim.AdamW(model.parameters())
    raw = torch.ones(2, 8, 27) * 4
    stats, event = ns["update_online_method"](model, optimizer, raw, 1, torch.tensor([0.5, 0.5]))
    assert event["action"] == "birth" and stats["active_experts"] == 3
    assert len(model.encoder.blocks[0].mlp.experts) == 3
    _, event = ns["update_online_method"](model, optimizer, raw, 2, torch.ones(3) / 3)
    assert event is None
    model.adaptive_state["settings"].update(prune_mass=1.0)
    stats, event = ns["update_online_method"](model, optimizer, raw, 3, torch.ones(3) / 3)
    assert event["action"] == "prune" and stats["active_experts"] == 2
    assert len(model.encoder.blocks[0].mlp.experts) == 2


def test_phase_end_offline_gmm_waits_and_restores_reservoir(
    online_notebook: dict[str, Any],
    tmp_path: Path,
) -> None:
    """No within-phase refit occurs; checkpointed reservoir contents reproduce the same aligned boundary refit."""
    ns = online_notebook
    model = method_model(ns, "periodic_offline_gmm")
    optimizer = torch.optim.AdamW(model.parameters())
    ns["situation_context"] = lambda update: {"last_batch_of_phase": update == 1}
    ns["cluster_n_init"] = 1
    raw = torch.randn(2, 8, 27)
    initial = copy.deepcopy(model.adaptive_state["recipe"])
    _, event = ns["update_online_method"](model, optimizer, raw, 1, torch.ones(2) / 2)
    assert event is None and model.adaptive_state["recipe"] == initial
    checkpoint = tmp_path / "reservoir.pt"
    torch.save(model.adaptive_state, checkpoint)
    saved = torch.load(checkpoint, weights_only=True)
    assert len(saved["phase_reservoir"]) == 16
    stats, event = ns["update_online_method"](model, optimizer, raw + 0.2, 2, torch.ones(2) / 2)
    assert event["action"] == "offline_refit" and event["fit_patches"] == 32
    assert stats["anchor_drift"] > 0
    expected = copy.deepcopy(model.adaptive_state["recipe"])
    resumed = method_model(ns, "periodic_offline_gmm")
    resumed.adaptive_state = saved
    ns["update_online_method"](resumed, torch.optim.AdamW(resumed.parameters()), raw + 0.2, 2, torch.ones(2) / 2)
    assert resumed.adaptive_state["recipe"] == expected
    assert "phase_reservoir" not in resumed.adaptive_state


@pytest.mark.parametrize("algorithm", METHODS)
def test_actual_training_loop_with_phase_shifts_and_resume(
    online_notebook: dict[str, Any],
    tmp_path: Path,
    algorithm: str,
) -> None:
    """Run real student gradients with a mock frozen teacher, phase-end evaluation and exact midstream replay."""
    ns = online_notebook
    model = method_model(ns, algorithm)
    teacher = base_tests.RecordingTeacher().eval().requires_grad_(False)
    original_forward = teacher.forward_features
    teacher.forward_features = lambda images: {key: value * 0.01 for key, value in original_forward(images).items()}
    images = [torch.rand(2, 3, 16, 16) for _ in range(3)]
    evaluations = []
    ns.update(
        dino_teacher=teacher,
        dino_projection=model.adaptive_state["projection"],
        run_dir=tmp_path,
        device=torch.device("cpu"),
        protocol_hash="ordered-test",
        learning_rate=1e-3,
        weight_decay=1e-4,
        epochs=1,
        steps_per_epoch=3,
        total_updates=3,
        gradient_clip=1.0,
        gradient_every_steps=100,
        training_log_every_steps=1,
        checkpoint_every_steps=1,
        evaluate_every_steps=100,
        balance_weight=0.01,
        analysis_block=1,
        records={"train": []},
        perf_counter=perf_counter,
        write_status=lambda **_kwargs: None,
        loader=lambda *_args: [(image, None, None) for image in images],
        evaluate_checkpoint=lambda _model, _spec, _seed, step: evaluations.append(step),
        stream_phases=[
            {
                "phase_id": i,
                "regime": regime,
                "location": "highway",
                "phase_key": f"{regime} | highway",
                "start_batch": i,
                "end_batch": i + 1,
            }
            for i, regime in enumerate(["daytime", "dawn/dusk", "night"])
        ],
    )
    intermediate: list[bytes] = []
    original_replace = ns["atomic_replace"]

    def record_checkpoint(source: Path, target: Path) -> None:
        original_replace(source, target)
        if target.name == "checkpoint_last.pt" and not intermediate:
            intermediate.append(target.read_bytes())

    ns["atomic_replace"] = record_checkpoint
    spec = model.online_spec
    finished = ns["train_model"](model, spec, 13)
    expected = copy.deepcopy(finished.state_dict())
    folder = tmp_path / "seed_13" / algorithm
    diagnostic = pd.read_csv(folder / "stream_diagnostics.csv")
    assert diagnostic["regime"].tolist() == ["daytime", "dawn/dusk", "night"]
    assert diagnostic["new_regime_at_entry"].all()
    assert diagnostic["new_location_at_entry"].tolist() == [True, False, False]
    assert evaluations == [1, 2, 3]
    (folder / "checkpoint_last.pt").write_bytes(intermediate[0])
    resumed = method_model(ns, algorithm)
    actual = ns["train_model"](resumed, spec, 13)
    for key, value in expected.items():
        torch.testing.assert_close(actual.state_dict()[key], value, rtol=0, atol=0)
    assert pd.read_csv(folder / "stream_diagnostics.csv")["global_step"].tolist() == [1, 2, 3]
