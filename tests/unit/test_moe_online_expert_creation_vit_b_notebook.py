"""Check pretrained sharing, input normalization and reporting without downloading weights or data."""

import ast
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import torch

from cafl4ds.models.vit import MoEMlp, TinyViTEncoder
from cafl4ds.models.vit_mae_pretrained import MAEPretrainedViTEncoder
from cafl4ds.ssl.factory import build_mae
from scripts.report_expert_creation import initialization_audit

NOTEBOOK = Path(__file__).resolve().parents[2] / "notebooks/moe_online_expert_creation_vit_b_comparison.ipynb"


@pytest.fixture
def pretrained_namespace(tmp_path: Path) -> dict[str, Any]:
    """Execute the notebook's actual constructors against a small checkpoint in the official key format."""
    namespace: dict[str, Any] = {
        "torch": torch,
        "Path": Path,
        "Any": Any,
        "hashlib": hashlib,
        "MoEMlp": MoEMlp,
        "MAEPretrainedViTEncoder": MAEPretrainedViTEncoder,
        "build_mae": build_mae,
        "repo_root": tmp_path,
    }
    constants = {
        "img_size",
        "patch_size",
        "embed_dim",
        "depth",
        "num_heads",
        "mlp_ratio",
        "moe_blocks",
        "student_architecture",
        "mae_imagenet_norm",
        "mask_ratio",
        "balance_weight",
        "router_noise_std",
        "expert_perturbation",
    }
    definitions = {
        "resolve_mae_checkpoint",
        "mae_file_sha256",
        "MAEPretrainedMoEViTEncoder",
        "initialize_at_count",
        "make_online_baseline_specs",
    }
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        nodes = []
        for node in ast.parse("".join(cell["source"])).body:
            if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in definitions:
                nodes.append(node)
            elif isinstance(node, ast.Assign):
                names = {
                    child.id for target in node.targets for child in ast.walk(target) if isinstance(child, ast.Name)
                }
                if names and names <= constants:
                    nodes.append(node)
        module = ast.Module(
            body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), *nodes],
            type_ignores=[],
        )
        exec(compile(ast.fix_missing_locations(module), str(NOTEBOOK), "exec"), namespace)  # noqa: S102
    assert tuple(namespace[name] for name in ("img_size", "patch_size", "embed_dim", "depth", "num_heads")) == (
        224,
        16,
        768,
        12,
        12,
    )
    assert namespace["moe_blocks"] == (10, 11) and namespace["mlp_ratio"] == 4.0
    namespace.update(
        img_size=32,
        patch_size=8,
        embed_dim=24,
        depth=2,
        num_heads=3,
        moe_blocks=(1,),
        num_experts=2,
        top_k=2,
        expert_perturbation=0.0,
        download_mae_weights=False,
    )
    torch.manual_seed(987)
    encoder = TinyViTEncoder(
        img_size=32,
        patch_size=8,
        embed_dim=24,
        depth=2,
        num_heads=3,
        mlp_ratio=4.0,
    )
    checkpoint = tmp_path / "mae_pretrain_vit_base.pth"
    torch.save(
        {
            "model": {
                key.replace("patch_embed.", "patch_embed.proj."): value for key, value in encoder.state_dict().items()
            }
        },
        checkpoint,
    )
    namespace.update(
        mae_checkpoint_path=checkpoint,
        mae_checkpoint_sha256=namespace["mae_file_sha256"](checkpoint),
        checkpoint_encoder=encoder,
    )
    return namespace


def test_pretrained_dense_and_moe_share_weights_normalization_and_decoder(pretrained_namespace: dict[str, Any]) -> None:
    """Every inherited token path must normalize once and reconstruct the original unnormalized RGB target."""
    ns = pretrained_namespace
    models = ns["initialize_at_count"](13)
    dense, moe = models["dense"], models["moe"]
    for name, value in ns["checkpoint_encoder"].state_dict().items():
        torch.testing.assert_close(dense.encoder.state_dict()[name], value, rtol=0, atol=0)
    for name, value in dense.decoder.state_dict().items():
        torch.testing.assert_close(moe.decoder.state_dict()[name], value, rtol=0, atol=0)
    images = torch.rand(2, 3, 32, 32)
    normalized = (images - dense.encoder._mean) / dense.encoder._std
    expected = ns["checkpoint_encoder"]._embed_patches(normalized)
    torch.testing.assert_close(dense.encoder._embed_patches(images), expected)
    torch.testing.assert_close(moe.encoder._embed_patches(images), expected)
    torch.testing.assert_close(dense.encode(images), moe.encode(images))
    priorities = torch.rand(2, 16)
    d = dense.encoder.forward_with_aux(images, mask_ratio=0.75, mask_noise=priorities)
    m = moe.encoder.forward_with_aux(images, mask_ratio=0.75, mask_noise=priorities)
    torch.testing.assert_close(d.tokens, m.tokens)
    torch.testing.assert_close(dense._reconstruction_target(images), moe._reconstruction_target(images))
    assert not torch.allclose(dense._reconstruction_target(images), dense._reconstruction_target(normalized))
    prediction = moe.decoder(m.tokens, m.ids_restore)
    error = (prediction - moe._reconstruction_target(images)).square().mean(-1)
    loss = (error * m.mask).sum() / m.mask.sum() + ns["balance_weight"] * m.aux_loss
    loss.backward()
    assert torch.isfinite(loss)
    mlp = moe.encoder.blocks[1].mlp
    assert mlp.router.weight.grad is not None and torch.isfinite(mlp.router.weight.grad).all()
    assert all(expert.fc1.weight.grad is not None for expert in mlp.experts)
    assert moe.encoder.routing(images)[1].shape == (2, 17, 2)


def test_pretrained_perturbations_and_checkpoint_replay(pretrained_namespace: dict[str, Any], tmp_path: Path) -> None:
    """Perturb only expert fc2 weights; preserve their mean and restore normalized inference exactly."""
    ns = pretrained_namespace
    ns.update(num_experts=4, top_k=4, expert_perturbation=0.02)
    models = ns["initialize_at_count"](42)
    base = models["dense"].encoder.blocks[1].mlp
    experts = models["moe"].encoder.blocks[1].mlp.experts
    torch.testing.assert_close(torch.stack([expert.fc2.weight for expert in experts]).mean(0), base.fc2.weight)
    assert not torch.equal(experts[0].fc2.weight, experts[1].fc2.weight)
    for expert in experts:
        torch.testing.assert_close(expert.fc1.weight, base.fc1.weight, rtol=0, atol=0)
    saved = tmp_path / "student.pt"
    torch.save(models["moe"].state_dict(), saved)
    restored = ns["initialize_at_count"](101)["moe"]
    restored.load_state_dict(torch.load(saved, weights_only=True), strict=True)
    images = torch.rand(1, 3, 32, 32)
    torch.testing.assert_close(models["moe"].encode(images), restored.encode(images), rtol=0, atol=0)
    torch.testing.assert_close(models["moe"].encoder.routing(images)[1], restored.encoder.routing(images)[1])
    state = torch.load(ns["mae_checkpoint_path"], weights_only=True)
    del state["model"]["cls_token"]
    torch.save(state, ns["mae_checkpoint_path"])
    with pytest.raises(ValueError, match="load mismatch"):
        ns["initialize_at_count"](13)


def test_checkpoint_resolution_and_download(
    pretrained_namespace: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Use explicit paths strictly and cache an automatic download without leaving a partial file."""
    ns = pretrained_namespace
    resolve = ns["resolve_mae_checkpoint"]
    assert resolve(ns["mae_checkpoint_path"]) == ns["mae_checkpoint_path"].resolve()
    with pytest.raises(FileNotFoundError, match="MAE checkpoint not found"):
        resolve("missing.pth")
    monkeypatch.setattr(torch.hub, "get_dir", lambda: str(ns["repo_root"] / "torch-cache"))
    with pytest.raises(FileNotFoundError, match="enable download_mae_weights"):
        resolve(None)
    calls = []

    def download(url: str, filename: str, **_kwargs: object) -> None:
        calls.append(url)
        Path(filename).write_bytes(ns["mae_checkpoint_path"].read_bytes())

    monkeypatch.setattr(torch.hub, "download_url_to_file", download)
    ns["download_mae_weights"] = True
    cached = resolve(None)
    assert cached.name == "mae_pretrain_vit_base.pth" and cached.is_file()
    assert ns["mae_file_sha256"](cached) == ns["mae_checkpoint_sha256"]
    assert resolve(None) == cached and len(calls) == 1
    assert not cached.with_suffix(".partial.pth").exists()


def test_report_requires_pretrained_baselines_to_match_treatment(pretrained_namespace: dict[str, Any]) -> None:
    """Accept shared pretraining, while excluding missing/mismatched origins and future-data initializations."""
    ns = pretrained_namespace
    baselines = ns["make_online_baseline_specs"](4, 12)
    treatment = {
        "name": "gmm_dynamic",
        "mode": "adaptive",
        "initialization_scope": "observed_initial_prefix",
        "student_initialization": "mae_pretrained",
        "student_weights_sha256": ns["mae_checkpoint_sha256"],
        "uses_future_data": False,
    }
    audit = initialization_audit(pd.DataFrame([treatment, *baselines])).set_index("name")
    assert audit.loc[["dense", "self_fixed_small", "self_fixed_budget"], "baseline_eligible"].all()
    for changed in [
        {"student_weights_sha256": "0" * 64},
        {"student_weights_sha256": "unrecorded"},
        {"uses_future_data": True},
        {"student_initialization": "random"},
        {"initialization_scope": "random_no_clusters"},
    ]:
        audit = initialization_audit(pd.DataFrame([treatment, {**baselines[0], **changed}]))
        assert not audit.set_index("name").loc["self_fixed_small", "baseline_eligible"]
