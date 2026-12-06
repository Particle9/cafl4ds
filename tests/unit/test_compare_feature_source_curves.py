"""Check saved held-out source comparisons, exact pairing and model-free cache reuse."""

import ast
import json
from pathlib import Path

import nbformat
import pandas as pd
import pytest
from PIL import Image

from scripts import compare_feature_source_curves as curves

ROOT = Path(__file__).resolve().parents[2]


def save_run(folder: Path, source: str, steps: list[int] | None = None) -> Path:
    """Use known two-seed trajectories so the plotted means and discarded observations are testable."""
    folder.mkdir(parents=True)
    protocol = {"batch_size": 8, "epochs": 1, "total_updates": 4}
    if source == "student":
        protocol["routing_feature_source"] = "current_student_shared_trunk"
    else:
        protocol["clustering_settings"] = {"dino": {"model": "dinov2_vits14"}}
    (folder / "protocol.json").write_text(json.dumps({"protocol": protocol}), encoding="utf-8")
    rows = []
    for seed, increment in [(13, 0), (42, 0.1)]:
        for step in steps or [0, 2, 4]:
            for regime in ["all", "daytime", "night"]:
                rows.append(
                    {
                        "arm": "gmm_dynamic",
                        "seed": seed,
                        "regime": regime,
                        "global_step": step,
                        "linear_accuracy": 0.2 + step / 20 + increment + (0.05 if source == "student" else 0),
                        "knn_accuracy": 0.2 + step / 20,
                        "masked_rgb_mse": 0.4 - step / 20,
                        "rankme": 10 + step,
                    }
                )
    pd.DataFrame(rows).to_csv(folder / "external_metrics_by_step.csv", index=False)
    return folder


def test_exact_pairing_does_not_invent_teacher_checkpoints(tmp_path: Path) -> None:
    """Drop unmatched times, check hand-computed paired means and render real figures."""
    student = save_run(tmp_path / "student", "student", [0, 1, 2, 4])
    teacher = save_run(tmp_path / "teacher", "teacher")
    result = curves.compare_saved_feature_curves(student, teacher, tmp_path / "plots", regimes=("all", "night"))
    assert result["paired"] and not result["models_loaded"] and not result["training_rerun"]
    measured = pd.read_csv(result["observations"])
    assert set(measured.global_step) == {0, 2, 4}
    means = measured.groupby(["feature_source", "global_step"]).linear_accuracy.mean()
    assert means.loc[("student", 4)] == pytest.approx(0.5)
    assert means.loc[("teacher", 4)] == pytest.approx(0.45)
    assert any("unpaired observations omitted" in note for note in result["notes"])
    assert len(result["figures"]) == 2
    for path in result["figures"]:
        with Image.open(path) as figure:
            assert figure.width >= 1200 and figure.height >= 800


def test_cached_curves_do_not_read_measurements_again(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A repeated visualization should reuse exported images without reading measurement CSVs again."""
    student = save_run(tmp_path / "student", "student")
    teacher = save_run(tmp_path / "teacher", "teacher")
    first = curves.compare_saved_feature_curves(student, teacher, tmp_path / "plots", regimes=("all",))

    def unexpected_read(*_args, **_kwargs) -> None:
        pytest.fail("A valid plot cache should not reread measurements")

    monkeypatch.setattr(curves.pd, "read_csv", unexpected_read)
    second = curves.compare_saved_feature_curves(student, teacher, tmp_path / "plots", regimes=("all",))
    assert second["cache_reused"] and second["figures"] == first["figures"]


def test_missing_student_is_an_explicit_incomplete_reference(tmp_path: Path) -> None:
    """Missing student measurements must never be replaced with a baseline or an inferred curve."""
    teacher = save_run(tmp_path / "teacher", "teacher")
    result = curves.compare_saved_feature_curves(None, teacher, tmp_path / "plots", regimes=("all",))
    assert not result["paired"]
    assert set(pd.read_csv(result["observations"]).feature_source) == {"teacher"}
    assert any("no saved measurements" in note for note in result["notes"])


def test_discovery_keeps_feature_sources_separate_and_supports_partial_runs(tmp_path: Path) -> None:
    """Source-aware discovery keeps partially evaluated runs usable without mixing teacher and student runs."""
    old = save_run(tmp_path / "20260101", "teacher")
    current = save_run(tmp_path / "20260102", "student", [0, 2])
    assert curves.find_feature_run(tmp_path, "teacher") == old.resolve()
    assert curves.find_feature_run(tmp_path, "student") == current.resolve()
    assert curves.find_feature_run(tmp_path, "student", "dense") is None


def test_changed_protocol_is_disclosed_and_empty_pairing_is_rejected(tmp_path: Path) -> None:
    """Different training settings are disclosed and wholly disjoint checkpoint times are not interpolated."""
    student = save_run(tmp_path / "student", "student", [1])
    teacher = save_run(tmp_path / "teacher", "teacher")
    with pytest.raises(ValueError, match="no common"):
        curves.compare_saved_feature_curves(student, teacher, tmp_path / "plots")
    payload = json.loads((teacher / "protocol.json").read_text())
    payload["protocol"]["batch_size"] = 16
    (teacher / "protocol.json").write_text(json.dumps(payload))
    assert "batch_size" in curves._protocol_notes(student, teacher)[0]


@pytest.mark.parametrize("suffix", ["", "_video", "_window"])
def test_comparison_cell_runs_alone_and_checkpoint_switch_is_defined(
    suffix: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A fresh kernel can display saved curves independently of the checkpoint-saving switch."""
    path = ROOT / f"notebooks/moe_online_expert_creation_vit_b{suffix}_student_features_comparison.ipynb"
    notebook = nbformat.read(path, as_version=4)
    nbformat.validate(notebook)
    cells = {cell.id: cell.source for cell in notebook.cells}
    settings = ast.parse(cells["distance-settings"])
    switch = next(
        node
        for node in settings.body
        if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "enable_checkpointing" for target in node.targets)
    )
    assert ast.literal_eval(switch.value) is True
    assert "if not enable_checkpointing:" in cells["illum-training"]
    called = []
    monkeypatch.setattr(curves, "find_feature_run", lambda *_args: None)

    def fake_compare(*_args, **_kwargs) -> dict:
        called.append(True)
        return {
            "runs": {"student": None, "teacher": None},
            "notes": [],
            "figures": [],
            "output_dir": "unused",
            "cache_reused": True,
        }

    monkeypatch.setattr(curves, "compare_saved_feature_curves", fake_compare)
    exec(compile(cells["feature-source-held-out-curves"], str(path), "exec"), {})  # noqa: S102
    assert called == [True]
