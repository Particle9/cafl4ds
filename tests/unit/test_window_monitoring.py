"""Verify regular and window-based monitoring triggers in both ViT-B window notebooks."""

import ast
import json
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(params=["", "_student_features"], ids=["teacher", "student"])
def monitoring(request: pytest.FixtureRequest) -> dict[str, Any]:
    """Load only the actual settings validator and monitoring function, without dataset or model execution."""
    path = ROOT / f"notebooks/moe_online_expert_creation_vit_b_window{request.param}_comparison.ipynb"
    notebook = json.loads(path.read_text(encoding="utf-8"))
    ns: dict[str, Any] = {"total_updates": 12}
    names = {"validate_window_interval", "window_monitoring_due"}
    for cell in notebook["cells"]:
        if cell["cell_type"] != "code":
            continue
        for node in ast.parse("".join(cell["source"])).body:
            if isinstance(node, ast.FunctionDef) and node.name in names:
                exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), ns)  # noqa: S102
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name) and target.id in {
                        "evaluate_every_windows",
                        "checkpoint_every_windows",
                    }:
                        ns[target.id] = ast.literal_eval(node.value)
    return ns


@pytest.mark.parametrize(
    "interval,expected",
    [
        (1, [2, 4, 5, 6, 8, 10, 12]),
        (2, [4, 5, 8, 10, 12]),
        (5, [5, 8, 10, 12]),
        (None, [5, 8, 10, 12]),
    ],
)
def test_regular_steps_phase_ends_and_window_cadence(
    monitoring: dict[str, Any], interval: int | None, expected: list[int]
) -> None:
    """Coincident triggers run once; phase and final points survive disabling extra window work."""
    due = []
    for step in range(1, 13):
        context = {
            "last_batch_of_phase": step == 8,
            "last_batch_of_window": step % 2 == 0,
            "window_id": (step - 1) // 2,
        }
        if monitoring["window_monitoring_due"](step, context, 5, interval):
            due.append(step)
    assert due == expected


def test_window_counts_continue_across_phase_boundaries(monitoring: dict[str, Any]) -> None:
    """A phase boundary must not postpone the regular fifth-window trigger."""
    context = {"last_batch_of_phase": False, "last_batch_of_window": True, "window_id": 4}
    assert monitoring["window_monitoring_due"](10, context, 100, 5)
    assert not monitoring["window_monitoring_due"](10, context, 100, None)
    assert monitoring["evaluate_every_windows"] == monitoring["checkpoint_every_windows"] == 5


@pytest.mark.parametrize("value", [0, -1, True, False, 2.5, "5"])
def test_invalid_window_intervals_are_rejected(monitoring: dict[str, Any], value: object) -> None:
    """Reject settings that would cause accidental modulo errors or ambiguous monitoring intervals."""
    with pytest.raises(ValueError, match="positive integer or None"):
        monitoring["validate_window_interval"](value, "evaluate_every_windows")


@pytest.mark.parametrize("value", [None, 1, 5])
def test_valid_window_intervals(monitoring: dict[str, Any], value: int | None) -> None:
    """Both legacy every-window operation and step-only operation are supported explicitly."""
    monitoring["validate_window_interval"](value, "checkpoint_every_windows")
