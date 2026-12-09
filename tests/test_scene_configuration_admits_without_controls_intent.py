"""A scene configuration is admitted with no configured-controls intent.

Configured-controls intents are no longer bound or staged (retired with control
search, owner 2026-12-09): the scene-configuration lane has no intent step and
the profile step names none. The lane's conditional-step mechanism stays, and
its validator still refuses a genuinely incomplete context.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def _load_script(name: str) -> Any:
    """Import a repository script by path, the way its lane consumers do."""

    path = REPOSITORY_ROOT / "scripts" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def lane_module() -> Any:
    return _load_script("prepare_paid_lane_launch")


def _scene_configuration_step(lane_module: Any, step_id: str) -> Any:
    for step in lane_module.LANES["task_evaluation_scene_configuration"]:
        if step.step_id == step_id:
            return step
    raise AssertionError(f"scene configuration lane has no {step_id} step")


def _conditional_step(lane_module: Any) -> Any:
    """A step that runs only when its context input is supplied."""

    return lane_module.LaneStep(
        step_id="optional_input",
        argv=("{python}", "-m", "fixture", "--input", "{optional_input_source}"),
        produces="{set_root}/optional_input.json",
        requires_context=("optional_input_source",),
    )


def test_scene_configuration_lane_has_no_controls_intent_step(lane_module: Any) -> None:
    """Configured-controls intents are no longer staged (owner, 2026-12-09)."""

    steps = lane_module.LANES["task_evaluation_scene_configuration"]

    assert "configured_controls_autostart_intent" not in [step.step_id for step in steps]
    assert all(step.requires_context == () for step in steps)


def test_step_is_skipped_when_its_context_input_is_absent(
    lane_module: Any,
) -> None:
    """An empty conditional context removes the step from the lane run."""

    step = _conditional_step(lane_module)

    assert lane_module.step_is_active(step, {}) is False
    assert lane_module.step_is_active(step, {"optional_input_source": ""}) is False
    assert (
        lane_module.step_is_active(step, {"optional_input_source": "/fixture/i.json"})
        is True
    )


def test_unconditional_steps_stay_unconditional(lane_module: Any) -> None:
    """Only steps that declare a requirement may ever be skipped."""

    step = _scene_configuration_step(lane_module, "live_profile")

    assert step.requires_context == ()
    assert lane_module.step_is_active(step, {}) is True


def test_profile_step_passes_no_controls_intent(
    lane_module: Any,
) -> None:
    """The profile step names no configured-controls intent, and empty optional values add no argv."""

    step = _scene_configuration_step(lane_module, "live_profile")

    assert "--configured-controls-autostart-intent" not in step.argv
    assert not [flag for flag, _key in step.repeated_argv if "autostart" in flag]
    assert lane_module._repeated_values("") == ()
    assert lane_module._repeated_values(None) == ()
    assert lane_module._repeated_values("/etc/blueprint/i.json") == (
        "/etc/blueprint/i.json",
    )


def test_validator_accepts_a_context_without_a_continuation(
    lane_module: Any,
) -> None:
    """A skipped step's placeholders are not reported as a missing context.

    The validator, the plan, and the executor must agree about which steps are
    part of this run; if only the validator disagreed, a configuration that
    runs fine would be refused before its first command.
    """

    context = {
        name: "x"
        for step in lane_module.LANES["task_evaluation_scene_configuration"]
        for name in lane_module.step_placeholders(step)
    }
    for name, _key in (
        pair
        for step in lane_module.LANES["task_evaluation_scene_configuration"]
        for pair in step.exports
    ):
        context.pop(name, None)
    context["configured_controls_autostart_intent_source"] = ""

    lane_module.validate_lane_context(
        "task_evaluation_scene_configuration", context
    )


def test_validator_still_refuses_a_genuinely_incomplete_context(
    lane_module: Any,
) -> None:
    """Skipping conditional steps must not soften the completeness check."""

    with pytest.raises(lane_module.PaidLaneLaunchPreparationError) as excinfo:
        lane_module.validate_lane_context(
            "task_evaluation_scene_configuration",
            {"configured_controls_autostart_intent_source": ""},
        )

    assert "paid_lane_context_incomplete" in str(excinfo.value)
