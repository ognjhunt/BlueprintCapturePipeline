"""A scene intent stored before intake refused the configured-controls fields (owner, 2026-12-09).

Intake now refuses a request naming a team evaluation or a robot binding. Intents stored earlier stay on disk
and are re-read, so code that reads them is still tested with such a record: this stages one the way intake
did before the refusal.
"""
import pytest


def stage_stored_intent(**kwargs):
    from blueprint_pipeline import task_evaluation_scene_intake as intake
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(intake, "CONFIGURED_CONTROLS_FIELDS", (), raising=False)
        return intake.stage_scene_intent(**kwargs)
