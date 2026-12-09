"""Evaluation run ids are refused before any request or hold is scoped by them."""

import pytest

from blueprint_pipeline.configured_scene_run_identity import evaluation_scope, scoped_identity


@pytest.mark.parametrize("run_id", ["", "../other", "x" * 193, 3])
def test_invalid_evaluation_run_id_is_refused(run_id):
    with pytest.raises(ValueError, match="configured_controls_evaluation_run_id_invalid"):
        evaluation_scope(run_id)
    with pytest.raises(ValueError, match="configured_controls_evaluation_run_id_invalid"):
        scoped_identity("source", run_id)


def test_valid_or_omitted_evaluation_run_id_is_accepted():
    assert evaluation_scope(None) == {}
    assert evaluation_scope("selected-run") == {"evaluation_run_id": "selected-run"}
    assert scoped_identity("source", None) == "source"
