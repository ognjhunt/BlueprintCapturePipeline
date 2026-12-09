"""Site preparation owns scene construction; a robot team owns later evaluation."""
import pytest

from blueprint_pipeline import task_evaluation_scene_intake as intake
from blueprint_pipeline.task_evaluation_scene_policy_capability import policy_capability_blockers
from tests.test_task_evaluation_scene_intake import request
from tests.test_task_evaluation_controls_autoprovision import setup
from blueprint_pipeline.task_evaluation_scene_scope_restriction import preparation_only


def preparation_request():
    value = request()
    value['execution'].update(purpose='scene_preparation', policy_candidates=[])
    return value


def test_scene_preparation_needs_no_robot_or_policy():
    value = preparation_request()
    assert intake.validate_request(value, now=100) == value
    assert policy_capability_blockers(value) == []


@pytest.mark.parametrize('change', ['policies', 'robot', 'unknown_purpose'])
def test_scene_preparation_cannot_sneak_in_robot_evaluation(change):
    value = preparation_request()
    if change == 'policies':
        value['execution']['policy_candidates'] = request()['execution']['policy_candidates']
    elif change == 'robot':
        value['task']['robot_binding_id'] = 'franka-droid'
    else:
        value['execution']['purpose'] = 'anything'
    with pytest.raises(intake.SceneIntakeError):
        intake.validate_request(value, now=100)


def test_evaluation_still_requires_its_explicit_candidates():
    value = request()
    value['execution']['policy_candidates'] = []
    with pytest.raises(intake.SceneIntakeError, match='two_policies_required'):
        intake.validate_request(value, now=100)
    assert policy_capability_blockers(value)


def test_preparation_is_scene_preparation_only_without_a_robot(tmp_path):
    kwargs = setup(tmp_path, robot_binding_id=None, purpose='scene_preparation')
    directory = kwargs['link_path'].parent
    intent = intake._read(directory / 'intent.json', 'intent_digest')
    assert 'robot_binding_id' not in intent['request']['task']
    assert preparation_only(directory=directory, intent=intent)
    assert not preparation_only(directory=directory, intent={**intent, 'request': {
        **intent['request'], 'execution': {**intent['request']['execution'], 'purpose': 'evaluation'}}})
    assert not list((directory / 'attempts').glob('*.json'))
