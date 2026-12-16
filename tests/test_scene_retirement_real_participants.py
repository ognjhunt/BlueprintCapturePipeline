# Covers (for impacted-test selection):
#   src/blueprint_pipeline/task_evaluation_scene_retirement_access.py
#   src/blueprint_pipeline/artifixer_completed_training_reuse.py
#   src/blueprint_pipeline/task_evaluation_scene_configuration_submission_publication.py
"""Real existing reader/publisher lifetime, development-only local fixtures."""
import json
import os

import pytest


class StopFixture(RuntimeError):
    pass


def access_fixture(tmp_path, monkeypatch):
    from blueprint_pipeline import task_evaluation_scene_retirement_access as access
    from blueprint_pipeline.decision_evidence_contracts import canonical_digest
    coordinator = tmp_path / 'coordination'
    coordinator.mkdir(mode=0o755)
    generations = tmp_path / 'generations'
    generations.mkdir(mode=0o700)
    container = tmp_path / 'payloads'
    container.mkdir()
    member = container / 'scene'
    member.mkdir()
    value = {
        'schema_version': 'scene_retirement_policy.v1', 'enabled': True,
        'policy_id': 'test-policy', 'roots': [{'root': str(member), 'storage_class': 'evidence',
                                               'device': member.stat().st_dev}],
        'coordinator_path': str(coordinator), 'generation_store': str(generations),
        'journal_store': str(tmp_path / 'journals'), 'consumer_cohort': [],
        'principals': [], 'private_archive_allowed_classes': [], 'limits': {},
    }
    value['policy_digest'] = canonical_digest(value, digest_field='policy_digest')
    policy = tmp_path / 'policy.json'
    policy.write_text(json.dumps(value))
    policy.chmod(0o644)
    monkeypatch.setenv('BLUEPRINT_SCENE_RETIREMENT_POLICY_FILE', str(policy))
    # Authority is a current-user hermetic fixture, never a production override.
    monkeypatch.setattr(access, '_INSTALLED_POLICY', policy, raising=False)
    monkeypatch.setattr(access, '_POLICY_UID', os.getuid())
    monkeypatch.setattr(access, '_SERVICE_IDENTITY', (os.getuid(),os.getgid()))
    return access, value, member


def run_paused(operation, entered, finish, errors):
    try:
        operation()
    except StopFixture:
        pass
    except BaseException as exc:
        errors.append(exc)
    finally:
        finish.set()








def test_fifo_record_is_refused_before_open(tmp_path, monkeypatch):
    from blueprint_pipeline import task_evaluation_scene_retirement_access as access
    fifo = tmp_path / 'fifo'
    os.mkfifo(fifo)
    original = os.open
    attempted = []
    def guarded(name, *args, **kwargs):
        if str(name) == 'fifo':
            attempted.append(name)
            raise StopFixture('FIFO open must never be attempted')
        return original(name, *args, **kwargs)
    monkeypatch.setattr(os, 'open', guarded)
    with pytest.raises(access.SceneRetirementAccessError):
        access._read(fifo)
    assert attempted == []


def test_foreign_first_successful_fd_is_never_closed(tmp_path, monkeypatch):
    from blueprint_pipeline import task_evaluation_scene_retirement_access as access
    target = tmp_path / 'foreign'
    target.write_bytes(b'not-the-coordinator')
    foreign = os.open(target, os.O_RDONLY)
    original = os.open
    def reused(name, *args, **kwargs):
        return foreign if str(name) == '/' else original(name, *args, **kwargs)
    monkeypatch.setattr(os, 'open', reused)
    try:
        with pytest.raises(access.SceneRetirementAccessError):
            with access._opened('/', directory=True):
                pytest.fail('foreign initial descriptor adopted')
        assert os.fstat(foreign).st_ino == target.stat().st_ino
    finally:
        os.close(foreign)




def test_reused_retained_parent_is_refused_before_child_lookup(tmp_path, monkeypatch):
    from blueprint_pipeline import task_evaluation_scene_retirement_access as access
    foreign_tree = tmp_path / 'foreign'
    foreign_tree.mkdir()
    (foreign_tree / 'private').mkdir()
    foreign = os.open(foreign_tree, os.O_RDONLY | os.O_DIRECTORY)
    original = access._open_owned
    reused = []
    def switched(name, *args, **kwargs):
        fd, info = original(name, *args, **kwargs)
        if name == '/':
            os.close(fd)
            os.dup2(foreign, fd)
            reused.append(fd)
        return fd, info
    monkeypatch.setattr(access, '_open_owned', switched)
    lookups = []
    original_stat = os.stat
    def named(name, *args, **kwargs):
        if str(name) == 'private':
            lookups.append(name)
        return original_stat(name, *args, **kwargs)
    monkeypatch.setattr(os, 'stat', named)
    try:
        with pytest.raises(access.SceneRetirementAccessError):
            with access._opened('/private', directory=True):
                pytest.fail('foreign parent traversal adopted')
        assert lookups == []
        assert os.fstat(reused[0]).st_ino == foreign_tree.stat().st_ino
    finally:
        for fd in reused:
            os.close(fd)
        os.close(foreign)


def test_known_close_failure_refuses_and_still_cleans_other_tokens(tmp_path, monkeypatch):
    from blueprint_pipeline import task_evaluation_scene_retirement_access as access
    original = os.close
    failed, closed = [], []
    def fault(fd):
        if not failed:
            failed.append(fd)
            raise OSError('injected owned close fault')
        closed.append(fd)
        return original(fd)
    monkeypatch.setattr(os, 'close', fault)
    try:
        with pytest.raises(access.SceneRetirementAccessError, match='scene_retirement_descriptor_cleanup_failed'):
            with access._opened(tmp_path.resolve(), directory=True):
                pass
        assert failed and closed
    finally:
        for fd in failed:
            original(fd)









def authenticated_birth_refs(tmp_path, monkeypatch):
    from tests.test_task_evaluation_scene_intake import stage, attempt
    from blueprint_pipeline.task_evaluation_public_scene_attempt_factory import record
    root = tmp_path / 'intents'
    intent = stage(root)
    attempt(root, intent)
    monkeypatch.setenv('BLUEPRINT_TASK_EVALUATION_SCENE_INTAKE_ROOT', str(root))
    monkeypatch.setenv('BLUEPRINT_TASK_EVALUATION_SCENE_INTAKE_CLIENT_IDS', 'webapp')
    return (intent['intent_id'], record(root / intent['intent_id'] / 'intent.json'),
            record(root / intent['intent_id'] / 'attempts' / 'a1.json'))










