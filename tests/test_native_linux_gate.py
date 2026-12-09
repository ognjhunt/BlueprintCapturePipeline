"""The CI gate that decides when the native Linux job must run."""
# Covers (for impacted-test selection):
#   .github/workflows/ci.yml
import json
from pathlib import Path

import pytest


@pytest.mark.parametrize(('changed', 'selected', 'expected'), [
    (['tests/test_legacy_owner_linux.py'], [], True),
    ([], ['tests/test_legacy_owner_linux.py::test_actual_legacy_owner_door_privilege_and_revocation'], True),
    (['tests/test_storage_gc_unit_linux.py'], [], True),
    ([], ['tests/test_storage_gc_unit_linux.py::test_shipped_storage_gc_unit_starts_confined_and_runs_a_real_tick'], True),
    (['tests/test_native_linux_gate.py'], [], False),
    ([], [], False),
])
def test_native_linux_gate_requires_its_acceptance_test(tmp_path, monkeypatch, changed, selected, expected):
    workflow = (Path(__file__).parents[1] / '.github/workflows/ci.yml').read_text()
    start = workflow.index('      - name: Require native Linux proof when its acceptance test is selected')
    section = workflow[start:workflow.index('      - name: Require real scene startup proof', start)]
    script = section.split("python3 - <<'PYTHON'\n", 1)[1].rsplit('          PYTHON', 1)[0]
    script = '\n'.join(line[10:] if line.startswith('          ') else line for line in script.splitlines())
    plan, output = tmp_path / 'plan.json', tmp_path / 'output.txt'
    plan.write_text(json.dumps({'changed_files': changed, 'selected_tests': selected}))
    monkeypatch.setenv('IMPACT_PLAN', str(plan))
    monkeypatch.setenv('GITHUB_OUTPUT', str(output))
    exec(compile(script, 'retained_native_gate_workflow', 'exec'), {})
    assert output.read_text() == 'required=' + str(expected).lower() + '\n'


def _junit(tmp_path, cases):
    path = tmp_path / 'native-junit.xml'
    path.write_text('<testsuites><testsuite>' + ''.join(
        '<testcase name="%s">%s</testcase>' % (name, '<skipped/>' if skipped else '') for name, skipped in cases)
        + '</testsuite></testsuites>')
    return path


@pytest.mark.parametrize(('cases', 'accepted'), [
    ([('legacy', False), ('storage_gc', False)], True),
    ([('legacy', False)], False),
    ([('legacy', False), ('storage_gc', True)], False),
])
def test_native_job_refuses_a_missing_or_skipped_case(tmp_path, cases, accepted):
    import subprocess
    import sys
    workflow = (Path(__file__).parents[1] / '.github/workflows/ci.yml').read_text()
    start = workflow.index('      - name: Prove actual root and ordinary-UID lifecycle')
    section = workflow[start:workflow.index('      - name: Retain native execution evidence', start)]
    script = section.split("<<'PYTHON'\n", 1)[1].rsplit('          PYTHON', 1)[0]
    script = '\n'.join(line[10:] if line.startswith('          ') else line for line in script.splitlines())
    done = subprocess.run([sys.executable, '-c', script, str(_junit(tmp_path, cases))], capture_output=True, text=True)
    assert (done.returncode == 0) is accepted, done.stderr
