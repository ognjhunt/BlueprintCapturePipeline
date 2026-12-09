"""The installed storage-GC sandbox stays narrow: strict system, no new privileges, its own report directory."""
# Covers (for impacted-test selection):
#   deploy/systemd/blueprint-control-plane-storage-gc.service
from pathlib import Path

UNIT = Path(__file__).resolve().parents[1] / 'deploy/systemd/blueprint-control-plane-storage-gc.service'


def _writable(text):
    return {part for line in text.splitlines() if line.startswith('ReadWritePaths=')
            for part in line.split('=', 1)[1].split()}


def test_gc_sandbox_keeps_its_hardening_and_report_directory():
    text = UNIT.read_text()
    assert 'ProtectSystem=strict\n' in text
    assert 'NoNewPrivileges=true\n' in text
    assert 'ReadOnlyPaths=/etc/blueprint/provider-secrets\n' in text
    assert 'ReadWritePaths=/var/lib/blueprint\n' not in text
    assert 'ReadWritePaths=/mnt/blueprint-work\n' not in text
    assert 'ReadWritePaths=/var/lib/blueprint-operator-door\n' not in text
    assert '/var/lib/blueprint/pipeline-control-plane/storage-gc' in _writable(text)


def test_gc_sandbox_no_longer_writes_experiment_lanes_or_door_experiment_records():
    writable = _writable(UNIT.read_text())
    for path in ('/mnt/blueprint-work/lanes/g1', '/var/lib/blueprint/task-evaluation-inputs/lanes/g1',
                 '/mnt/blueprint-work/lanes/diagnostics', '/var/lib/blueprint/task-evaluation-inputs/lanes/diagnostics',
                 '/var/lib/blueprint-operator-door/requests/experiment-records',
                 '/var/lib/blueprint-operator-door/experiment-authority'):
        assert path not in writable and '-' + path not in writable
