# Covers (for impacted-test selection):
#   deploy/systemd/blueprint-control-plane-storage-gc.service
#   src/blueprint_pipeline/control_plane_storage_gc.py
"""The shipped storage-GC unit, started by real systemd on a disposable Linux host.

Only its paths and ExecStart are substituted. Inside the unit a probe proves the
capability mask and NoNewPrivs, that writes outside ReadWritePaths are refused,
and that a real GC tick runs to its end and publishes its report. CI requires
this exact selector to pass; a skip is not acceptance.
"""

import errno
import json
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
UNIT = REPO / "deploy/systemd/blueprint-control-plane-storage-gc.service"
# CAP_CHOWN | CAP_DAC_OVERRIDE | CAP_SYS_PTRACE: the unit's CapabilityBoundingSet.
EXPECTED_CAPS = 1 | 2 | (1 << 19)

CLASSIFIER_SOURCE = r'''
def mapping_classifier(reverse):
    """The GC's classifier, asked about the real root a sandbox stand-in path replaces."""
    from blueprint_pipeline.control_plane_storage_roots import require_storage_class

    def classify(path, *, expected, code):
        text = str(path)
        for stand_in in sorted(reverse, key=len, reverse=True):
            if text == stand_in or text.startswith(stand_in + "/"):
                text = reverse[stand_in] + text[len(stand_in):]
                break
        return require_storage_class(text, expected=expected, code=code)
    return classify
'''

PROBE = r'''
import errno, json, os, sys, time
from pathlib import Path
installed, pins, report_root, refused = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), json.loads(sys.argv[4])
sys.path.insert(0, installed)
status = dict(line.split(':', 1) for line in Path('/proc/self/status').read_text().splitlines() if ':' in line)
effective = int(status['CapEff'].strip(), 16)
outside = {}
for directory in refused:
    try:
        fd = os.open(Path(directory, 'gc-unit-write-probe'), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    except OSError as error:
        outside[directory] = errno.errorcode.get(error.errno, str(error.errno))
    else:
        os.close(fd)
        outside[directory] = 'written'
from blueprint_pipeline.control_plane_storage_gc import (
    CONTENT_STORE_ROOTS_ENV, DEFAULT_SCRATCH_MINIMUM_AGE_SECONDS, RUN_ACK, SCRATCH_MINIMUM_AGE_ENV,
    SCRATCH_ROOTS_ENV, _env_int, _split_env, _write_report, run_storage_gc)
''' + CLASSIFIER_SOURCE + '''
# What ``_run_main`` does for ``run --apply --ack ... --report-out latest.json``, with the unit's environment roots.
# Only the classifier differs: it asks the real ``require_storage_class`` about the root the sandbox path stands for.
report = run_storage_gc(
    content_store_roots=_split_env(CONTENT_STORE_ROOTS_ENV), scratch_roots=_split_env(SCRATCH_ROOTS_ENV),
    apply=True, ack=RUN_ACK,
    scratch_minimum_age_seconds=_env_int(SCRATCH_MINIMUM_AGE_ENV, DEFAULT_SCRATCH_MINIMUM_AGE_SECONDS),
    classifier=mapping_classifier(json.loads(sys.argv[5])))
_write_report(report_root / 'latest.json', report)
exit_code = 1 if report.get('phase_errors') else 0
report = json.loads((report_root / 'latest.json').read_text())
result = dict(effective_caps=effective, no_new_privileges=status['NoNewPrivs'].strip(), outside=outside,
              phase_errors=report.get('phase_errors') or [], phases=sorted(report), exit_code=exit_code)
fd = os.open(report_root / 'native-result.json', os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
with os.fdopen(fd, 'w') as stream:
    json.dump(result, stream)
'''


def _substitute_gc_paths(line, replacements):
    expression = "|".join(re.escape(path) for path in sorted(replacements, key=len, reverse=True))
    return re.sub(expression, lambda match: replacements[match.group(0)], line)


def _root_fixture() -> dict:
    assert sys.platform == "linux" and os.geteuid() == 0
    assert Path("/proc/1/exe").resolve() == Path("/usr/lib/systemd/systemd")
    # ProtectHome=true hides the checkout, so the unit imports an exact copy under /var/lib.
    root = Path(tempfile.mkdtemp(prefix="blueprint-gc-unit-", dir="/var/lib"))
    root.chmod(0o755)
    unit = "blueprint-gc-unit-probe-" + secrets.token_hex(8) + ".service"
    unit_path = Path("/etc/systemd/system") / unit
    assert not unit_path.exists() and not unit_path.is_symlink()
    real_etc_probe = Path("/etc")
    try:
        shutil.copytree(REPO / "src/blueprint_pipeline", root / "installed/blueprint_pipeline",
                        ignore=shutil.ignore_patterns("__pycache__"))
        replacements = {
            "/var/lib/blueprint/pipeline-control-plane/storage-pins": str(root / "sandbox-control-plane/storage-pins"),
            "/var/lib/blueprint/pipeline-control-plane": str(root / "sandbox-control-plane"),
            "/var/lib/blueprint/task-evaluation-inputs": str(root / "sandbox-inputs"),
            "/var/lib/blueprint/pubsub-handoffs": str(root / "sandbox-pubsub"),
            "/var/lib/blueprint": str(root / "sandbox-blueprint"),
            "/etc/blueprint": str(root / "sandbox-etc"),
        }
        pins = root / "sandbox-control-plane/storage-pins"
        report_root = root / "sandbox-control-plane/storage-gc"
        work_lanes, inputs_lanes = root / "sandbox-work/lanes", root / "sandbox-inputs/lanes"
        # Lanes folders first (they are also the GC's report-only lane roots), then /etc/blueprint's stand-in,
        # the real /etc, and an unlisted folder beside the allowed ones.
        refused = [str(work_lanes), str(inputs_lanes), str(root / "sandbox-etc"), str(real_etc_probe),
                   str(root / "sandbox-control-plane"), str(root)]
        for directory in (work_lanes, inputs_lanes):
            directory.mkdir(parents=True)
        probe = root / "probe.py"
        probe.write_text(PROBE)
        probe.chmod(0o644)
        lines = []
        for line in UNIT.read_text().splitlines():
            line = _substitute_gc_paths(line, replacements)
            if line.startswith("ExecStart="):
                line = "ExecStart=" + " ".join([sys.executable, "-B", str(probe), str(root / "installed"),
                                                str(pins), str(report_root), "'" + json.dumps(refused) + "'",
                                                "'" + json.dumps({stand_in: real for real, stand_in in replacements.items()}) + "'"])
            if line.startswith(("ReadWritePaths=", "ReadOnlyPaths=")):
                for path in line.split("=", 1)[1].split():
                    Path(path.removeprefix("-")).mkdir(parents=True, exist_ok=True)
            lines.append(line)
        # Every shipped restriction is kept; the disposable run also gets no network.
        lines.extend(["Environment=PYTHONDONTWRITEBYTECODE=1", "PrivateNetwork=yes"])
        unit_path.write_text("\n".join(lines) + "\n")
        unit_path.chmod(0o644)
        subprocess.run(["/usr/bin/systemctl", "daemon-reload"], check=True)
        started = subprocess.run(["/usr/bin/systemctl", "start", unit], capture_output=True, text=True, timeout=120)
        if started.returncode:
            log = subprocess.run(["/usr/bin/journalctl", "--unit=" + unit, "--no-pager", "--lines=60",
                                  "--output=cat", "--quiet"], capture_output=True, text=True)
            raise AssertionError("shipped GC unit failed to run: " + started.stderr + log.stdout[-8000:])
        output = report_root / "native-result.json"
        assert output.stat().st_uid == 0
        result = json.loads(output.read_bytes())
        latest = json.loads((report_root / "latest.json").read_bytes())
        leaked = [path for path in refused if Path(path, "gc-unit-write-probe").exists()]
        return dict(result, latest_phases=sorted(latest), leaked=leaked, unit_started=True)
    finally:
        subprocess.run(["/usr/bin/systemctl", "stop", unit], check=False, capture_output=True)
        if unit_path.exists():
            unit_path.unlink()
            subprocess.run(["/usr/bin/systemctl", "daemon-reload"], check=False)
        shutil.rmtree(root)


@pytest.mark.slow
@pytest.mark.skipif(sys.platform != "linux" or
                    os.environ.get("BLUEPRINT_DISPOSABLE_LINUX_TEST") != "1",
                    reason="mandatory disposable hosted Linux systemd/UID proof; Mac skip is unmet")
def test_shipped_storage_gc_unit_starts_confined_and_runs_a_real_tick():
    command = [sys.executable, str(Path(__file__).resolve()), "--root-fixture"]
    if os.geteuid() != 0:
        command = ["sudo", "-n", "env", "BLUEPRINT_DISPOSABLE_LINUX_TEST=1",
                   "PYTHONDONTWRITEBYTECODE=1", *command]
    done = subprocess.run(command, capture_output=True, text=True, timeout=180, cwd=REPO,
                          env=os.environ | {"PYTHONDONTWRITEBYTECODE": "1"})
    assert done.returncode == 0, done.stdout + done.stderr
    result = json.loads(done.stdout.strip().splitlines()[-1])
    # 1. systemd accepted and ran the shipped directive set.
    assert result["unit_started"] is True
    # 2. The capability mask is exactly the unit's, and no new privileges can be gained.
    assert result["effective_caps"] == EXPECTED_CAPS
    assert result["no_new_privileges"] == "1"
    # 3. ProtectSystem=strict holds outside ReadWritePaths: both lanes folders, /etc/blueprint, /etc, unlisted folders.
    assert set(result["outside"].values()) == {errno.errorcode[errno.EROFS]}, result["outside"]
    assert len(result["outside"]) == 6 and result["leaked"] == []
    # 4. A real GC tick ran to its end and published its report in the storage-gc folder.
    assert result["phase_errors"] == [] and result["exit_code"] == 0
    assert result["latest_phases"] == result["phases"] and "report_digest" in result["phases"]


if __name__ == "__main__" and sys.argv[1:] == ["--root-fixture"]:
    print(json.dumps(_root_fixture(), sort_keys=True))


def test_the_sandbox_scratch_roots_are_classified_by_the_roots_they_stand_for(tmp_path):
    """Without systemd: the probe's classifier makes a real tick of the sandbox roots pass, and the mapping matters."""
    from blueprint_pipeline.control_plane_storage_gc import RUN_ACK, run_storage_gc
    from blueprint_pipeline.control_plane_storage_roots import require_storage_class

    namespace: dict = {}
    exec(CLASSIFIER_SOURCE, namespace)  # noqa: S102 - the very source the probe runs inside the unit
    real = "/var/lib/blueprint/pipeline-control-plane/engineering"
    stand_in = tmp_path / "sandbox-control-plane/engineering"
    stand_in.mkdir(parents=True)
    other = tmp_path / "sandbox-inputs/render-probes"
    other.mkdir(parents=True)
    reverse = {str(stand_in): real,
               str(other): "/var/lib/blueprint/task-evaluation-inputs/render-probes"}
    roots = (stand_in, other)
    report = run_storage_gc(scratch_roots=roots, apply=True, ack=RUN_ACK, classifier=namespace["mapping_classifier"](reverse))
    assert not report.get("phase_errors"), report.get("phase_errors")
    assert "scratch_directories" in report
    # The real classification of the real path holds, and the stand-in alone is unclassified.
    assert require_storage_class(real, expected="scratch", code="x").storage_class == "scratch"
    with pytest.raises(ValueError):
        require_storage_class(str(stand_in), expected="scratch", code="x")
    unmapped = run_storage_gc(scratch_roots=roots, apply=True, ack=RUN_ACK)
    assert unmapped["phase_errors"] == {"scratch_directories": "ValueError"}
