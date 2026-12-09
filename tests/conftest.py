from __future__ import annotations

import sys
import json
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"


def _find_contracts_src_dir() -> Path | None:
    for parent in REPO_ROOT.parents:
        candidate = parent / "BlueprintContracts" / "src"
        if candidate.is_dir():
            return candidate
    return None

contract_src_dir = _find_contracts_src_dir()

for candidate in (REPO_ROOT, SRC_DIR, contract_src_dir):
    if candidate is None:
        continue
    if candidate.is_dir():
        candidate_str = str(candidate)
        if candidate_str not in sys.path:
            sys.path.insert(0, candidate_str)


@pytest.fixture(autouse=True)
def _isolated_pending_teardown_registry(tmp_path_factory, monkeypatch):
    """Paid lanes persist pending_teardown.v1 records; keep tests out of ~/."""
    registry = tmp_path_factory.mktemp("pending-teardowns")
    monkeypatch.setenv("BLUEPRINT_PENDING_TEARDOWN_DIR", str(registry))
    return registry


@pytest.fixture(autouse=True)
def _isolated_paid_provider_lane_lease_dir(tmp_path_factory, monkeypatch):
    """Paid lanes acquire an exclusive lane lease; keep tests out of ~/."""
    lease_dir = tmp_path_factory.mktemp("paid-lane-leases")
    monkeypatch.setenv("BLUEPRINT_PAID_PROVIDER_LANE_LEASE_DIR", str(lease_dir))
    return lease_dir


@pytest.fixture(autouse=True)
def _isolated_native_g1_site_registration_root(tmp_path_factory, monkeypatch):
    """The screening worker registers G1 sites by default; keep its rows out of the host's root."""
    root = tmp_path_factory.mktemp("native-g1-site-registrations")
    monkeypatch.setenv("BLUEPRINT_NATIVE_G1_SITE_REGISTRATION_ROOT", str(root))
    return root


@pytest.fixture(autouse=True)
def _isolated_control_plane_state(tmp_path_factory, monkeypatch):
    """The account spend report and the validation verdict store default to the host's
    ``/var/lib/blueprint``. A test run as root wrote both there on a development machine
    (2026-11-10) and later runs read that state; as another user the same tests fail.

    The spend report gets a temporary root per test (it decides paid admission). The verdict
    store gets a root nothing can be written under, for any user: CI's user never could write
    the default, so tests that count measurements rely on no verdict being kept
    (``test_sage_collision_partition``). A test of verdict reuse, or of the default root, sets
    or deletes the variable itself."""
    monkeypatch.setenv("BLUEPRINT_ACCOUNT_MONTHLY_SPEND_ROOT", str(tmp_path_factory.mktemp("account-monthly-spend")))
    # The state backup's ledger decides whether a withdrawal is finished; never the host's.
    monkeypatch.setenv("BLUEPRINT_CONTROL_PLANE_BACKUP_REPORT_ROOT", str(tmp_path_factory.mktemp("control-plane-backup")))
    blocked = tmp_path_factory.getbasetemp() / "validation-verdicts-are-not-kept-in-tests"
    blocked.touch(exist_ok=True)  # a file: nothing can be created beneath it
    monkeypatch.setenv("BLUEPRINT_VALIDATION_VERDICT_ROOT", str(blocked / "verdicts"))


#: Module-level host defaults that code writes to, reads, or switches on just because the folder
#: exists on the machine (module, attribute). ``tests/test_host_default_folders_unreachable.py``
#: checks each one is redirected inside a test.
HOST_DEFAULT_FOLDERS = (
    ("blueprint_pipeline.paid_spend_meter", "DEFAULT_METER_ROOT"),
    ("blueprint_pipeline.paid_spend_meter_sources", "DEFAULT_SCREENING_QUEUE_ROOT"),
    ("blueprint_pipeline.account_monthly_spend", "DEFAULT_ROOT"),
    ("blueprint_pipeline.account_monthly_spend", "HOST_ENVIRONMENT_FILE"),
    ("blueprint_pipeline.artisan_provider_choice", "DEFAULT_SUCCESSOR_ROOT"),
    ("blueprint_pipeline.validation_verdict_store", "DEFAULT_ROOT"),
    ("blueprint_pipeline.host_resident_launch_inputs", "PRODUCTION_LAUNCH_INPUT_ROOTS"),
    ("blueprint_pipeline.task_evaluation_scene_configuration_toolchain_archive", "DEFAULT_CACHE_PARENT"),
    ("blueprint_pipeline.meta_sam31", "_HOST_NODE"),
)
HOST_PREFIXES = ("/var/lib/blueprint", "/mnt/blueprint-work", "/etc/blueprint")
_SHIPPED_DEFAULTS: dict[tuple[str, str], object] = {}


def shipped_default(module_name: str, attribute: str):
    """The value the code ships with, for a test that checks it against the deploy files."""
    return _SHIPPED_DEFAULTS[(module_name, attribute)]


@pytest.fixture(autouse=True)
def _host_default_folders_unreachable(tmp_path_factory, monkeypatch):
    """On the host these folders exist, and the code above uses them because they exist: the
    spend meter journals into its default when the parent folder is there, the verdict store
    writes to its default when its variable is unset or empty, the launch input check switches
    on. A test run there (or as root anywhere, once one run has made the folder) would write
    test events into the real spend meter. Each default points at a path that does not exist,
    so a test behaves the same on a developer machine, in CI and on the host; ``meter_root()``
    still says "no meter". A test that wants one of these folders sets its own, as before."""
    import importlib

    missing = tmp_path_factory.getbasetemp() / "host-default-folders-are-not-reachable-from-tests"
    missing.touch(exist_ok=True)  # a file: nothing exists or can be created beneath it
    for module_name, attribute in HOST_DEFAULT_FOLDERS:
        module = importlib.import_module(module_name)
        value = _SHIPPED_DEFAULTS.setdefault((module_name, attribute), getattr(module, attribute))
        if isinstance(value, tuple):
            redirected = tuple(str(missing / str(item).lstrip("/")) for item in value)
        else:
            redirected = type(value)(missing / str(value).lstrip("/"))
        monkeypatch.setattr(module, attribute, redirected)


@pytest.fixture(autouse=True)
def _website_object_spec_agent_off(monkeypatch):
    """The spec research agent is on by default in production (2026-09-27); never
    let a test reach the web or the WebApp by default. A test that exercises
    research sets ``BLUEPRINT_WEBSITE_OBJECT_SPEC_AGENT`` itself."""
    monkeypatch.setenv("BLUEPRINT_WEBSITE_OBJECT_SPEC_AGENT", "0")


@pytest.fixture(autouse=True)
def _object_library_catalog_is_the_releases():
    """The object libraries' deployed catalog (``website_library_catalog.INDEXES``) is the release's own after every
    test: a test that deploys its fixture index as the catalog compile and the package read
    (``tests/test_website_object_library.deploy``) never leaves it to the next test."""
    yield
    module = sys.modules.get("blueprint_pipeline.website_library_catalog")
    if module is not None:
        module.INDEXES = module.SHIPPED_INDEXES


@pytest.fixture(autouse=True)
def _no_gemini_key_from_the_environment(monkeypatch):
    """A developer's or CI's own Gemini key never reaches a test: with one set, a job's model calls (the build plan,
    the build choice) would be real, paid calls on any test whose context is complete. A test that needs a key sets
    its own fake one."""
    for name in ("GEMINI_API_KEY", "GOOGLE_GENAI_API_KEY", "GOOGLE_AI_API_KEY", "GEMINI_API_KEY_FILE",
                 "GOOGLE_GENAI_API_KEY_FILE", "GOOGLE_AI_API_KEY_FILE"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture(autouse=True)
def _vast_credit_guard_off(monkeypatch):
    """The Vast credit guard is on by default (P-D01, 2026-11-05): with it on, every
    Vast launch first GETs the live account balance. Never let a test reach Vast
    by default. A test that exercises the guard sets
    ``BLUEPRINT_VAST_CREDIT_GUARD_ENABLED`` itself, or deletes it to test the default."""
    monkeypatch.setenv("BLUEPRINT_VAST_CREDIT_GUARD_ENABLED", "false")


@pytest.fixture
def legacy_runpod_mechanics(monkeypatch):
    """RunPod is retired (2026-11-05): no grant is issued for a RunPod allocation and
    the allocator and the RunPod render launcher refuse it. The retired lanes' own
    tests keep exercising their mechanics (redaction, teardown, ambiguity handling)
    with the refusal lifted, until the removal plan deletes those lanes and tests.
    Tests that prove the refusal never use this fixture."""
    from blueprint_pipeline import paid_resource_admission

    monkeypatch.setattr(paid_resource_admission, "RUNPOD_PROVIDER_RETIRED", False)


@pytest.fixture
def _single_threaded_verdict_persistence(monkeypatch):
    """Validator verdicts persist only while no other thread runs. A thread another
    test file leaves alive must not decide whether a persistence test persists;
    refusal under other threads keeps its own test in test_validation_verdict_reuse."""
    from blueprint_pipeline import validation_verdict_store

    monkeypatch.setattr(validation_verdict_store.threading, "active_count", lambda: 1)


@pytest.fixture
def _materialize_generated_manifest_publication_fixture(
    monkeypatch, tmp_path_factory
):
    """Turn legacy fake manifest URLs into strict publication receipts.

    Existing live-profile tests use exact-commit ``example/repo`` URLs as
    network-free fixtures. Generated production builders no longer accept that
    shortcut. This adapter creates the same self-digesting receipt the real GCS
    publisher returns, then calls the unmodified production validator.
    """

    from blueprint_pipeline.decision_evidence_contracts import canonical_digest
    from blueprint_pipeline import task_evaluation_live_profile as live_profile
    from blueprint_pipeline.robot_eval_provider_input_setup import (
        LIVE_PROFILE_MANIFEST_PUBLICATION_SEAMS,
    )

    original = live_profile.bind_live_profile_manifest_publication
    pytest_tmp_root = tmp_path_factory.getbasetemp().resolve()

    def bind_fixture(**kwargs):
        reference = str(kwargs.get("reference") or "")
        builder = str(kwargs.get("profile_builder") or "")
        if (
            "raw.githubusercontent.com/example/repo/" not in reference
            or LIVE_PROFILE_MANIFEST_PUBLICATION_SEAMS.get(builder)
            != "content_addressed_full_readback"
        ):
            return original(**kwargs)
        digest = str(kwargs["run_spec_digest"])
        matches = [
            item
            for item in kwargs["immutable_inputs"]
            if item.get("name") == "source_bundle_manifest"
            and item.get("digest") == digest
            and Path(str(item.get("path") or "")).expanduser().is_file()
        ]
        assert len(matches) == 1
        source = Path(str(matches[0]["path"])).expanduser().resolve()
        assert source.is_relative_to(pytest_tmp_root), (
            "publication fixture may write only beside pytest-owned inputs"
        )
        identity = digest.removeprefix("sha256:")
        receipt = {
            "schema_version": "task_evaluation_immutable_manifest_publication.v1",
            "status": "published",
            "source": {
                "path": str(source),
                "size_bytes": source.stat().st_size,
                "sha256": digest,
            },
            "profile_builder": builder,
            "publication_seam": "content_addressed_full_readback",
            "published_uri": f"gs://fixture/sha256/{identity[:2]}/{identity}.json",
            "storage_scheme": "gs",
            "remote_size_bytes": source.stat().st_size,
            "remote_sha256": digest,
            "provider_full_byte_readback_verified": True,
            "content_addressed_key": True,
            "exclusive_create": True,
            "upload_receipt_digest": "sha256:" + "a" * 64,
            "provider_compute_mutation_performed": False,
            "paid_resource_allocated": False,
            "raw_secret_values_recorded": False,
            "blockers": [],
            "receipt_digest": "",
        }
        receipt["receipt_digest"] = canonical_digest(
            receipt, digest_field="receipt_digest"
        )
        receipt_path = source.parent / (
            f".{builder}-{identity}.publication.json"
        )
        receipt_path.write_text(json.dumps(receipt), encoding="utf-8")
        return original(**{**kwargs, "reference": str(receipt_path)})

    monkeypatch.setattr(
        live_profile, "bind_live_profile_manifest_publication", bind_fixture
    )


@pytest.fixture(autouse=True)
def _isolated_control_plane_disk_reservation_root(tmp_path_factory, monkeypatch):
    """Exercise real disk admission without writing the host's production ledger."""
    root = tmp_path_factory.mktemp('control-plane-disk-reservations')
    from blueprint_pipeline import control_plane_disk_budget as budget
    original_reserve = budget.reserve_control_plane_disk
    def reserve(*args, **kwargs):
        if (kwargs.get('workload') in {'provider_archive_download', 'team_archive_extraction'}
                and kwargs.get('reservation_root') == budget.DEFAULT_RESERVATION_ROOT):
            kwargs['reservation_root'] = root
        return original_reserve(*args, **kwargs)
    monkeypatch.setattr(budget, 'reserve_control_plane_disk', reserve)
    # Hermetic archive extraction exercises the real shared reservation ledger;
    # deterministic capacity must not depend on the developer/CI host's free disk.
    arena = sys.modules.get('blueprint_pipeline.adp_isaac_lab_arena_vast')
    if arena is not None:
        from types import SimpleNamespace
        monkeypatch.setattr(arena, 'extraction_disk_usage', lambda _path: SimpleNamespace(
            total=2 * 1024**4, free=1024**4, used=1024**4))
    common = sys.modules.get('blueprint_pipeline.wam_async_runner_common')
    if common is not None:
        from types import SimpleNamespace
        monkeypatch.setattr(common, 'download_disk_usage', lambda _path: SimpleNamespace(
            total=2 * 1024**4, free=1024**4, used=1024**4))
    return root
