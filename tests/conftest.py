from __future__ import annotations

import sys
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


#: Module-level host defaults that code writes to, reads, or switches on just because the folder
#: exists on the machine (module, attribute). ``tests/test_host_default_folders_unreachable.py``
#: checks each one is redirected inside a test.
HOST_DEFAULT_FOLDERS = (
    ("blueprint_pipeline.paid_spend_meter", "DEFAULT_METER_ROOT"),
    ("blueprint_pipeline.account_monthly_spend", "DEFAULT_ROOT"),
    ("blueprint_pipeline.account_monthly_spend", "HOST_ENVIRONMENT_FILE"),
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
def _isolated_control_plane_disk_reservation_root(tmp_path_factory, monkeypatch):
    """Exercise real disk admission without writing the host's production ledger."""
    root = tmp_path_factory.mktemp("control-plane-disk-reservations")
    from blueprint_pipeline import control_plane_disk_budget as budget

    original_reserve = budget.reserve_control_plane_disk

    def reserve(*args, **kwargs):
        if kwargs.get("reservation_root") == budget.DEFAULT_RESERVATION_ROOT:
            kwargs["reservation_root"] = root
        return original_reserve(*args, **kwargs)

    monkeypatch.setattr(budget, "reserve_control_plane_disk", reserve)
    return root
