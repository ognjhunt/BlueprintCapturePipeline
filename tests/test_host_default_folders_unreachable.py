"""No test reaches the host's own folders: the spend meter, the verdict store and the rest.

On the control-plane host these folders exist and code uses them because they exist. A test run
there must not put test events into the real spend meter or test verdicts into the real store;
``tests/conftest.py`` points each default somewhere that does not exist.
"""

from __future__ import annotations

import importlib
from pathlib import Path

from tests.conftest import HOST_DEFAULT_FOLDERS, HOST_PREFIXES


def _on_host(value) -> bool:
    text = str(value)
    return any(text == prefix or text.startswith(prefix + "/") or text.startswith(prefix + "-")
               for prefix in HOST_PREFIXES)


def test_no_module_default_host_folder_is_reachable_from_a_test():
    for module_name, attribute in HOST_DEFAULT_FOLDERS:
        value = getattr(importlib.import_module(module_name), attribute)
        for item in value if isinstance(value, tuple) else (value,):
            assert not _on_host(item), f"{module_name}.{attribute} is {item}"
            assert not Path(item).exists(), f"{module_name}.{attribute} exists: {item}"


def test_the_effective_folders_seen_inside_a_test_are_off_the_host(monkeypatch):
    from blueprint_pipeline import (account_monthly_spend, artisan_provider_choice, host_resident_launch_inputs,
                                    paid_spend_meter, task_evaluation_scene_configuration_toolchain_archive,
                                    validation_verdict_store)

    assert paid_spend_meter.meter_root({}) is None  # still "no meter" unless a test configures one
    assert account_monthly_spend.account_root({}) is None
    assert account_monthly_spend.limit_required({}) is False
    assert artisan_provider_choice._successor_path("sha256:" + "a" * 64, {}) is None
    assert host_resident_launch_inputs.configured_launch_input_roots({}) == ()
    monkeypatch.delenv(task_evaluation_scene_configuration_toolchain_archive.CACHE_ROOT_ENV, raising=False)
    assert task_evaluation_scene_configuration_toolchain_archive.resolve_cache_root() is None
    for value in ("", None):
        if value is None:
            monkeypatch.delenv(validation_verdict_store.ROOT_ENV, raising=False)
        else:
            monkeypatch.setenv(validation_verdict_store.ROOT_ENV, value)
        assert not _on_host(validation_verdict_store.verdict_root())
