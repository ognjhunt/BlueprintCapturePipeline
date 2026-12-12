from __future__ import annotations

import importlib.util
import json
import zipfile
from pathlib import Path

import pytest

from blueprint_pipeline.provider_runtime_bundle_contract import (
    provider_runtime_contract_blockers,
)
from blueprint_pipeline.wam_provider_output import inspect_provider_runtime_output_zip


def _load_provider_runner():
    path = (
        Path(__file__).resolve().parents[1]
        / "scripts/adp_aura_author_smoke_provider_runner.py"
    )
    spec = importlib.util.spec_from_file_location("adp_aura_provider_runner", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")






















def test_provider_contract_rejects_generic_import_smoke() -> None:
    blockers = provider_runtime_contract_blockers(
        provider_bundle_kind="adp_aura_smoke",
        entrypoint_text="adp_aura_smoke_runner_failed_without_runtime_result "
        "blocked_adp_aura_smoke_process_exited_without_result "
        "--no-build-isolation setuptools==80.9.0 torch==2.5.1",
        runner_text="import torch",
    )
    assert blockers == ["provider_runner_missing_adp_aura_smoke_runtime_contract"]


def test_provider_contract_rejects_isolated_native_extension_build() -> None:
    blockers = provider_runtime_contract_blockers(
        provider_bundle_kind="adp_aura_smoke",
        entrypoint_text=(
            "adp_aura_smoke_runner_failed_without_runtime_result "
            "blocked_adp_aura_smoke_process_exited_without_result torch==2.5.1"
        ),
        runner_text=(
            "adp_aura_author_smoke_result.json inpaint_init_executed "
            "author_source_modified published_expected_output_bound "
            "depth_anything3_used"
        ),
    )
    assert blockers == ["provider_entrypoint_missing_runtime_result_crash_fallback"]




def test_provider_runner_accepts_only_exact_runtime_model_files(tmp_path: Path) -> None:
    runner = _load_provider_runner()
    snapshot = tmp_path / "snapshot"
    source = snapshot / "component/model.safetensors"
    source.parent.mkdir(parents=True)
    source.write_bytes(b"exact-publisher-model")
    model = {
        "materialized_files": [
            {
                "path": "component/model.safetensors",
                "size_bytes": source.stat().st_size,
                "sha256": runner._sha256(source),
            }
        ],
        "materialized_total_size_bytes": source.stat().st_size,
    }

    runner._verify_runtime_model_snapshot(snapshot, model)

    source.write_bytes(b"mutated-publisher-model")
    with pytest.raises(ValueError, match="aurafusion360_runtime_model_file_changed"):
        runner._verify_runtime_model_snapshot(snapshot, model)


def test_provider_runner_rejects_unbound_runtime_model_file(tmp_path: Path) -> None:
    runner = _load_provider_runner()
    snapshot = tmp_path / "snapshot"
    source = snapshot / "model_index.json"
    snapshot.mkdir()
    source.write_bytes(b"{}")
    model = {
        "materialized_files": [
            {
                "path": source.name,
                "size_bytes": source.stat().st_size,
                "sha256": runner._sha256(source),
            }
        ],
        "materialized_total_size_bytes": source.stat().st_size,
    }
    (snapshot / "unbound.bin").write_bytes(b"unexpected")

    with pytest.raises(ValueError, match="aurafusion360_runtime_model_file_set_changed"):
        runner._verify_runtime_model_snapshot(snapshot, model)


def test_provider_runner_materializes_exact_hardlinked_cache_alias(tmp_path: Path) -> None:
    runner = _load_provider_runner()
    cache = tmp_path / "hub"
    source = cache / "models--prs-eth--marigold-depth-v1-0/snapshots/revision"
    source.mkdir(parents=True)
    source_file = source / "model_index.json"
    source_file.write_bytes(b"exact-marigold-snapshot")
    model = {
        "repository": "prs-eth/marigold-v1-0",
        "revision": "revision",
        "cache_alias_of": "prs-eth/marigold-depth-v1-0",
        "materialized_files": [
            {
                "path": source_file.name,
                "size_bytes": source_file.stat().st_size,
                "sha256": runner._sha256(source_file),
            }
        ],
        "materialized_total_size_bytes": source_file.stat().st_size,
    }

    alias = runner._materialize_cache_alias(
        cache=cache,
        source_snapshot=source,
        model=model,
    )

    alias_file = alias / source_file.name
    assert alias_file.read_bytes() == source_file.read_bytes()
    assert alias_file.stat().st_ino == source_file.stat().st_ino
    assert (
        cache / "models--prs-eth--marigold-v1-0/refs/main"
    ).read_text(encoding="utf-8") == "revision"


def test_provider_runner_rejects_cache_alias_with_missing_source_file(
    tmp_path: Path,
) -> None:
    runner = _load_provider_runner()
    with pytest.raises(ValueError, match="cache_alias_source_missing"):
        runner._materialize_cache_alias(
            cache=tmp_path / "hub",
            source_snapshot=tmp_path / "missing-source",
            model={
                "repository": "prs-eth/marigold-v1-0",
                "revision": "revision",
                "cache_alias_of": "prs-eth/marigold-depth-v1-0",
                "materialized_files": [
                    {"path": "missing.bin", "size_bytes": 1, "sha256": "sha256:x"}
                ],
                "materialized_total_size_bytes": 1,
            },
        )


def test_provider_runner_retains_same_camera_quality_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from PIL import Image

    runner = _load_provider_runner()
    monkeypatch.setattr(runner, "QUALITY_FRAME_INDICES", (0,))
    produced = tmp_path / "produced"
    reference = tmp_path / "reference"
    produced.mkdir()
    reference.mkdir()
    Image.new("RGB", (4, 3), (10, 20, 30)).save(produced / "00000.png")
    Image.new("RGB", (4, 3), (12, 20, 30)).save(reference / "00000.png")
    retained = tmp_path / "output/artifacts/quality_frames"

    comparison = runner._compare_quality_frames(
        produced_render_dir=produced,
        reference_render_dir=reference,
        retained_root=retained,
    )

    assert comparison["claim_ceiling"] == (
        "same_camera_similarity_to_publisher_expected_point_cloud"
    )
    assert comparison["physical_or_hidden_surface_truth"] is False
    assert comparison["frame_indices"] == [0]
    frame = comparison["frame_comparisons"][0]
    assert frame["width"] == 4
    assert frame["height"] == 3
    assert frame["mean_absolute_error_8bit"] == pytest.approx(2.0 / 3.0)
    assert frame["psnr_db"] == pytest.approx(46.8814162426)
    assert (tmp_path / "output" / frame["produced"]["relative_path"]).is_file()
    assert (
        tmp_path / "output" / frame["publisher_reference"]["relative_path"]
    ).is_file()


def test_provider_runner_prepares_hardlinked_quality_reference_model(
    tmp_path: Path,
) -> None:
    runner = _load_provider_runner()
    runtime = tmp_path / "runtime"
    working_output = tmp_path / "working-output"
    working_output.mkdir()
    (working_output / "cfg_args").write_text("Namespace(sh_degree=3)", encoding="utf-8")
    expected = tmp_path / "published_expected_point_cloud.ply"
    expected.write_bytes(b"exact-publisher-reference")

    reference_model = runner._prepare_quality_reference_model(
        runtime=runtime,
        working_output=working_output,
        expected_point_cloud=expected,
    )

    retained = (
        reference_model
        / "point_cloud/iteration_object_inpaint_init/point_cloud.ply"
    )
    assert retained.read_bytes() == expected.read_bytes()
    assert retained.stat().st_ino == expected.stat().st_ino
    assert (reference_model / "cfg_args").read_text(encoding="utf-8") == (
        "Namespace(sh_degree=3)"
    )




def test_output_inspector_recognizes_aura_runtime_result(tmp_path: Path) -> None:
    output = tmp_path / "output.zip"
    with zipfile.ZipFile(output, "w") as archive:
        archive.writestr(
            "adp_aura_author_smoke_result.json",
            json.dumps({"status": "blocked", "blockers": ["typed_runtime_failure"]}),
        )
    inspection = inspect_provider_runtime_output_zip(output)
    assert inspection["runtime_result_present"] is True
    assert inspection["runtime_result_blockers"] == ["typed_runtime_failure"]
