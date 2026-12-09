from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import ModuleType

import pytest

_SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"


def _load_runner(module_name: str, file_name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(module_name, _SCRIPTS_DIR / file_name)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def sam3() -> ModuleType:
    return _load_runner("object_index_sam3_runner", "object_index_sam3_runner.py")


# --- SAM3 runner -----------------------------------------------------------


def test_sam3_environment_normalization(sam3: ModuleType) -> None:
    assert sam3._environment({"environment": "kitchen"}) == "kitchen"
    assert sam3._environment({"environment": "WAREHOUSE"}) == "warehouse"
    assert sam3._environment({"environment": "  Office  "}) == "office"
    # unknown / missing / non-string normalize to "auto".
    assert sam3._environment({"environment": "spaceship"}) == "auto"
    assert sam3._environment({}) == "auto"
    assert sam3._environment({"environment": ""}) == "auto"
    assert sam3._environment({"environment": 7}) == "auto"


def test_sam3_run_skips_when_video_missing(sam3: ModuleType, tmp_path: Path) -> None:
    result = sam3._run_sam3({"video_path": str(tmp_path / "absent.mov")})
    assert result["backend_status"] == "skipped"
    assert result["reason"] == "video_not_found"
    assert result["objects"] == []
    # blank / missing video_path is also treated as video_not_found.
    assert sam3._run_sam3({})["reason"] == "video_not_found"
    assert sam3._run_sam3({"video_path": "   "})["reason"] == "video_not_found"


def test_sam3_main_arg_validation(sam3: ModuleType, tmp_path: Path) -> None:
    assert sam3.main([]) == 2
    assert sam3.main(["only-one"]) == 2
    assert sam3.main(["a", "b", "c"]) == 2
    input_path = tmp_path / "in.json"
    output_path = tmp_path / "out.json"
    input_path.write_text("{}", encoding="utf-8")
    assert sam3.main([str(input_path), str(output_path)]) == 0
    written = json.loads(output_path.read_text(encoding="utf-8"))
    assert written["backend_status"] == "skipped"
    assert written["reason"] == "video_not_found"
