from __future__ import annotations

import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/verify_paid_resource_allocator.py"
SPEC = importlib.util.spec_from_file_location("verify_paid_resource_allocator", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
verifier = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(verifier)

CLIENT = "src/blueprint_pipeline/spaitial_client.py"
SIMULATION = "src/blueprint_pipeline/website_simulation.py"
CREATE_KEY = f"{SIMULATION}::_start_attempt::spaitial_create_world"


def test_repository_satisfies_paid_resource_allocator_verification():
    # CI runs this script as a step; the impacted lane runs the same whole-repository check as a sentinel.
    assert verifier.verify() == []


def test_the_manifest_is_exactly_what_the_scan_finds():
    table = json.loads(verifier.API_CALL_SITE_TABLE.read_text(encoding="utf-8"))
    assert set(table["sites"]) == set(verifier._repository_api_call_sites())
    assert table["sites"][CREATE_KEY]["class"] == "paid_admitted"


def test_spaitial_create_is_a_paid_signal() -> None:
    assert verifier._direct_paid_mutation_signals('self._api("POST", "/worlds", json_body=body)') == {
        "spaitial_world_create"}
    assert verifier._direct_paid_mutation_signals("world = client.create_world(file_id=f)") == {
        "spaitial_world_create"}
    # Reads and deletes of a world are not the paid call.
    assert verifier._direct_paid_mutation_signals('self._api("GET", f"/worlds/requests/{rid}")') == set()
    assert verifier._direct_paid_mutation_signals('self._api("DELETE", f"/worlds/requests/{rid}")') == set()


def test_unmanifested_spaitial_create_call_is_rejected() -> None:
    path = "src/blueprint_pipeline/new_world_maker.py"
    source = "def go(client, admission):\n    return client.create_world(file_id='f', title='t', idempotency_key='k', admission=admission)\n"
    assert verifier._unclassified_direct_mutators({path: source}, set()) == {path}
    key = f"{path}::go::spaitial_create_world"
    assert verifier._api_call_sites(path, source) == {key: ("spaitial", 2)}
    table = json.loads(verifier.API_CALL_SITE_TABLE.read_text(encoding="utf-8"))
    blockers = verifier._api_call_site_blockers({key: ("spaitial", 2)}, table, exact=False)
    assert len(blockers) == 1 and blockers[0].startswith(f"unclassified_paid_api_call_site:{key}")


def test_a_raw_post_to_worlds_is_a_call_site() -> None:
    source = "def make(c):\n    return c._api('POST', '/worlds', json_body={})\n"
    assert set(verifier._api_call_sites("scripts/x.py", source)) == {"scripts/x.py::make::spaitial_worlds_post"}


def _admitted_fixture(root: Path, body: str) -> tuple[str, dict]:
    package = root / "src/blueprint_pipeline"
    package.mkdir(parents=True)
    (package / "maker.py").write_text(body)
    key = "src/blueprint_pipeline/maker.py::make::spaitial_create_world"
    row = {"provider": "spaitial", "class": "paid_admitted", "via": "src/blueprint_pipeline/maker.py::make"}
    return key, {"schema_version": "paid_api_call_sites.v1", "sites": {key: row}}


def test_paid_call_site_must_take_or_check_an_admission(tmp_path: Path) -> None:
    key, table = _admitted_fixture(tmp_path / "unadmitted", "def make(client):\n    return client.create_world(file_id='f')\n")
    blockers = verifier._api_call_site_blockers({key: ("spaitial", 2)}, table, root=tmp_path / "unadmitted")
    assert any(item.startswith(f"paid_api_call_site_admission_missing:{key}") for item in blockers)
    assert f"spaitial_create_world_without_admission:{key}" in blockers
    checked = "from x import require_paid_resource_admission\n\n\ndef make(client, a):\n    require_paid_resource_admission(a)\n    return client.create_world(file_id='f', admission=a)\n"
    key, table = _admitted_fixture(tmp_path / "checked", checked)
    assert verifier._api_call_site_blockers({key: ("spaitial", 2)}, table, root=tmp_path / "checked") == []
    taken = "def make(client, admission):\n    return client.create_world(file_id='f', admission=admission)\n"
    key, table = _admitted_fixture(tmp_path / "taken", taken)
    assert verifier._api_call_site_blockers({key: ("spaitial", 2)}, table, root=tmp_path / "taken") == []
    # Reached through a same-module helper that only references the check, as website_simulation does.
    helper = ("def _admit(h):\n    check = h.admit or require_paid_resource_admission\n    return check\n\n\n"
              "def make(client, h):\n    _admit(h)\n    return client.create_world(admission={'a': 1})\n")
    key, table = _admitted_fixture(tmp_path / "helper", helper)
    assert verifier._api_call_site_blockers({key: ("spaitial", 2)}, table, root=tmp_path / "helper") == []


def test_a_stale_manifest_row_is_rejected() -> None:
    table = json.loads(verifier.API_CALL_SITE_TABLE.read_text(encoding="utf-8"))
    gone = "src/blueprint_pipeline/deleted_lane.py::f::openai_client_construction"
    grown = {**table, "sites": {**table["sites"], gone: {"provider": "openai", "class": "not_paid", "reason": "x"}}}
    blockers = verifier._api_call_site_blockers(verifier._repository_api_call_sites(), grown)
    assert blockers == [f"stale_paid_api_call_site_row:{gone}"]


def test_the_real_create_sites_take_or_check_an_admission() -> None:
    for relative, name in ((CLIENT, "create_world"), (SIMULATION, "_start_attempt")):
        source = (verifier.ROOT / relative).read_text(encoding="utf-8")
        assert verifier._function_reaches_admission(source, name) is True
    assert verifier._create_world_calls_without_admission(
        (verifier.ROOT / SIMULATION).read_text(encoding="utf-8")) == []


def test_s3_write_or_delete_is_discovered_and_unclassified() -> None:
    source = "client.upload_file(path, bucket, key)\nclient.delete_object(Bucket=bucket, Key=key)"
    assert verifier._direct_paid_mutation_signals(source) == {"s3_object_write_or_delete"}
    assert verifier._unclassified_direct_mutators(
        {"src/blueprint_pipeline/new_s3_bypass.py": source}, set()
    ) == {"src/blueprint_pipeline/new_s3_bypass.py"}


def test_provider_hostname_signals_use_exact_regex_matching() -> None:
    source = 'request = {"url": "https://api.runpod.io/v2/pods", "method": "POST"}\n'
    assert verifier._direct_paid_mutation_signals(source) == {"runpod_pod_create"}


def test_unmanifested_script_mutator_is_rejected() -> None:
    path = "scripts/new_paid_bypass.py"
    source = 'client.upload_file("source", "bucket", "key")'
    assert verifier._unclassified_direct_mutators({path: source}, set()) == {path}


def test_production_scan_recurses_through_source_and_scripts(tmp_path: Path) -> None:
    source = tmp_path / "src/blueprint_pipeline/nested/adapter.py"
    script = tmp_path / "scripts/nested/executor.py"
    source.parent.mkdir(parents=True)
    script.parent.mkdir(parents=True)
    source.write_text("", encoding="utf-8")
    script.write_text("", encoding="utf-8")
    assert verifier._production_python_paths(tmp_path) == [script, source]


def test_cloud_run_job_mutation_is_discovered_including_run_v2_clients() -> None:
    mutations = (
        'API = "https://run.googleapis.com"\nurl = f"{API}/v2/{job}:run"\n',
        'url = f"https://run.googleapis.com/v2/{execution}:cancel"\n',
        "from google.cloud import run_v2\nrun_v2.JobsClient().run_job(name=job)\n",
        "import google.cloud.run_v2 as cloud_run\n",
        "client = ExecutionsClient()\nclient.cancel_execution(name=name)\n",
        "request = RunJobRequest(name=job, overrides=overrides)\n",
    )
    for source in mutations:
        assert "gcp_cloud_run_job_mutation" in verifier._direct_paid_mutation_signals(source), source
        assert verifier._unclassified_direct_mutators(
            {"src/blueprint_pipeline/new_cloud_run_launcher.py": source}, set()
        ) == {"src/blueprint_pipeline/new_cloud_run_launcher.py"}
    for source in (
        "def compile_new_site_task_evaluation_run_v2(value):\n    return value\n",
        'run_v2 = sub.add_parser("run-v2")\n',
        'DOCS = "https://run.googleapis.com/v2/projects/p/locations/l/jobs/j"\n',
    ):
        assert verifier._direct_paid_mutation_signals(source) == set(), source


def test_presigned_put_and_copy_object_are_discovered_and_unclassified() -> None:
    writers = (
        ('url = client.generate_presigned_url("put_object", Params=params, ExpiresIn=60)',
         "s3_presigned_write_authority"),
        ("url = client.generate_presigned_url(\n    ClientMethod='upload_part', Params=params)",
         "s3_presigned_write_authority"),
        ('method = "put_object"\nurl = client.generate_presigned_url(method, Params=params)',
         "s3_presigned_write_authority"),
        ("client.copy_object(Bucket=bucket, Key=key, CopySource=source)", "s3_object_write_or_delete"),
        ("client.upload_part_copy(Bucket=bucket, Key=key, UploadId=upload, PartNumber=1, CopySource=source)",
         "s3_object_write_or_delete"),
    )
    for source, signal in writers:
        assert signal in verifier._direct_paid_mutation_signals(source), source
        assert verifier._unclassified_direct_mutators(
            {"scripts/new_object_writer.py": source}, set()
        ) == {"scripts/new_object_writer.py"}
    assert verifier._direct_paid_mutation_signals(
        'url = client.generate_presigned_url("get_object", Params=params, ExpiresIn=60)'
    ) == set()
    manifest = json.loads(verifier.MUTATION_SURFACE_MANIFEST.read_text(encoding="utf-8"))
    classified = {row["path"] for row in manifest["surfaces"]}
    production = {
        path.relative_to(verifier.ROOT).as_posix(): path.read_text(encoding="utf-8")
        for path in verifier._production_python_paths()
    }
    assert verifier._unclassified_direct_mutators(production, classified) == set()


def test_api_priced_call_sites_are_detected_for_each_provider():
    cases = {
        "from openai import OpenAI\ndef f():\n    return OpenAI()\n": ("openai", "f", "openai_client_construction"),
        "def f(agent):\n    return Runner.run_sync(agent, 'x')\n": ("openai", "f", "openai_agents_sdk_runner"),
        "URL = 'https://api.openai.com/v1/responses'\n": ("openai", "<module>", "openai_api_url"),
        "from google import genai\ndef f():\n    return genai.Client(api_key='k')\n": (
            "gemini", "f", "gemini_client_construction"),
        "U = 'https://generativelanguage.googleapis.com/v1beta'\n": ("gemini", "<module>", "gemini_api_url"),
        "U = 'https://api.worldlabs.ai'\n": ("world_labs", "<module>", "world_labs_api_url"),
        "U = 'https://api.meta.ai/v1/responses'\n": ("meta_sam", "<module>", "meta_sam_api_url"),
        "U = 'https://api.spaitial.ai/v1'\n": ("spaitial", "<module>", "spaitial_api_url"),
        "def f():\n    return SpaitialClient('k')\n": ("spaitial", "f", "spaitial_client_construction"),
    }
    for source, (provider, scope, signal) in cases.items():
        sites = verifier._api_call_sites("scripts/x.py", source)
        key = f"scripts/x.py::{scope}::{signal}"
        assert sites == {key: (provider, sites[key][1])}, source
    assert verifier._api_call_sites("scripts/x.py", "A = ['api.openai.com']\n") == {}
