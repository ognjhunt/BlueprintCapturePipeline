from pathlib import Path

from blueprint_pipeline import website_tick
from blueprint_pipeline.website_capture_store import (
    HANDOFF_STORAGE_ROOT_ENV,
    capture_name_matches_request,
    handoff_storage_root,
)


def test_a_failing_clip_pass_is_counted_and_never_raised(tmp_path, monkeypatch):
    def boom(*_args, **_kwargs):
        raise RuntimeError("ffmpeg gone")

    monkeypatch.setattr("blueprint_pipeline.website_company_clip.tick", boom)
    assert website_tick.run_tick(tmp_path) == {"company_clip_tick_failed": 1}


def test_the_tick_prefixes_each_pass_and_prints_its_counts(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr("blueprint_pipeline.website_company_clip.tick", lambda root, stop_reason=None: {"published": 2})
    monkeypatch.setattr(website_tick, "trigger_stop_reason", lambda: (lambda: None))
    assert website_tick.main(["--storage-root", str(tmp_path)]) == 0
    assert capsys.readouterr().out.strip() == '{"company_clip_published": 2}'


def test_an_operator_hold_record_stops_the_tick(tmp_path):
    hold = tmp_path / "hold.json"
    stop = website_tick.trigger_stop_reason(hold_record=hold, release_env="UNSET_RELEASE_FOR_TEST")
    hold.write_text("{}")
    assert stop() == "operator_hold"


def test_capture_names_and_the_handoff_root(monkeypatch, tmp_path):
    assert capture_name_matches_request("abc", "walkthrough-abc")
    assert capture_name_matches_request("abc", "supplement-" + "a" * 40)
    assert not capture_name_matches_request("abc", "walkthrough-other")
    assert not capture_name_matches_request(None, "walkthrough-abc")
    monkeypatch.setenv(HANDOFF_STORAGE_ROOT_ENV, "relative/path")
    assert handoff_storage_root() is None
    monkeypatch.setenv(HANDOFF_STORAGE_ROOT_ENV, str(tmp_path))
    assert handoff_storage_root() == Path(tmp_path)
