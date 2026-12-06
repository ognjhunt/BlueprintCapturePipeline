"""The ownership index of the roots that record no site: what it reads as a record, and what it keeps without blocking.

Beta journey step: site withdrawal. Synthetic entries under a temporary root; ids are made up.
"""
# Covers: src/blueprint_pipeline/website_withdrawal_site_index.py
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import pytest

from blueprint_pipeline import website_withdrawal_site_index as site_index

SITE = {"seeds": {"site-req1", "walkthrough-req1"}, "site_tokens": {"site-req1", "walkthrough-req1"}}
HOUR = 3600.0


@pytest.fixture()
def roots(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "staged-inputs"
    root.mkdir()
    return tmp_path / "index", root


def _staged(root: Path, name: str, records: dict[str, bytes]) -> Path:
    """A staging entry as scene preparation writes it: every file under its content digest, with no suffix."""

    entry = root / name
    entry.mkdir()
    for digest, payload in records.items():
        (entry / digest).write_bytes(payload)
    return entry


def _aged(entry: Path, at: float) -> Path:
    for directory, directories, files in os.walk(entry, topdown=False):
        for name in (*files, *directories):
            os.utime(Path(directory) / name, (at, at), follow_symlinks=False)
    os.utime(entry, (at, at))
    return entry


def _look(roots: tuple[Path, Path], **overrides) -> dict:
    index_root, root = roots
    site_index.advance(index_root, [root], now=time.time())
    return site_index.lookup(index_root, [root], **{**SITE, **overrides})[0]


def test_a_record_kept_under_its_digest_with_no_suffix_is_read(roots):
    _, root = roots
    _staged(root, "website-aaaa-preparation", {
        "0" * 64: json.dumps({"scene_id": "site-req1", "status": "frozen"}).encode(),
        "1" * 64: b"\x89PNG\r\n a frame"})
    _staged(root, "website-bbbb-preparation", {
        "2" * 64: b'\n  {"scene_id": "site-other-0002", "status": "frozen"}', "3" * 64: b"\x00\x00 a video"})
    # Not JSON: bytes that happen to hold an id are not a record, and the entry names nobody.
    _staged(root, "website-cccc-preparation", {"4" * 64: b"\x00binary site-req1 \x00"})
    row = _look(roots)
    assert [entry["name"] for entry in row["owned"]] == ["website-aaaa-preparation"]
    assert row["owner_unknown"] == [{"name": "website-cccc-preparation", "reason": "no_site_named"}]
    assert row["shared"] == [] and row["status"] == "indexed"
    # The other site's entry is neither this site's nor unknown, and the delete-time read agrees.
    assert site_index.confirm_owned(root / "website-aaaa-preparation", **SITE) is None
    assert site_index.confirm_owned(root / "website-bbbb-preparation", **SITE) \
        == "fresh_read_names_no_identifier_of_this_site"


def test_an_entry_naming_this_site_and_another_in_suffixless_records_is_shared_never_owned(roots):
    _, root = roots
    _staged(root, "website-dddd-preparation", {"5" * 64: b'{"scene_id": "site-req1"}',
                                              "6" * 64: b'[{"scene_id": "site-other-0002"}]'})
    row = _look(roots)
    assert row["owned"] == [] and row["shared"] == ["website-dddd-preparation"]


def test_a_sweep_by_an_older_reader_is_done_again_at_once(roots):
    index_root, root = roots
    entry = _staged(root, "website-eeee-preparation", {"7" * 64: b'{"scene_id": "site-req1"}'})
    now = time.time()
    site_index.advance(index_root, [root], now=now)
    path = index_root / (root.name + ".json")
    index = json.loads(path.read_text())
    # As the reader before this one left it: no reader mark, the entry read as naming nobody.
    del index["reader"]
    index["entries"][entry.name] = {"status": "owner_unknown", "reason": "no_site_named", "tokens": [],
                                    "fingerprint": "sha256:" + "0" * 64, "links": {}, "links_complete": True}
    path.write_text(json.dumps(index))
    stale = site_index.lookup(index_root, [root], **SITE)[0]
    assert stale["status"] == "unknown" and stale["unscanned"] == [entry.name]
    # Well inside the day a finished sweep otherwise rests.
    assert site_index.advance(index_root, [root], now=now + 60)[root.name] == "complete"
    assert [item["name"] for item in site_index.lookup(index_root, [root], **SITE)[0]["owned"]] == [entry.name]


def _stamp(epoch: float) -> str:
    return time.strftime("%Y%m%dt%H%M%Sz", time.gmtime(epoch))


@pytest.fixture()
def changed_at(monkeypatch):
    """Change times, which no test can set on disk: a path named here reads as changed then."""

    times: dict[str, float] = {}
    real = os.lstat

    def lstat(path, *args, **kwargs):
        info = real(path, *args, **kwargs)
        at = times.get(os.fspath(path))
        if at is None:
            return info
        return os.stat_result((*info[:9], int(at)), {"st_mtime": info.st_mtime, "st_ctime": at,
                                                     "st_mtime_ns": info.st_mtime_ns, "st_atime": info.st_atime})

    monkeypatch.setattr(site_index.os, "lstat", lstat)
    return times


def test_an_entry_naming_no_site_and_complete_before_the_site_came_does_not_block(roots, changed_at):
    _, root = roots
    first = float(int(time.time()) - 10 * 86400)
    before = first - site_index.OLDER_THAN_SITE_MARGIN_SECONDS - HOUR
    old = f"scene-aaaa-{_stamp(before - 86400)}-preparation"

    def entry(name: str, nested: bool = True) -> Path:
        made = _staged(root, name, {"8" * 64: b"\x00 bytes"})
        if nested:
            (made / "nested").mkdir()
            (made / "nested" / "blob").write_bytes(b"\x00 bytes")
        _aged(made, before)
        for path in (made, made / "nested", made / ("8" * 64), made / "nested" / "blob"):
            changed_at[str(path)] = before
        return made

    older = entry(old)
    # A file hard-linked from an earlier attempt brings its old time; the directory it was linked into does not.
    carried = entry(f"scene-bbbb-{_stamp(before - 86400)}-preparation")
    changed_at[str(carried / "nested")] = first + HOUR
    # One file written inside the margin is enough.
    late_file = entry(f"scene-cccc-{_stamp(before - 86400)}-preparation")
    os.utime(late_file / "nested" / "blob", (first - HOUR, first - HOUR))
    # Every time set back, but the release that staged it is from after the site came.
    late_stamp = entry(f"scene-dddd-{_stamp(first + 86400)}-preparation")
    unstamped = entry("scene-eeee-preparation")
    linked = entry(f"scene-ffff-{_stamp(before - 86400)}-preparation")
    (linked / "elsewhere").symlink_to(root)
    os.utime(linked, (before, before))
    fresh = _staged(root, f"scene-gggg-{_stamp(before - 86400)}-preparation", {"9" * 64: b"\x00 bytes"})

    row = _look(roots, site_earliest_record_epoch=first)
    assert row["older_than_site"] == [{"name": older.name, "latest_change_epoch": pytest.approx(before),
                                       "name_stamp_epoch": pytest.approx(before - 86400, abs=1)}]
    assert sorted(item["name"] for item in row["owner_unknown"]) == sorted(
        item.name for item in (carried, late_file, late_stamp, unstamped, linked, fresh))
    assert row["status"] == "indexed"
    blocking = site_index.blocking([row])
    assert [(item["holder"], item["count"]) for item in blocking] == [("pipeline_root_owner_unknown", 6)]
    kept = site_index.kept([row])
    assert [(item["holder"], item["count"]) for item in kept] == [("pipeline_root_entries_older_than_site", 1)]
    assert kept[0]["site_earliest_record_epoch"] == first
    assert older.is_dir()
    # With no earliest record of the site, nothing is judged by time.
    assert _look(roots)["older_than_site"] == []
    assert len(_look(roots)["owner_unknown"]) == 7


def test_a_stamp_is_read_only_as_a_whole_date_in_the_name():
    assert site_index.name_stamp("website-0123-abcd-20261127t025633z-64b0-preparation") == 1795748193.0
    assert site_index.name_stamp("scene-aaaa-20260912t213938z-x-20261127t025633z-preparation") == 1795748193.0
    assert site_index.name_stamp("scene-aaaa-preparation") is None
    assert site_index.name_stamp("scene-aaaa-20261399t000000z-preparation") is None


def test_an_entry_the_index_could_not_read_is_never_judged_by_its_age(roots, monkeypatch):
    _, root = roots
    first = time.time() - 10 * 86400
    entry = root / "scene-too-large-20260101t000000z"
    entry.mkdir()
    (entry / "record.json").write_text(json.dumps({"note": "x" * 64}))
    _aged(entry, first - 30 * 86400)
    monkeypatch.setattr(site_index, "MAX_FILE_BYTES", 8)
    row = _look(roots, site_earliest_record_epoch=first)
    assert row["older_than_site"] == []
    # It stays unread, which keeps the root unknown for every site.
    assert row["unscanned"] == [entry.name] and row["status"] == "unknown"


def test_a_top_level_symbolic_link_is_listed_and_does_not_keep_the_root_unknown(roots):
    _, root = roots
    target = root / "releases" / ("0" * 40)
    (root / "active-release").symlink_to(target)  # dangling, as a retired release leaves it
    _staged(root, "website-ffff-preparation", {"b" * 64: b'{"scene_id": "site-req1"}'})
    row = _look(roots)
    assert row["status"] == "indexed" and row["unscanned"] == []
    assert row["links"] == [{"name": "active-release", "target": str(target)}]
    assert site_index.blocking([row]) == []
    assert [item["holder"] for item in site_index.kept([row])] == ["pipeline_root_links"]
    assert (root / "active-release").is_symlink()


def test_any_other_special_entry_still_keeps_the_root_unknown(roots):
    _, root = roots
    os.mkfifo(root / "a-pipe")
    row = _look(roots)
    assert row["status"] == "unknown" and row["unscanned"] == ["a-pipe"] and row["links"] == []
    assert [item["holder"] for item in site_index.blocking([row])] == ["pipeline_root_not_indexed"]


def test_a_link_that_leads_somewhere_keeps_the_root_unknown(roots, tmp_path):
    _, root = roots
    moved = tmp_path / "another-volume" / "website-moved-preparation"
    moved.mkdir(parents=True)
    (moved / ("c" * 64)).write_text(json.dumps({"scene_id": "site-req1"}))
    (root / "website-moved-preparation").symlink_to(moved)
    row = _look(roots)
    assert row["status"] == "unknown" and row["unscanned"] == ["website-moved-preparation"] and row["links"] == []
    assert [item["holder"] for item in site_index.blocking([row])] == ["pipeline_root_not_indexed"]
    assert (moved / ("c" * 64)).is_file()


def test_a_shared_store_that_is_itself_a_live_link_keeps_the_root_unknown(roots, tmp_path):
    from blueprint_pipeline import website_withdrawal_content_blobs as content_blobs

    _, root = roots
    store = tmp_path / "another-volume" / "store"
    store.mkdir(parents=True)
    (store / "blob").write_bytes(b"\x00 a blob of the site")
    (root / content_blobs.STORE_ENTRY).symlink_to(store)
    row = _look(roots)
    assert row["status"] == "unknown" and row["unscanned"] == [content_blobs.STORE_ENTRY]


@pytest.mark.parametrize("record", [
    {"output_identity": {"id": "site-req1-configured"}},
    {"video": "walkthrough-req1.mov"},
    {"path": "captures/walkthrough-req1-frames/0001.png"},
])
def test_an_entry_naming_the_site_only_in_another_form_blocks_and_is_never_deleted(roots, record):
    _, root = roots
    entry = _staged(root, "website-hhhh-20200101t000000z-preparation", {"d" * 64: json.dumps(record).encode()})
    _aged(entry, time.time() - 400 * 86400)
    row = _look(roots, seeds=SITE["seeds"], site_tokens={*SITE["site_tokens"], "site-req1-configured"},
                site_earliest_record_epoch=time.time() - 86400)
    assert row["owned"] == [] and row["older_than_site"] == []
    assert row["owner_unknown"] == [{"name": entry.name, "reason": site_index.OTHER_FORM_REASON}]
    assert [item["holder"] for item in site_index.blocking([row])] == ["pipeline_root_owner_unknown"]


def test_a_python_install_path_is_not_an_id(roots):
    _, root = roots
    _staged(root, "website-iiii-preparation", {"e" * 64: b'{"path": "/opt/venv/lib/site-packages/usd"}'})
    # Beside the site's id it does not make the entry shared.
    _staged(root, "website-jjjj-preparation", {"f" * 64: b'{"scene_id": "site-req1", "p": "lib/site-packages/x"}'})
    row = _look(roots)
    assert row["owner_unknown"] == [{"name": "website-iiii-preparation", "reason": "no_site_named"}]
    assert [item["name"] for item in row["owned"]] == ["website-jjjj-preparation"] and row["shared"] == []


def test_a_file_rewritten_in_place_with_its_time_put_back_is_not_older_than_the_site(roots, changed_at):
    _, root = roots
    first = float(int(time.time()) - 10 * 86400)
    before = first - site_index.OLDER_THAN_SITE_MARGIN_SECONDS - HOUR
    entry = _staged(root, f"scene-kkkk-{_stamp(before - 86400)}-preparation", {"8" * 64: b"\x00 old bytes"})
    _aged(entry, before)
    changed_at[str(entry)] = before
    # The file's change time is real and is now: this test wrote it, as a rewrite in place would.
    row = _look(roots, site_earliest_record_epoch=first)
    assert row["older_than_site"] == [] and [item["name"] for item in row["owner_unknown"]] == [entry.name]


def test_an_entry_that_runs_out_of_one_passes_budget_is_read_by_the_next_pass(roots):
    """The sweep must not pass an entry whose read ran out of the pass's bytes: it is read first by the next pass."""
    index_root, root = roots
    _staged(root, "scene-a", {"a" * 64: b'{"scene_id": "site-other-0002"}' + b" " * 2000})
    _staged(root, "scene-b", {"b" * 64: b'{"scene_id": "site-req1"}' + b" " * 2000})
    # scene-a uses most of the pass's 2500 bytes; scene-b fits a pass of its own, not the rest of this one.
    assert site_index.advance(index_root, [root], now=time.time(), max_bytes=2500)[root.name] == "in_progress"
    assert site_index.advance(index_root, [root], now=time.time(), max_bytes=2500)[root.name] == "complete"
    row = site_index.lookup(index_root, [root], **SITE)[0]
    assert row["unscanned"] == [] and [item["name"] for item in row["owned"]] == ["scene-b"]


def test_an_entry_larger_than_a_whole_pass_is_named_unknown_and_the_sweep_still_finishes(roots):
    index_root, root = roots
    _staged(root, "scene-huge", {"c" * 64: b'{"scene_id": "site-req1"}' + b" " * 9000})
    _staged(root, "scene-small", {"d" * 64: b'{"scene_id": "site-other-0002"}'})
    site_index.advance(index_root, [root], now=time.time(), max_bytes=2500)
    report = site_index.advance(index_root, [root], now=time.time(), max_bytes=2500)
    assert report[root.name] == "complete"
    record = json.loads((index_root / (root.name + ".json")).read_text())
    assert record["entries"]["scene-huge"]["reason"] == "entry_larger_than_pass_budget"
    row = site_index.lookup(index_root, [root], **SITE)[0]
    assert row["status"] == "unknown" and row["unscanned"] == ["scene-huge"]
    assert site_index.blocking([row])[0]["holder"] == "pipeline_root_not_indexed"


def test_a_pending_entry_whose_read_runs_out_of_the_pass_stays_queued_and_is_read_by_the_next_pass(roots):
    """A deletion's changed entry, queued for a read, must not be dropped from the queue when a pass runs out of bytes."""
    index_root, root = roots
    _staged(root, "scene-a", {"a" * 64: b'{"scene_id": "site-other-0002"}' + b" " * 2000})
    _staged(root, "scene-b", {"b" * 64: b'{"scene_id": "site-req1"}' + b" " * 2000})
    site_index.advance(index_root, [root], now=time.time(), max_bytes=10000)
    path = index_root / (root.name + ".json")
    index = json.loads(path.read_text())
    index["pending"] = ["scene-a", "scene-b"]
    path.write_text(json.dumps(index))
    assert site_index.advance(index_root, [root], now=time.time(), max_bytes=2500)[root.name] == "in_progress"
    assert json.loads(path.read_text())["pending"] == ["scene-b"]  # scene-a read; scene-b still queued, not dropped
    assert site_index.advance(index_root, [root], now=time.time(), max_bytes=2500)[root.name] == "swept"
    assert json.loads(path.read_text())["pending"] == []
    row = site_index.lookup(index_root, [root], **SITE)[0]
    assert row["unscanned"] == [] and [item["name"] for item in row["owned"]] == ["scene-b"]


def test_a_read_cut_short_by_the_pass_is_retried_and_only_a_whole_passes_entry_is_named_larger(monkeypatch):
    """The rule for an entry whose read ran out: retried when the pass ended it (bytes or time), named when it
    used a whole pass's bytes by itself."""
    budget = site_index._Budget(10, 2500, time.monotonic() + 600)
    spent = {"reason": "scan_budget_spent", "tokens": []}
    budget.bytes = 400  # earlier entries of this pass used 2100 bytes
    assert site_index._retry_next_pass(spent, 400, budget) is True           # its pass had bytes before it
    budget.bytes = 0
    assert site_index._retry_next_pass(spent, 2500, budget) is False          # nothing before it: it alone used the whole pass
    assert site_index._relabel(spent)["reason"] == "entry_larger_than_pass_budget"
    late = site_index._Budget(10, 2500, time.monotonic() - 1)                 # the pass's time is spent
    assert site_index._retry_next_pass(spent, 2500, late) is True
    assert site_index._retry_next_pass({"reason": None}, 2500, budget) is False


