from __future__ import annotations

import io
import json
import math
import re
import shutil
import subprocess
import zipfile
from datetime import datetime, timezone
from itertools import pairwise
from pathlib import Path

import pytest
from PIL import ExifTags, Image

from blueprint_pipeline.spaitial_capture_bundle import BundleError, build_capture_bundle

pytestmark = pytest.mark.skipif(
    shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None,
    reason="ffmpeg/ffprobe not installed",
)

START = datetime(2026, 12, 1, 10, 0, 0, tzinfo=timezone.utc)


def _ffmpeg(*args: str) -> None:
    subprocess.run(
        ["ffmpeg", "-v", "error", "-nostdin", "-y", *args], check=True, capture_output=True
    )


def _testsrc(path: Path, size: str = "640x360", seconds: int = 3, *extra: str) -> Path:
    _ffmpeg(
        "-f", "lavfi", "-i", f"testsrc=size={size}:rate=25:duration={seconds}",
        "-pix_fmt", "yuv420p", *extra, str(path),
    )
    return path


def _build(video: Path, tmp_path: Path, **kwargs):
    out = tmp_path / "bundle.zip"
    facts = build_capture_bundle(video, out, workdir=tmp_path / "work", start_time=START, **kwargs)
    return facts, out


def _exif_times(data: bytes) -> tuple[str, str, str]:
    head = data[: 64 * 1024]
    assert b"Exif\x00\x00" in head
    with Image.open(io.BytesIO(data)) as im:
        exif = im.getexif()
        assert exif.get(ExifTags.Base.Orientation) in (None, 1)
        ifd = exif.get_ifd(ExifTags.IFD.Exif)
    return (
        ifd[ExifTags.Base.DateTimeOriginal],
        ifd[ExifTags.Base.SubsecTimeOriginal],
        ifd[ExifTags.Base.OffsetTimeOriginal],
    )


def _moment(times: tuple[str, str, str]) -> datetime:
    base = datetime.strptime(times[0] + "+0000", "%Y:%m:%d %H:%M:%S%z")
    return base.replace(microsecond=int(times[1]) * 1000)


def test_landscape_bundle_layout_and_exif(tmp_path: Path) -> None:
    video = _testsrc(tmp_path / "land.mp4", "1280x720", 3)
    facts, out = _build(video, tmp_path)

    assert facts["frame_count"] == 12  # ceil(3 s * 4 fps)
    assert (facts["width_px"], facts["height_px"]) == (1280, 720)
    assert facts["intrinsics_source"] == "estimated"
    assert facts["flags"] == ["intrinsics_estimated"]
    assert facts["focal_length_35mm_equivalent"] == 26.0
    assert re.fullmatch(r"sha256:[0-9a-f]{64}", facts["zip_sha256"])
    assert facts["zip_bytes"] == out.stat().st_size

    with zipfile.ZipFile(out) as archive:
        names = archive.namelist()
        assert names == sorted(names)
        assert all(i.compress_type == zipfile.ZIP_STORED for i in archive.infolist())
        assert all(i.date_time == (1980, 1, 1, 0, 0, 0) for i in archive.infolist())
        images = [n for n in names if n.startswith("images/")]
        count = facts["frame_count"]
        assert images == [f"images/Image_{i:06d}.jpg" for i in range(1, count + 1)]
        assert "cameras/camera_trajectory.json" not in names
        assert json.loads(archive.read("cameras/orientation.json")) == {"orientation": "identity"}

        moments = []
        for name in images:
            data = archive.read(name)
            with Image.open(io.BytesIO(data)) as im:
                assert max(im.size) <= 1920 and min(im.size) >= 360
                assert im.size == (1280, 720)
            times = _exif_times(data)
            assert times[2] == "+00:00" and re.fullmatch(r"\d{3}", times[1])
            moments.append(_moment(times))
        assert all(b > a for a, b in pairwise(moments))
        assert moments[0] >= START

        intr = json.loads(archive.read("cameras/per_frame_intrinsics.json"))
    assert intr["frame_count"] == count
    assert (intr["width_px"], intr["height_px"]) == (1280, 720)
    expected = 26.0 * math.hypot(1280, 720) / 43.2666
    for key in ("fx_px", "fy_px", "cx_px", "cy_px"):
        assert len(intr[key]) == count
    assert all(abs(v - expected) < 0.01 for v in intr["fx_px"] + intr["fy_px"])
    assert all(100 <= v <= 10000 for v in intr["fx_px"] + intr["fy_px"])
    assert all(0 < v < 1280 for v in intr["cx_px"])
    assert all(0 < v < 720 for v in intr["cy_px"])


def test_is_deterministic(tmp_path: Path) -> None:
    video = _testsrc(tmp_path / "v.mp4")
    first, _ = _build(video, tmp_path)
    second, _ = _build(video, tmp_path)
    assert first["zip_sha256"] == second["zip_sha256"]


def test_large_video_is_scaled_down(tmp_path: Path) -> None:
    video = _testsrc(tmp_path / "big.mp4", "2560x1440", 1)
    facts, _ = _build(video, tmp_path)
    assert (facts["width_px"], facts["height_px"]) == (1920, 1080)


def test_portrait_rotation_metadata_gives_upright_frames(tmp_path: Path) -> None:
    src = _testsrc(tmp_path / "src.mp4", "640x360", 2)
    rotated = tmp_path / "rot.mp4"
    try:
        _ffmpeg("-display_rotation", "90", "-i", str(src), "-c", "copy", str(rotated))
    except subprocess.CalledProcessError:
        pytest.skip("ffmpeg cannot write display rotation")
    facts, out = _build(rotated, tmp_path)
    assert (facts["width_px"], facts["height_px"]) == (360, 640)
    with zipfile.ZipFile(out) as archive:
        with Image.open(io.BytesIO(archive.read("images/Image_000001.jpg"))) as im:
            assert im.size == (360, 640)
        intr = json.loads(archive.read("cameras/per_frame_intrinsics.json"))
    assert (intr["width_px"], intr["height_px"]) == (360, 640)


def test_max_frames_caps_count(tmp_path: Path) -> None:
    video = _testsrc(tmp_path / "v.mp4", "640x360", 5)
    facts, _ = _build(video, tmp_path, max_frames=7)
    assert facts["frame_count"] <= 7
    assert facts["frame_count"] >= 6


def test_static_video_collapses_to_two_frames(tmp_path: Path) -> None:
    still = tmp_path / "still.png"
    Image.new("RGB", (640, 360), (40, 90, 160)).save(still)
    video = tmp_path / "static.mp4"
    _ffmpeg(
        "-loop", "1", "-i", str(still), "-t", "3", "-r", "25",
        "-pix_fmt", "yuv420p", str(video),
    )
    facts, out = _build(video, tmp_path)
    assert facts["frame_count"] == 2
    assert facts["still_frames_skipped"] >= 8
    with zipfile.ZipFile(out) as archive:
        assert [n for n in archive.namelist() if n.startswith("images/")] == [
            "images/Image_000001.jpg",
            "images/Image_000002.jpg",
        ]
        first = _moment(_exif_times(archive.read("images/Image_000001.jpg")))
        second = _moment(_exif_times(archive.read("images/Image_000002.jpg")))
    assert second > first


def test_timestamps_stay_strictly_increasing_with_dense_sampling(tmp_path: Path) -> None:
    video = _testsrc(tmp_path / "v.mp4", "640x360", 2)
    # 2000 fps asks for far more frames than exist; offsets collide at 1 ms.
    facts, out = _build(video, tmp_path, frames_per_second=2000.0, max_frames=60)
    with zipfile.ZipFile(out) as archive:
        moments = [
            _moment(_exif_times(archive.read(f"images/Image_{i:06d}.jpg")))
            for i in range(1, facts["frame_count"] + 1)
        ]
    assert all(b > a for a, b in pairwise(moments))


def test_focal_length_tag_is_used(tmp_path: Path) -> None:
    video = tmp_path / "tagged.mov"
    _testsrc(
        video, "640x360", 2,
        "-movflags", "use_metadata_tags",
        "-metadata", "com.apple.quicktime.camera.focal_length.35mm_equivalent=24",
    )
    facts, _ = _build(video, tmp_path)
    if facts["intrinsics_source"] == "estimated":
        pytest.skip("this ffmpeg does not write QuickTime metadata keys")
    assert facts["focal_length_35mm_equivalent"] == 24.0
    assert facts["flags"] == []


def test_low_resolution_is_refused(tmp_path: Path) -> None:
    video = _testsrc(tmp_path / "small.mp4", "320x180", 1)
    with pytest.raises(BundleError) as err:
        _build(video, tmp_path)
    assert err.value.code == "video_resolution_too_low"


def test_unreadable_video_is_refused(tmp_path: Path) -> None:
    junk = tmp_path / "junk.mp4"
    junk.write_bytes(b"not a video at all")
    with pytest.raises(BundleError) as err:
        _build(junk, tmp_path)
    assert err.value.code == "video_unreadable"
    with pytest.raises(BundleError) as err:
        _build(tmp_path / "missing.mp4", tmp_path)
    assert err.value.code == "video_unreadable"
