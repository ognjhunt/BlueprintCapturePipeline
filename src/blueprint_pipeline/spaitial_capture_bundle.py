"""Turn a video into a SpAItial Proxima-1 capture ZIP.

Layout written (stored entries, sorted, fixed timestamps):

    cameras/orientation.json
    cameras/per_frame_intrinsics.json
    images/Image_000001.jpg ...

Frames are stored upright (ffmpeg autorotation), so there is no EXIF
Orientation tag and ``orientation.json`` says ``identity``. No camera poses are
written. Nothing here talks to the network.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import subprocess
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from PIL import ExifTags, Image, ImageChops, ImageStat

MAX_LONG_EDGE_PX = 1920
MIN_SHORT_EDGE_PX = 360
DEFAULT_FOCAL_35MM_MM = 26.0
FULL_FRAME_DIAGONAL_MM = 43.2666
FOCAL_PX_RANGE = (100.0, 10000.0)
STILL_FRAME_MEAN_DIFF = 1.0  # of 255, on a 32 px greyscale thumbnail
_THUMB_SIZE = (32, 32)
_ZIP_DATE = (1980, 1, 1, 0, 0, 0)
_TOOL_TIMEOUT_S = 3600

_FOCAL_TAG_RE = re.compile(r"(focal.?length.*35|35.*focal|focallengthin35mm)", re.IGNORECASE)


class BundleError(Exception):
    def __init__(self, code: str, message: str = "") -> None:
        super().__init__(f"{code}: {message}" if message else code)
        self.code = code
        self.message = message


def _run(cmd: list[str]) -> subprocess.CompletedProcess[bytes]:
    try:
        return subprocess.run(
            cmd, capture_output=True, timeout=_TOOL_TIMEOUT_S, check=False
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise BundleError("video_unreadable", type(exc).__name__) from None


def _as_float(value: Any) -> float | None:
    try:
        result = float(str(value).split()[0])
    except (TypeError, ValueError, IndexError):
        return None
    return result if math.isfinite(result) else None


def _probe(video: Path) -> dict[str, Any]:
    proc = _run(
        [
            "ffprobe", "-v", "error", "-print_format", "json",
            "-show_streams", "-show_format", str(video),
        ]
    )
    if proc.returncode != 0:
        raise BundleError("video_unreadable", "ffprobe failed")
    try:
        data = json.loads(proc.stdout.decode("utf-8", "replace"))
    except ValueError:
        raise BundleError("video_unreadable", "ffprobe output") from None
    streams = [
        s for s in data.get("streams", [])
        if s.get("codec_type") == "video"
        and not (s.get("disposition") or {}).get("attached_pic")
    ]
    if not streams:
        raise BundleError("video_unreadable", "no video stream")
    stream = streams[0]
    fmt = data.get("format") or {}
    width = int(stream.get("width") or 0)
    height = int(stream.get("height") or 0)
    if width < 1 or height < 1:
        raise BundleError("video_unreadable", "no frame size")

    rotation = 0.0
    for side in stream.get("side_data_list") or []:
        value = _as_float(side.get("rotation"))
        if value is not None:
            rotation = value
    tag_rotate = _as_float((stream.get("tags") or {}).get("rotate"))
    if rotation == 0.0 and tag_rotate is not None:
        rotation = tag_rotate
    if round(abs(rotation)) % 180 == 90:
        width, height = height, width

    duration = _as_float(fmt.get("duration"))
    if duration is None or duration <= 0:
        duration = _as_float(stream.get("duration"))
    if duration is None or duration <= 0:
        raise BundleError("video_unreadable", "no duration")

    tags: dict[str, Any] = {}
    tags.update(fmt.get("tags") or {})
    tags.update(stream.get("tags") or {})
    focal = None
    for key, value in tags.items():
        if _FOCAL_TAG_RE.search(str(key)):
            candidate = _as_float(value)
            if candidate is not None and 5.0 <= candidate <= 400.0:
                focal = candidate
                break
    created = _parse_time(tags.get("creation_time"))
    return {
        "width": width,
        "height": height,
        "duration": duration,
        "focal_35mm": focal,
        "creation_time": created,
    }


def _parse_time(value: Any) -> datetime | None:
    if not value:
        return None
    text = str(value).strip().replace("Z", "+00:00")
    try:
        parsed = datetime.fromisoformat(text)
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _thumb(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return im.convert("L").resize(_THUMB_SIZE, Image.BILINEAR)


def _mean_diff(a: Image.Image, b: Image.Image) -> float:
    return float(ImageStat.Stat(ImageChops.difference(a, b)).mean[0])


def _exif_segment(moment: datetime) -> bytes:
    """An APP1 segment with the three timestamp tags and no Orientation."""
    exif = Image.Exif()
    ifd = exif.get_ifd(ExifTags.IFD.Exif)
    ifd[ExifTags.Base.DateTimeOriginal] = moment.strftime("%Y:%m:%d %H:%M:%S")
    ifd[ExifTags.Base.SubsecTimeOriginal] = f"{moment.microsecond // 1000:03d}"
    ifd[ExifTags.Base.OffsetTimeOriginal] = "+00:00"
    payload = exif.tobytes()
    if not payload.startswith(b"Exif\x00\x00"):
        payload = b"Exif\x00\x00" + payload
    return b"\xff\xe1" + (len(payload) + 2).to_bytes(2, "big") + payload


def _with_exif(jpeg: bytes, moment: datetime) -> bytes:
    if jpeg[:2] != b"\xff\xd8":
        raise BundleError("video_unreadable", "frame is not a JPEG")
    return jpeg[:2] + _exif_segment(moment) + jpeg[2:]


def build_capture_bundle(
    video: Path,
    out_zip: Path,
    *,
    workdir: Path,
    max_frames: int = 1500,
    frames_per_second: float = 4.0,
    start_time: datetime | None = None,
) -> dict[str, Any]:
    video, out_zip, workdir = Path(video), Path(out_zip), Path(workdir)
    if max_frames < 2 or frames_per_second <= 0:
        raise BundleError("invalid_bundle_options")
    if not video.is_file():
        raise BundleError("video_unreadable", "missing file")

    info = _probe(video)
    if min(info["width"], info["height"]) < MIN_SHORT_EDGE_PX:
        raise BundleError("video_resolution_too_low")
    duration: float = info["duration"]

    wanted = max(2, min(max_frames, math.ceil(duration * frames_per_second)))
    rate = wanted / duration

    raw_dir = workdir / "raw_frames"
    if raw_dir.exists():
        shutil.rmtree(raw_dir)
    raw_dir.mkdir(parents=True)
    scale = (
        f"scale=w='min({MAX_LONG_EDGE_PX},iw)':h='min({MAX_LONG_EDGE_PX},ih)'"
        ":force_original_aspect_ratio=decrease:force_divisible_by=2"
    )
    proc = _run(
        [
            "ffmpeg", "-v", "error", "-nostdin", "-i", str(video), "-an",
            "-vf", f"fps={rate!r},{scale}",
            "-frames:v", str(wanted), "-q:v", "2",
            str(raw_dir / "f_%06d.jpg"),
        ]
    )
    raw = sorted(raw_dir.glob("f_*.jpg"))
    if proc.returncode != 0 or len(raw) < 2:
        raise BundleError("video_unreadable", "no frames decoded")

    with Image.open(raw[0]) as first:
        width, height = first.size
    if max(width, height) > MAX_LONG_EDGE_PX:
        raise BundleError("video_unreadable", "frame larger than limit")
    if min(width, height) < MIN_SHORT_EDGE_PX:
        raise BundleError("video_resolution_too_low")

    # Offsets of the sampled frames in seconds, evenly spread over the video.
    offsets = [min(duration, (i + 0.5) / rate) for i in range(len(raw))]

    kept: list[int] = []
    last_thumb: Image.Image | None = None
    for index, path in enumerate(raw):
        thumb = _thumb(path)
        if last_thumb is None or _mean_diff(last_thumb, thumb) >= STILL_FRAME_MEAN_DIFF:
            kept.append(index)
            last_thumb = thumb
    if len(kept) < 2:
        # Camera never moved: keep the first and the last frame.
        kept = [0, len(raw) - 1]
    skipped = len(raw) - len(kept)

    base = start_time or info["creation_time"] or datetime.now(timezone.utc)
    if base.tzinfo is None:
        base = base.replace(tzinfo=timezone.utc)
    base = base.astimezone(timezone.utc)
    base_ms = int(base.timestamp() * 1000)
    stamps: list[datetime] = []
    previous_ms = -1
    for index in kept:
        ms = base_ms + round(offsets[index] * 1000)
        ms = max(ms, previous_ms + 1)
        previous_ms = ms
        stamps.append(
            datetime(1970, 1, 1, tzinfo=timezone.utc) + timedelta(milliseconds=ms)
        )

    focal = info["focal_35mm"]
    estimated = focal is None
    f35 = float(DEFAULT_FOCAL_35MM_MM if estimated else focal)
    diagonal = math.hypot(width, height)
    focal_px = f35 * diagonal / FULL_FRAME_DIAGONAL_MM
    focal_px = min(max(focal_px, FOCAL_PX_RANGE[0]), FOCAL_PX_RANGE[1])
    count = len(kept)
    intrinsics = {
        "frame_count": count,
        "width_px": width,
        "height_px": height,
        "fx_px": [round(focal_px, 3)] * count,
        "fy_px": [round(focal_px, 3)] * count,
        "cx_px": [width / 2] * count,
        "cy_px": [height / 2] * count,
    }

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = out_zip.with_name(out_zip.name + ".part")
    try:
        with zipfile.ZipFile(tmp_zip, "w", zipfile.ZIP_STORED) as archive:
            _write_entry(
                archive, "cameras/orientation.json",
                json.dumps({"orientation": "identity"}).encode(),
            )
            _write_entry(
                archive, "cameras/per_frame_intrinsics.json",
                json.dumps(intrinsics, indent=2).encode(),
            )
            for number, (index, moment) in enumerate(zip(kept, stamps), start=1):
                _write_entry(
                    archive,
                    f"images/Image_{number:06d}.jpg",
                    _with_exif(raw[index].read_bytes(), moment),
                )
        tmp_zip.replace(out_zip)
    except BaseException:
        tmp_zip.unlink(missing_ok=True)
        raise
    finally:
        shutil.rmtree(raw_dir, ignore_errors=True)

    digest = hashlib.sha256()
    with out_zip.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)

    return {
        "frame_count": count,
        "width_px": width,
        "height_px": height,
        "duration_seconds": round(duration, 3),
        "intrinsics_source": "estimated" if estimated else "video_metadata",
        "focal_length_35mm_equivalent": f35,
        "still_frames_skipped": skipped,
        "zip_bytes": out_zip.stat().st_size,
        "zip_sha256": f"sha256:{digest.hexdigest()}",
        "flags": ["intrinsics_estimated"] if estimated else [],
    }


def _write_entry(archive: zipfile.ZipFile, name: str, data: bytes) -> None:
    info = zipfile.ZipInfo(name, date_time=_ZIP_DATE)
    info.compress_type = zipfile.ZIP_STORED
    info.external_attr = 0o644 << 16
    info.create_system = 3
    archive.writestr(info, data)
