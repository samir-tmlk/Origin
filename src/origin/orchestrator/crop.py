"""Prepare the centre crop used by the montage generator for visual comparison."""

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from origin.contracts import Fingerprint, MediaAsset, ports

CROP = 0.8


def cropped_reference(
    asset: MediaAsset, media: ports.Media, printer: ports.Fingerprinter
) -> list[Fingerprint]:
    """Render a small, silent proxy of an ingested file on the original playback clock."""
    if min(asset.width or 0, asset.height or 0) < 4 or asset.duration < 1.0:
        return []
    with TemporaryDirectory(prefix="origin-crop-") as folder:
        proxy = Path(folder) / "centre.mkv"
        filters = (
            f"fps=4:start_time=0:round=up,crop=iw*{CROP}:ih*{CROP},"
            "scale=320:320:force_original_aspect_ratio=decrease:flags=area"
        )
        result = subprocess.run(
            [
                "ffmpeg",
                "-nostdin",
                "-v",
                "error",
                "-xerror",
                "-protocol_whitelist",
                "file",
                "-format_whitelist",
                "mov,matroska,avi,mpegts,mpeg,flv,ogg,asf",
                "-max_pixels",
                str(8192 * 4320),
                "-i",
                f"file:{asset.path}",
                "-map",
                "0:V:0",
                "-t",
                str(asset.duration),
                "-vf",
                filters,
                "-c:v",
                "ffv1",
                str(proxy),
            ],
            check=False,
            capture_output=True,
            timeout=1800,
        )
        if result.returncode or result.stderr:
            raise ValueError(f"crop failed: {result.stderr[-600:].decode(errors='replace')}")
        return printer.fingerprint(media.ingest(proxy))
