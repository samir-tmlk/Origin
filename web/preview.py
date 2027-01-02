"""Render silent illustrations of fixture timing. These are never used as evidence."""

import json
import math
import subprocess
from pathlib import Path

from PIL import Image, ImageDraw

timeline = json.loads(Path("app/fixture.json").read_text())["report"]["timeline"]
fps = 15


def frame(second, gap=False):
    image = Image.new("RGB", (640, 360), "#fbb293" if gap else "#b1a7ec")
    pen = ImageDraw.Draw(image)
    x = int(320 + 170 * math.sin(second / 4))
    pen.ellipse((x - 55, 53, x + 55, 163), "#fff3c4")
    colors = ("#d26867", "#983e66", "#552c57") if gap else ("#8878d8", "#5641ad", "#291e60")
    for layer, color in enumerate(colors):
        points = [(0, 360)]
        for pixel in range(0, 645, 4):
            t = (pixel + second * (layer + 1) * 31) / 75
            y = 172 + layer * 60 + 28 * math.sin(t) + 10 * math.cos(2.3 * t + layer)
            points.append((pixel, round(y)))
        pen.polygon([*points, (640, 360)], fill=color)
    pen.text((20, 320), "FIXTURE  /  SYNTHETIC PREVIEW", font_size=16)
    return image.tobytes()


def render(name, duration, get_frame):
    args = ["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", "640x360"]
    args += ["-r", str(fps), "-i", "-", "-pix_fmt", "yuv420p", "-movflags", "+faststart"]
    with subprocess.Popen([*args, f"public/{name}.mp4"], stdin=subprocess.PIPE) as encoder:
        for index in range(math.ceil(duration * fps)):
            encoder.stdin.write(get_frame(index / fps))
    if encoder.returncode:
        raise RuntimeError("Failed to render fixture")


def montage(second):
    block = next(b for b in timeline["blocks"] if second < b["query"]["end"])
    ref = block["reference"]
    if not ref:
        return frame(second, gap=True)
    query = block["query"]
    fraction = (second - query["start"]) / (query["end"] - query["start"])
    return frame(ref["start"] + fraction * (ref["end"] - ref["start"]))


for source in json.loads(Path("app/fixture.json").read_text())["report"]["sources"]:
    end = max(b["reference"]["end"] for b in timeline["blocks"] if b["source_id"] == source["id"])
    render(source["asset_id"], end, frame)
render(timeline["submission_asset_id"], timeline["duration"], montage)
