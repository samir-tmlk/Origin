"""Print a JSON report for a montage and the local corpus, interpreted by Gemini if GEMINI_API_KEY is set."""

import argparse
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

from . import decompile, gemini_roles

VIDEO_SUFFIXES = {
    ".avi",
    ".flv",
    ".m4v",
    ".mkv",
    ".mov",
    ".mp4",
    ".mpeg",
    ".mpg",
    ".ogg",
    ".ogv",
    ".ts",
    ".webm",
    ".wmv",
}


def local_sources(folder: Path) -> dict[str, Path]:
    """Use corpus file stems as source IDs, as in the corpus downloader."""
    # A missing optional corpus is empty. A broken link to a configured corpus
    # must surface the filesystem error instead of reporting a successful search.
    if not folder.exists() and not folder.is_symlink():
        return {}
    sources = {}
    for path in sorted(folder.iterdir()):
        if path.suffix.lower() not in VIDEO_SUFFIXES or path.is_dir():
            continue
        if not path.is_file():
            raise ValueError(f"unavailable corpus file: {path}")
        if path.stem in sources:
            raise ValueError(f"duplicate source ID {path.stem!r} in {folder}")
        sources[path.stem] = path
    return sources


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(required=True)
    command = commands.add_parser("decompile", help="search $ORIGIN_DATA_DIR/corpus (default data/corpus)")
    command.add_argument("montage", type=Path)
    args = parser.parse_args()
    folder = Path(os.environ.get("ORIGIN_DATA_DIR") or "data") / "corpus"
    try:
        report = decompile(args.montage, local_sources(folder), **gemini_roles())
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, sqlite3.Error) as error:
        print(f"decompile failed: {error}", file=sys.stderr)
        return 1
    print(report.model_dump_json())
    return 0


if __name__ == "__main__":
    sys.exit(main())
