"""Print a JSON report for a montage, interpreted by Gemini if it is configured.

`decompile` searches the local corpus. `investigate` also sends leads to public archives.
"""

import argparse
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

from origin.contracts import ports

from . import Budget, decompile, investigate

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


def public_connectors() -> list[ports.Connector]:
    """The open archives, and YouTube if there is a key for it."""
    # Imported here because `decompile` must work without it.
    from origin.discovery import InternetArchiveConnector, WikimediaCommonsConnector, YouTubeConnector

    connectors = [WikimediaCommonsConnector(), InternetArchiveConnector()]
    if os.environ.get("YOUTUBE_API_KEY", "").strip():
        connectors.append(YouTubeConnector())
    else:
        print("YouTube is not searched: YOUTUBE_API_KEY is not set", file=sys.stderr)
    return connectors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("decompile", help="search $ORIGIN_DATA_DIR/corpus (default data/corpus)")
    command.add_argument("montage", type=Path)
    command = commands.add_parser("investigate", help="then search public archives for what is missing")
    command.add_argument("montage", type=Path)
    for name, limit in Budget.model_fields.items():
        option = f"--{name.replace('_', '-')}"
        command.add_argument(option, type=limit.annotation, default=limit.default, help="default %(default)s")
    args = parser.parse_args()
    folder = Path(os.environ.get("ORIGIN_DATA_DIR") or "data") / "corpus"
    try:
        sources = local_sources(folder)
        if args.command == "decompile":
            report = decompile(args.montage, sources)
        else:
            budget = Budget(**{name: getattr(args, name) for name in Budget.model_fields})
            report = investigate(args.montage, sources, connectors=public_connectors(), budget=budget)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, sqlite3.Error) as error:
        print(f"{args.command} failed: {error}", file=sys.stderr)
        return 1
    print(report.model_dump_json())
    return 0


if __name__ == "__main__":
    sys.exit(main())
