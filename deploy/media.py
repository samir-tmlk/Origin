"""python -m deploy.media DIR: put the demo's corpus videos and a manifest of exactly those into DIR.

Downloads what is missing from $ORIGIN_DATA_DIR/corpus (default data/corpus) and checks every checksum.
Fails unless every video is there and openly licensed.
"""

import shutil
import sys
from pathlib import Path

from corpus import fetch
from demo.server import FETCHED, demo_manifest
from origin.api._run import Corpus


def main(target: Path) -> int:
    manifest = demo_manifest(FETCHED, target / "manifest.json")
    entries = fetch.load_manifest(manifest)
    allowed = Corpus(target, manifest, open_only=True).listed
    if closed := [entry.id for entry in entries if entry.id not in allowed]:
        print(f"Not openly licensed, so not deployed: {', '.join(closed)}", file=sys.stderr)
        return 1
    if fetch.main(["--manifest", str(manifest)]):
        return 1
    for entry in entries:
        shutil.copyfile(fetch.corpus_dir() / entry.filename, target / entry.filename)
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(main(Path(sys.argv[1])))
