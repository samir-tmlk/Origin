"""Fetches media and, at the end, removes what the fetches left behind.

A connector returns only a path. Downloads are left directly in the temporary folder for the caller to remove
(`origin.discovery`), but the contract does not promise that a path may be deleted. So a file is taken for a
download only if it was not in that folder before the fetch. In doubt it is kept.
"""

import logging
import os
import tempfile
from pathlib import Path

from origin.contracts import Source, ports

from .budget import BudgetSpent, Meter

logger = logging.getLogger(__name__)


def _present(folder: Path) -> set[int] | None:
    """The files in a folder, by inode: a name can be spelled in more than one way."""
    try:
        with os.scandir(folder) as entries:
            return {entry.inode() for entry in entries}
    except OSError:
        return None


class Downloads:
    def __init__(self, meter: Meter) -> None:
        self._meter = meter
        self._ours: list[tuple[Path, int]] = []

    def fetch(self, connector: ports.Connector, source: Source) -> tuple[Path, int] | None:
        """The file and its size. Raises if the connector does, or if it returns something other than a file."""
        folder = Path(tempfile.gettempdir()).resolve()
        before = _present(folder)
        if reason := self._meter.out_of_time():
            raise BudgetSpent(reason)
        path = connector.fetch(source)
        if path is None:
            return None
        path = Path(path)
        if not path.is_file():
            raise ValueError("the connector did not return a file")
        inode = path.lstat().st_ino
        if before is not None and inode not in before and path.parent.resolve() == folder:
            self._ours.append((path, inode))
        return path, path.stat().st_size

    def remove(self) -> None:
        """Never raises: a file that cannot be removed must not cost the report."""
        for path, inode in self._ours:
            try:
                if path.lstat().st_ino == inode:
                    path.unlink()
            except FileNotFoundError:
                pass
            except OSError:
                logger.warning("could not delete downloaded file %s", path, exc_info=True)
        self._ours.clear()
