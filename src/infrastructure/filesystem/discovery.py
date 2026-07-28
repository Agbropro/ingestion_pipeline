"""Safe streaming image discovery."""

from __future__ import annotations

import hashlib
import logging
import os
import time
from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from itertools import islice
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from ...domain.errors import PathError
from ...domain.models import DataItem
from ...domain.states import TaskType
from ..config.models import SourceConfig

LOGGER = logging.getLogger("DISCOVERY")


class ImageDiscovery:
    """Discover and validate source images."""

    def __init__(
        self,
        config: SourceConfig,
        task: TaskType,
        workers: int = 1,
        log_interval: int = 500,
        known_paths: Callable[[], set[Path]] | None = None,
    ) -> None:
        self._config = config
        self._task = task
        self._workers = workers
        self._log_interval = log_interval
        self._known_paths = known_paths or set

    def scan_files(self) -> Iterator[DataItem]:
        """Yield unique validated images without retaining the collection."""

        root = self._config.root_path.resolve()
        if not root.is_dir():
            raise PathError(f"Source root is not a directory: {root}")
        known = self._known_paths()
        started = time.perf_counter()
        examined = 0
        valid = 0
        invalid = 0
        duplicates = 0
        next_log = self._log_interval
        hashes: set[str] = set()
        LOGGER.info(
            "Scanning %s with %d child paths, %d workers, and %d registered paths",
            root,
            len(self._config.child_paths),
            self._workers,
            len(known),
        )
        load_item = partial(self._load_item, root=root)
        with ThreadPoolExecutor(
            max_workers=self._workers,
            thread_name_prefix="discovery",
        ) as executor:
            paths = self._scan_paths(root, known)
            while batch := list(islice(paths, self._workers * 4)):
                for item in executor.map(load_item, batch):
                    examined += 1
                    if item is None:
                        invalid += 1
                    elif item.file_hash in hashes:
                        duplicates += 1
                    else:
                        hashes.add(item.file_hash)
                        valid += 1
                        yield item
                    if examined >= next_log:
                        self._log_progress(
                            examined,
                            valid,
                            invalid,
                            duplicates,
                            started,
                        )
                        next_log += self._log_interval
        self._log_progress(examined, valid, invalid, duplicates, started, True)

    def _scan_paths(self, root: Path, known: set[Path]) -> Iterator[Path]:
        """Yield unregistered supported image paths."""

        for child in self._config.child_paths:
            base = (root / child).resolve()
            self._check_child(base, root)
            if not base.is_dir():
                raise PathError(f"Source child is not a directory: {base}")
            LOGGER.info("Scanning source child %s", base)
            for path in self._walk_files(base):
                if not self._is_image(path, root):
                    continue
                resolved = path.resolve()
                if resolved not in known:
                    yield resolved

    def _walk_files(self, base: Path) -> Iterator[Path]:
        """Walk source files without materializing the complete tree."""

        if not self._config.recursive:
            yield from sorted(base.iterdir())
            return
        for current, directories, files in os.walk(
            base,
            followlinks=self._config.follow_symlinks,
            onerror=self._walk_error,
        ):
            directories.sort()
            files.sort()
            if not self._config.follow_symlinks:
                directories[:] = [
                    name
                    for name in directories
                    if not (Path(current) / name).is_symlink()
                ]
            for name in files:
                yield Path(current) / name

    def _load_item(self, path: Path, root: Path) -> DataItem | None:
        """Validate and describe one source image."""

        try:
            file_hash = self._hash_file(path)
            with Image.open(path) as image:
                width, height = image.size
                image.verify()
        except (OSError, UnidentifiedImageError):
            return None
        return DataItem(
            source_path=path,
            relative_path=path.relative_to(root),
            file_hash=file_hash,
            width=width,
            height=height,
            task=self._task,
        )

    @staticmethod
    def _log_progress(
        examined: int,
        valid: int,
        invalid: int,
        duplicates: int,
        started: float,
        finished: bool = False,
    ) -> None:
        """Log bounded discovery progress."""

        elapsed = max(time.perf_counter() - started, 0.001)
        message = (
            "Discovery %s: examined=%d valid=%d invalid=%d duplicates=%d "
            "rate=%.1f images/s elapsed=%.1fs"
        )
        LOGGER.info(
            message,
            "finished" if finished else "progress",
            examined,
            valid,
            invalid,
            duplicates,
            examined / elapsed,
            elapsed,
        )

    @staticmethod
    def _walk_error(error: OSError) -> None:
        """Log an unreadable source directory."""

        LOGGER.warning("Unable to scan source directory: %s", error)

    def _is_image(self, path: Path, root: Path) -> bool:
        """Check extension, exclusion, and symlink policy."""

        if not path.is_file() or path.suffix.lower() not in self._config.extensions:
            return False
        if path.is_symlink() and not self._config.follow_symlinks:
            return False
        resolved = path.resolve()
        if not resolved.is_relative_to(root):
            return False
        relative = resolved.relative_to(root)
        return not any(
            relative == excluded or excluded in relative.parents
            for excluded in self._config.exclude_paths
        )

    def _check_child(self, child: Path, root: Path) -> None:
        """Require child paths to stay inside the source root."""

        if not child.is_relative_to(root):
            raise PathError(f"Source child escapes root: {child}")

    @staticmethod
    def _hash_file(path: Path) -> str:
        """Hash one file in bounded chunks."""

        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
