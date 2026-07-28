"""Safe streaming image discovery."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from ...domain.errors import PathError
from ...domain.models import DataItem
from ...domain.states import TaskType
from ..config.models import SourceConfig


class ImageDiscovery:
    """Discover and validate source images."""

    def __init__(self, config: SourceConfig, task: TaskType) -> None:
        self._config = config
        self._task = task

    def scan_files(self) -> Iterator[DataItem]:
        """Yield unique validated images without retaining the collection."""

        root = self._config.root_path.resolve()
        if not root.is_dir():
            raise PathError(f"Source root is not a directory: {root}")
        hashes: set[str] = set()
        for child in self._config.child_paths:
            base = (root / child).resolve()
            self._check_child(base, root)
            if not base.is_dir():
                raise PathError(f"Source child is not a directory: {base}")
            yield from self._scan_child(base, root, hashes)

    def _scan_child(
        self,
        base: Path,
        root: Path,
        hashes: set[str],
    ) -> Iterator[DataItem]:
        """Scan one configured child path."""

        pattern = "**/*" if self._config.recursive else "*"
        for path in sorted(base.glob(pattern)):
            if not self._is_image(path, root):
                continue
            file_hash = self._hash_file(path)
            if file_hash in hashes:
                continue
            hashes.add(file_hash)
            try:
                with Image.open(path) as image:
                    width, height = image.size
                    image.verify()
            except (OSError, UnidentifiedImageError):
                continue
            yield DataItem(
                source_path=path.resolve(),
                relative_path=path.resolve().relative_to(root),
                file_hash=file_hash,
                width=width,
                height=height,
                task=self._task,
            )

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
