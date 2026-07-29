"""Immutable YOLO dataset exporter."""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import time
from collections import Counter
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from functools import partial
from pathlib import Path

import yaml  # type: ignore[import-untyped]

from ...domain.errors import ExportError
from ...domain.models import DataItem, Detection, ExportProgress
from ..config.models import ExportConfig, SplitConfig

SPLIT_NAMES = ("train", "val", "test")
LOGGER = logging.getLogger("EXPORT")


class YoloExporter:
    """Create immutable versioned YOLO exports."""

    def __init__(self, config: ExportConfig, split: SplitConfig) -> None:
        self._config = config
        self._split = split

    def export_data(
        self,
        items: Iterable[tuple[DataItem, tuple[Detection, ...]]],
        class_names: dict[int, str],
        progress: Callable[[ExportProgress], None] | None = None,
    ) -> tuple[Path, list[int], dict[int, str]]:
        """Export data and return its path, identifiers, and split assignments."""

        materialized = list(items)
        if not materialized:
            raise ExportError("No approved ground-truth labels are available")
        resolved_names = dict(class_names)
        for _, labels in materialized:
            for label in labels:
                resolved_names.setdefault(label.class_id, label.class_name)
        root = self._config.root_path
        root.mkdir(parents=True, exist_ok=True)
        version_number = self._next_version(root, self._config.name_prefix)
        version_name = f"{self._config.name_prefix}_v{version_number:03d}"
        target = root / version_name
        target.mkdir()
        self._create_dirs(target)
        split_map = self._plan_splits(materialized)
        counts: Counter[str] = Counter({name: 0 for name in SPLIT_NAMES})
        distribution: Counter[str] = Counter()
        identifiers: list[int] = []
        assignments: dict[int, str] = {}
        manifest = target / "manifest.jsonl"
        started = time.perf_counter()
        bytes_copied = 0
        completed = 0
        total = len(materialized)
        jobs = [
            (item, labels, split_map[self._group_key(item)])
            for item, labels in materialized
        ]
        LOGGER.info(
            "Starting export %s with %d items and %d copy workers",
            version_name,
            total,
            self._config.copy_workers,
        )
        if progress is not None:
            progress(
                ExportProgress(
                    completed=0,
                    total=total,
                    bytes_copied=0,
                    elapsed_seconds=0.0,
                    images_per_second=0.0,
                    bytes_per_second=0.0,
                    eta_seconds=0.0,
                )
            )
        try:
            with (
                manifest.open("w", encoding="utf-8") as stream,
                ThreadPoolExecutor(
                    max_workers=self._config.copy_workers,
                    thread_name_prefix="export-copy",
                ) as executor,
            ):
                write_job = partial(self._write_job, target)
                batch_size = self._config.copy_workers * 4
                for offset in range(0, total, batch_size):
                    batch = jobs[offset : offset + batch_size]
                    copied = executor.map(write_job, batch)
                    for (item, labels, split), byte_count in zip(
                        batch,
                        copied,
                        strict=True,
                    ):
                        bytes_copied += byte_count
                        completed += 1
                        counts[split] += 1
                        distribution.update(str(label.class_id) for label in labels)
                        if item.id is not None:
                            identifiers.append(item.id)
                            assignments[item.id] = split
                        entry = {
                            "item_id": item.id,
                            "source_path": str(item.source_path),
                            "relative_path": item.relative_path.as_posix(),
                            "file_hash": item.file_hash,
                            "split": split,
                            "label_count": len(labels),
                        }
                        stream.write(json.dumps(entry, sort_keys=True) + "\n")
                        if (
                            completed % self._config.progress_interval == 0
                            or completed == total
                        ):
                            state = self._log_progress(
                                completed,
                                total,
                                bytes_copied,
                                started,
                            )
                            if progress is not None:
                                progress(state)
            self._write_metadata(
                target,
                version_name,
                version_number,
                counts,
                distribution,
                resolved_names,
                len(materialized),
            )
        except Exception as exc:
            raise ExportError(f"Unable to create export {target}: {exc}") from exc
        LOGGER.info(
            "Finished export %s with %d items and %.1f MiB copied",
            version_name,
            completed,
            bytes_copied / 1024**2,
        )
        return target, identifiers, assignments

    def _write_job(
        self,
        target: Path,
        job: tuple[DataItem, tuple[Detection, ...], str],
    ) -> int:
        """Write one bounded export job."""

        item, labels, split = job
        return self._write_item(target, item, labels, split)

    def _create_dirs(self, target: Path) -> None:
        """Create the complete YOLO split layout."""

        for folder in ("images", "labels"):
            for split in SPLIT_NAMES:
                (target / folder / split).mkdir(parents=True)

    def _plan_splits(
        self,
        items: list[tuple[DataItem, tuple[Detection, ...]]],
    ) -> dict[str, str]:
        """Plan deterministic group-preserving split assignments."""

        groups: dict[str, list[DataItem]] = {}
        for item, _ in items:
            groups.setdefault(self._group_key(item), []).append(item)

        assignments: dict[str, str] = {}
        counts: Counter[str] = Counter({name: 0 for name in SPLIT_NAMES})
        pending: list[str] = []
        for group, members in groups.items():
            existing = {
                item.dataset_split for item in members if item.dataset_split is not None
            }
            if self._split.preserve_existing and existing:
                if len(existing) != 1 or not existing.issubset(SPLIT_NAMES):
                    raise ExportError(f"Conflicting persisted split for group {group}")
                split = existing.pop()
                assignments[group] = split
                counts[split] += len(members)
                continue
            pending.append(group)

        pending.sort(key=self._group_order)
        active = [name for name, ratio in self._split_ratios().items() if ratio > 0.0]
        missing = [name for name in active if counts[name] == 0]
        for split in missing:
            if not pending:
                break
            group = pending.pop(0)
            assignments[group] = split
            counts[split] += len(groups[group])

        total = sum(len(members) for members in groups.values())
        ratios = self._split_ratios()
        for group in pending:
            split = max(
                active,
                key=lambda name: (
                    ratios[name] * total - counts[name],
                    -active.index(name),
                ),
            )
            assignments[group] = split
            counts[split] += len(groups[group])
        return assignments

    def _group_key(self, item: DataItem) -> str:
        """Return the stable split group for an item."""

        if self._split.strategy == "hash":
            return item.file_hash
        group = item.relative_path.parent.as_posix()
        return item.file_hash if group == "." else group

    def _group_order(self, group: str) -> tuple[str, str]:
        """Return a seeded stable group ordering key."""

        value = f"{self._split.seed}:{group}".encode()
        return hashlib.sha256(value).hexdigest(), group

    def _split_ratios(self) -> dict[str, float]:
        """Return configured ratios keyed by YOLO split."""

        return {
            "train": self._split.train,
            "val": self._split.val,
            "test": self._split.test,
        }

    def _write_item(
        self,
        target: Path,
        item: DataItem,
        labels: tuple[Detection, ...],
        split: str,
    ) -> int:
        """Write one image and YOLO label file."""

        relative = item.relative_path
        image_path = target / "images" / split / relative
        label_path = target / "labels" / split / relative.with_suffix(".txt")
        image_path.parent.mkdir(parents=True, exist_ok=True)
        label_path.parent.mkdir(parents=True, exist_ok=True)
        bytes_copied = 0
        if self._config.copy_media:
            shutil.copy2(item.source_path, image_path)
            bytes_copied = item.source_path.stat().st_size
        rows = [self._format_label(label, item.width, item.height) for label in labels]
        label_path.write_text(
            "\n".join(rows) + ("\n" if rows else ""), encoding="utf-8"
        )
        return bytes_copied

    @staticmethod
    def _log_progress(
        completed: int,
        total: int,
        bytes_copied: int,
        started: float,
    ) -> ExportProgress:
        """Log export throughput and estimated completion time."""

        elapsed = max(time.perf_counter() - started, 0.001)
        rate = completed / elapsed
        byte_rate = bytes_copied / elapsed
        eta = (total - completed) / rate if rate > 0 else 0.0
        LOGGER.info(
            "Export progress: completed=%d total=%d copied=%.1f MiB "
            "rate=%.1f images/s throughput=%.1f MiB/s eta=%.1fs",
            completed,
            total,
            bytes_copied / 1024**2,
            rate,
            byte_rate / 1024**2,
            eta,
        )
        return ExportProgress(
            completed=completed,
            total=total,
            bytes_copied=bytes_copied,
            elapsed_seconds=elapsed,
            images_per_second=rate,
            bytes_per_second=byte_rate,
            eta_seconds=eta,
        )

    def _write_metadata(
        self,
        target: Path,
        version_name: str,
        version_number: int,
        counts: Counter[str],
        distribution: Counter[str],
        class_names: dict[int, str],
        total: int,
    ) -> None:
        """Write YOLO and version metadata."""

        names = {
            class_id: class_names.get(class_id, str(class_id))
            for class_id in sorted(class_names)
        }
        data = {
            "path": ".",
            "train": "images/train",
            "val": "images/val",
            "test": "images/test",
            "names": names,
        }
        (target / "data.yaml").write_text(
            yaml.safe_dump(data, sort_keys=False),
            encoding="utf-8",
        )
        parent_number = version_number - 1
        version = {
            "version": version_name,
            "parent_version": (
                f"{self._config.name_prefix}_v{parent_number:03d}"
                if parent_number > 0
                else None
            ),
            "name_prefix": self._config.name_prefix,
            "created_at": datetime.now(timezone.utc).isoformat(),
            "source_image_count": total,
            "approved_image_count": total,
            "split_counts": dict(counts),
            "class_distribution": dict(distribution),
            "export_format": self._config.format,
            "copy_media": self._config.copy_media,
            "copy_workers": self._config.copy_workers,
        }
        (target / "version.json").write_text(
            json.dumps(version, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    @staticmethod
    def _format_label(label: Detection, width: int, height: int) -> str:
        """Format one normalized YOLO detection."""

        center_x = (label.x1 + label.x2) / 2 / width
        center_y = (label.y1 + label.y2) / 2 / height
        box_width = (label.x2 - label.x1) / width
        box_height = (label.y2 - label.y1) / height
        return (
            f"{label.class_id} {center_x:.6f} {center_y:.6f} "
            f"{box_width:.6f} {box_height:.6f}"
        )

    @staticmethod
    def _next_version(root: Path, prefix: str) -> int:
        """Return the next immutable version number."""

        marker = f"{prefix}_v"
        versions = [
            int(path.name.removeprefix(marker))
            for path in root.glob(f"{marker}[0-9]*")
            if path.is_dir() and path.name.removeprefix(marker).isdigit()
        ]
        return max(versions, default=0) + 1
