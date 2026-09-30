"""Merge YOLO datasets into one flat train, validation, and test dataset."""

from __future__ import annotations

import logging
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path


# ============================================================================
# Configuration
# ============================================================================

# Every source must contain images/{train,val,test} and labels/{train,val,test}.
SOURCE_ROOTS = (
    Path("/mnt/secondary/ingestion_pipeline/exports/1_3_0_nvr1_v001"),
    Path("/mnt/secondary/ingestion_pipeline/exports/1_3_0_nvr4_v001"),
    Path("/mnt/secondary/ingestion_pipeline/exports/1_3_0_nvr6_v001"),
    Path("/mnt/secondary/ingestion_pipeline/exports/1_3_0_nvr8_v001"),
    Path("/mnt/secondary/ingestion_pipeline/training_data/sprint11_myjangum")
)

DEST_ROOT = Path(
    "/mnt/secondary/ingestion_pipeline/training_data/1_3_0_person_cctv"
)

# # Set to None when data.yaml should not be copied.
# DATA_YAML_SOURCE: Path | None = Path(
#     "/mnt/secondary/ingestion_pipeline/training_data/"
#     "sprint11_myjangum/data.yaml"
# )

DATA_YAML_SOURCE: Path | None = None


SPLITS = (
    "train",
    "val",
    "test",
)

IMAGE_EXTS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
}

MAX_WORKERS = 12
PROGRESS_INTERVAL = 250
REQUIRE_LABEL = True
OVERWRITE = False

# Preview the complete merge without copying. Change to False to apply it.
DRY_RUN = False


# ============================================================================
# Logging
# ============================================================================

logging.basicConfig(
    level=logging.INFO,
    format=(
        "[%(asctime)s.%(msecs)03d] "
        "[%(levelname)s] [%(name)s] %(message)s"
    ),
    datefmt="%Y-%m-%d %H:%M:%S",
)

logger = logging.getLogger("YOLO_MERGER")


@dataclass(frozen=True, slots=True)
class CopyTask:
    """Store one source and destination file copy."""

    source: Path
    target: Path


@dataclass(frozen=True, slots=True)
class MergePlan:
    """Store the validated merge plan."""

    tasks: list[CopyTask]
    image_counts: dict[str, int]


def validate_cfg() -> None:
    """Validate merge configuration."""

    if not SOURCE_ROOTS:
        raise ValueError("SOURCE_ROOTS cannot be empty")
    if MAX_WORKERS < 1:
        raise ValueError("MAX_WORKERS must be at least 1")
    if PROGRESS_INTERVAL < 1:
        raise ValueError("PROGRESS_INTERVAL must be at least 1")

    destination = DEST_ROOT.resolve()
    for source_root in SOURCE_ROOTS:
        if not source_root.is_dir():
            raise NotADirectoryError(source_root)
        source = source_root.resolve()
        if source == destination or source in destination.parents:
            raise ValueError("Destination cannot equal or be inside a source root")

    if DATA_YAML_SOURCE is not None and not DATA_YAML_SOURCE.is_file():
        raise FileNotFoundError(DATA_YAML_SOURCE)


def get_images(folder: Path) -> list[Path]:
    """Find supported images directly inside one split."""

    if not folder.is_dir():
        return []
    return sorted(
        path
        for path in folder.iterdir()
        if path.is_file()
        and not path.is_symlink()
        and path.suffix.lower() in IMAGE_EXTS
    )


def add_target(
    task: CopyTask,
    targets: dict[Path, Path],
    tasks: list[CopyTask],
) -> None:
    """Add a copy task while rejecting filename collisions."""

    previous = targets.get(task.target)
    if previous is not None and previous != task.source:
        raise FileExistsError(
            f"Destination collision: {previous} and {task.source} "
            f"both map to {task.target}"
        )
    targets[task.target] = task.source
    tasks.append(task)


def build_plan() -> MergePlan:
    """Build and validate the complete flat merge plan."""

    tasks: list[CopyTask] = []
    targets: dict[Path, Path] = {}
    image_counts = {split: 0 for split in SPLITS}
    missing_labels: list[Path] = []

    for source_root in SOURCE_ROOTS:
        for split in SPLITS:
            image_root = source_root / "images" / split
            label_root = source_root / "labels" / split
            images = get_images(image_root)
            logger.info(
                "Scanned source=%s split=%s images=%d",
                source_root,
                split,
                len(images),
            )
            for image in images:
                label = label_root / f"{image.stem}.txt"
                image_target = DEST_ROOT / "images" / split / image.name
                label_target = DEST_ROOT / "labels" / split / label.name
                add_target(CopyTask(image, image_target), targets, tasks)
                image_counts[split] += 1
                if label.is_file():
                    add_target(CopyTask(label, label_target), targets, tasks)
                else:
                    missing_labels.append(label)

    if missing_labels and REQUIRE_LABEL:
        examples = ", ".join(str(path) for path in missing_labels[:5])
        raise FileNotFoundError(
            f"Found {len(missing_labels)} images without labels: {examples}"
        )
    for label in missing_labels:
        logger.warning("Matching label not found: %s", label)

    if DATA_YAML_SOURCE is not None:
        add_target(
            CopyTask(DATA_YAML_SOURCE, DEST_ROOT / "data.yaml"),
            targets,
            tasks,
        )

    if not OVERWRITE:
        conflicts = [task.target for task in tasks if task.target.exists()]
        if conflicts:
            raise FileExistsError(f"Destination already exists: {conflicts[0]}")

    return MergePlan(tasks, image_counts)


def copy_file(task: CopyTask) -> None:
    """Copy one planned file."""

    task.target.parent.mkdir(parents=True, exist_ok=True)
    if task.target.exists() and OVERWRITE:
        task.target.unlink()
    shutil.copy2(task.source, task.target)


def copy_plan(plan: MergePlan) -> None:
    """Copy the merge plan concurrently with progress reports."""

    total = len(plan.tasks)
    started = time.perf_counter()
    completed = 0
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
        futures = [executor.submit(copy_file, task) for task in plan.tasks]
        for future in as_completed(futures):
            future.result()
            completed += 1
            if completed % PROGRESS_INTERVAL == 0 or completed == total:
                elapsed = max(time.perf_counter() - started, 0.001)
                logger.info(
                    "Copy progress: %d/%d files (%.1f files/s)",
                    completed,
                    total,
                    completed / elapsed,
                )


def main() -> None:
    """Merge configured YOLO datasets into one destination."""

    validate_cfg()
    plan = build_plan()
    logger.info(
        "Merge plan: train=%d val=%d test=%d files=%d dry_run=%s",
        plan.image_counts.get("train", 0),
        plan.image_counts.get("val", 0),
        plan.image_counts.get("test", 0),
        len(plan.tasks),
        DRY_RUN,
    )
    if DRY_RUN:
        logger.info("Dry run complete; no files were copied")
        return
    copy_plan(plan)
    logger.info("Merge complete: %s", DEST_ROOT)


if __name__ == "__main__":
    main()
