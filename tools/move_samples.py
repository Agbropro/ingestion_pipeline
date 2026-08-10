"""Randomly move images and matching YOLO labels without command-line arguments."""

from __future__ import annotations

import logging
import random
import shutil
from dataclasses import dataclass
from pathlib import Path

IMAGE_DIR = Path(
    "/mnt/secondary/ingestion_pipeline/exports/nvr6_correction_v002/images/train"
)
LABEL_DIR = Path(
    "/mnt/secondary/ingestion_pipeline/exports/nvr6_correction_v002/labels/train"
)
DEST_IMAGE_DIR = Path(
    "/mnt/secondary/ingestion_pipeline/training_data/sprint11_myjangum/images/train"
)
DEST_LABEL_DIR = Path(
    "/mnt/secondary/ingestion_pipeline/training_data/sprint11_myjangum/labels/train"
)
SAMPLE_SIZE = 800
RANDOM_SEED: int | None = 42
RECURSIVE = False
OPERATION_MODE = "copy"
OVERWRITE = False
DRY_RUN = False

IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s.%(msecs)03d] [%(levelname)s] [%(name)s] %(message)s",
    datefmt="%Y-%m-%d] [%H:%M:%S",
)
logger = logging.getLogger("MOVE_SAMPLES")


@dataclass(frozen=True, slots=True)
class MoveResult:
    """Store sample move totals."""

    selected: int
    moved: int
    missing_labels: int


def validate_paths(source: Path, destination: Path) -> None:
    """Reject identical or nested source and destination paths."""

    source_path = source.resolve()
    destination_path = destination.resolve()
    if source_path == destination_path:
        raise ValueError("Source and destination directories must differ")
    if source_path in destination_path.parents:
        raise ValueError("Destination cannot be inside its source directory")


def transfer_file(
    source: Path,
    destination: Path,
    mode: str,
    overwrite: bool,
) -> None:
    """Copy or move one file while enforcing overwrite behavior."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Destination already exists: {destination}")
    if destination.exists():
        destination.unlink()
    if mode == "copy":
        shutil.copy2(source, destination)
        return
    shutil.move(str(source), str(destination))


def move_samples(
    image_dir: Path,
    label_dir: Path,
    dest_image_dir: Path,
    dest_label_dir: Path,
    sample_size: int,
    *,
    seed: int | None = 42,
    recursive: bool = False,
    mode: str = "move",
    overwrite: bool = False,
    dry_run: bool = True,
) -> MoveResult:
    """Randomly move images and their matching labels."""

    if sample_size < 0:
        raise ValueError("sample_size must be zero or greater")
    if mode not in {"copy", "move"}:
        raise ValueError("mode must be 'copy' or 'move'")
    if not image_dir.is_dir():
        raise NotADirectoryError(image_dir)
    if not label_dir.is_dir():
        raise NotADirectoryError(label_dir)
    validate_paths(image_dir, dest_image_dir)
    validate_paths(label_dir, dest_label_dir)

    iterator = image_dir.rglob("*") if recursive else image_dir.glob("*")
    images = sorted(
        path
        for path in iterator
        if path.is_file()
        and not path.is_symlink()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if sample_size > len(images):
        raise ValueError(
            f"Requested {sample_size} images, but only {len(images)} are available"
        )

    selected = random.Random(seed).sample(images, sample_size)
    tasks: list[tuple[Path, Path, Path, Path]] = []
    missing_labels = 0
    for image_path in selected:
        relative_path = image_path.relative_to(image_dir)
        label_path = (label_dir / relative_path).with_suffix(".txt")
        image_destination = dest_image_dir / relative_path
        label_destination = (dest_label_dir / relative_path).with_suffix(".txt")
        if not label_path.is_file():
            missing_labels += 1
        tasks.append((image_path, label_path, image_destination, label_destination))

    if not overwrite:
        conflicts = [
            path
            for _, _, image_destination, label_destination in tasks
            for path in (image_destination, label_destination)
            if path.exists()
        ]
        if conflicts:
            raise FileExistsError(f"Destination already exists: {conflicts[0]}")

    moved = 0
    for image_path, label_path, image_destination, label_destination in tasks:
        if dry_run:
            logger.info("Would %s image: %s -> %s", mode, image_path, image_destination)
            if label_path.is_file():
                logger.info(
                    "Would %s label: %s -> %s", mode, label_path, label_destination
                )
            else:
                logger.warning("Matching label not found: %s", label_path)
            continue

        transfer_file(image_path, image_destination, mode, overwrite)
        logger.info("%s image: %s -> %s", mode.title(), image_path, image_destination)
        if label_path.is_file():
            transfer_file(label_path, label_destination, mode, overwrite)
            logger.info(
                "%s label: %s -> %s", mode.title(), label_path, label_destination
            )
        else:
            logger.warning("Matching label not found: %s", label_path)
        moved += 1

    return MoveResult(len(selected), moved, missing_labels)


def main() -> None:
    """Run the configured sample move."""

    result = move_samples(
        IMAGE_DIR,
        LABEL_DIR,
        DEST_IMAGE_DIR,
        DEST_LABEL_DIR,
        SAMPLE_SIZE,
        seed=RANDOM_SEED,
        recursive=RECURSIVE,
        mode=OPERATION_MODE,
        overwrite=OVERWRITE,
        dry_run=DRY_RUN,
    )
    logger.info(
        "Finished: selected=%d moved=%d missing_labels=%d dry_run=%s",
        result.selected,
        result.moved,
        result.missing_labels,
        DRY_RUN,
    )


if __name__ == "__main__":
    main()
