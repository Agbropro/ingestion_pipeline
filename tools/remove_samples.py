"""Randomly delete images and matching YOLO labels without command-line arguments."""

from __future__ import annotations

import logging
import random
from dataclasses import dataclass
from pathlib import Path

IMAGE_DIR = Path(
    "/mnt/secondary/ingestion_pipeline/exports/nvr6_correction_v002/images/train"
)
LABEL_DIR = Path(
    "/mnt/secondary/ingestion_pipeline/exports/nvr6_correction_v002/labels/train"
)
SAMPLE_SIZE = 6
RANDOM_SEED: int | None = 42
RECURSIVE = False
DRY_RUN = False

IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s.%(msecs)03d] [%(levelname)s] [%(name)s] %(message)s",
    datefmt="%Y-%m-%d] [%H:%M:%S",
)
logger = logging.getLogger("REMOVE_SAMPLES")


@dataclass(frozen=True, slots=True)
class RemoveResult:
    """Store removal totals."""

    selected: int
    removed: int
    missing_labels: int


def remove_samples(
    image_dir: Path,
    label_dir: Path,
    sample_size: int,
    *,
    seed: int | None = 42,
    recursive: bool = False,
    dry_run: bool = True,
) -> RemoveResult:
    """Randomly delete images and their matching labels."""

    if sample_size < 0:
        raise ValueError("sample_size must be zero or greater")
    if not image_dir.is_dir():
        raise NotADirectoryError(image_dir)
    if not label_dir.is_dir():
        raise NotADirectoryError(label_dir)
    if image_dir.resolve() == label_dir.resolve():
        raise ValueError("Image and label directories must differ")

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
    removed = 0
    missing_labels = 0
    for image_path in selected:
        relative_path = image_path.relative_to(image_dir)
        label_path = (label_dir / relative_path).with_suffix(".txt")
        if dry_run:
            logger.info(f"Would delete image: %s", image_path)
            logger.info(f"Would delete label: %s", label_path)
            missing_labels += int(not label_path.is_file())
            continue

        image_path.unlink()
        logger.info(f"[{removed}] Deleted image: %s", image_path)
        try:
            label_path.unlink()
            logger.info("Deleted label: %s", label_path)
        except FileNotFoundError:
            missing_labels += 1
            logger.warning("Matching label not found: %s", label_path)
        removed += 1

    return RemoveResult(len(selected), removed, missing_labels)


def main() -> None:
    """Run the configured removal."""

    result = remove_samples(
        IMAGE_DIR,
        LABEL_DIR,
        SAMPLE_SIZE,
        seed=RANDOM_SEED,
        recursive=RECURSIVE,
        dry_run=DRY_RUN,
    )
    logger.info(
        "Finished: selected=%d removed=%d missing_labels=%d dry_run=%s",
        result.selected,
        result.removed,
        result.missing_labels,
        DRY_RUN,
    )


if __name__ == "__main__":
    main()
