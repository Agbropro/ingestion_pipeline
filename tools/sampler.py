"""Randomly sample and copy images from dataset splits."""

from __future__ import annotations

import logging
import random
import shutil
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path


# ============================================================================
# Configuration
# ============================================================================

SOURCE_ROOT = Path(
    "/mnt/secondary/ingestion_pipeline/exports/nvr6_v001/images"
)

DEST_ROOT = Path(
    "/mnt/secondary/ingestion_pipeline/exports/nvr6_v001/images_sampled"
)

# Maximum total images copied across all configured splits.
#
# Examples:
# 2_500  = copy at most 2,500 images
# 10_000 = copy at most 10,000 images
# None   = copy all available images
MAX_SAMPLE_SIZE: int | None = 1964

# Dataset split folders to process.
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

# Fixed seed gives repeatable random selection.
RANDOM_SEED: int | None = 42

# Number of concurrent copy workers.
MAX_WORKERS = 8

# Search inside nested folders.
RECURSIVE_SEARCH = False

# Preserve subfolder structures inside each split.
PRESERVE_STRUCTURE = False

# Replace existing destination files.
OVERWRITE_FILES = False


# ============================================================================
# Logging
# ============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s.%(msecs)03d] [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)

logger = logging.getLogger(__name__)


# ============================================================================
# Models
# ============================================================================


@dataclass(frozen=True, slots=True)
class SplitData:
    """Store discovered images for one split."""

    name: str
    source: Path
    destination: Path
    images: list[Path]


@dataclass(frozen=True, slots=True)
class CopyResult:
    """Store copy operation totals."""

    copied: int
    skipped: int
    failed: int


# ============================================================================
# Validation
# ============================================================================


def validate_cfg() -> None:
    """Validate script configuration."""

    if not SOURCE_ROOT.exists():
        raise FileNotFoundError(
            f"Source root does not exist: {SOURCE_ROOT}"
        )

    if not SOURCE_ROOT.is_dir():
        raise NotADirectoryError(
            f"Source root is not a directory: {SOURCE_ROOT}"
        )

    if MAX_SAMPLE_SIZE is not None and MAX_SAMPLE_SIZE < 0:
        raise ValueError(
            "MAX_SAMPLE_SIZE must be zero, positive, or None."
        )

    if MAX_WORKERS < 1:
        raise ValueError(
            f"MAX_WORKERS must be at least 1: {MAX_WORKERS}"
        )

    if not SPLITS:
        raise ValueError("SPLITS cannot be empty.")


# ============================================================================
# Image Discovery
# ============================================================================


def get_images(split_path: Path) -> list[Path]:
    """Get supported images from one split."""

    if RECURSIVE_SEARCH:
        iterator = split_path.rglob("*")
    else:
        iterator = split_path.glob("*")

    return sorted(
        path
        for path in iterator
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS
    )


def load_splits() -> list[SplitData]:
    """Load images from all configured splits."""

    split_data: list[SplitData] = []

    for split_name in SPLITS:
        source_split = SOURCE_ROOT / split_name
        dest_split = DEST_ROOT / split_name

        if not source_split.exists():
            logger.warning(
                "Split does not exist, skipping: %s",
                source_split,
            )
            continue

        if not source_split.is_dir():
            logger.warning(
                "Split is not a directory, skipping: %s",
                source_split,
            )
            continue

        images = get_images(source_split)

        split_data.append(
            SplitData(
                name=split_name,
                source=source_split,
                destination=dest_split,
                images=images,
            )
        )

        logger.info(
            "Found split '%s': images=%d",
            split_name,
            len(images),
        )

    return split_data


# ============================================================================
# Sample Calculation
# ============================================================================


def get_target(total_images: int) -> int:
    """Get the final total sample target."""

    if MAX_SAMPLE_SIZE is None:
        return total_images

    return min(MAX_SAMPLE_SIZE, total_images)


def get_scale(
    total_images: int,
    target_size: int,
) -> float:
    """Calculate the global sampling scale."""

    if total_images == 0:
        return 0.0

    return target_size / total_images


def alloc_counts(
    split_data: list[SplitData],
    target_size: int,
) -> dict[str, int]:
    """Allocate an exact sample count across splits."""

    total_images = sum(
        len(split.images)
        for split in split_data
    )

    if total_images == 0 or target_size == 0:
        return {
            split.name: 0
            for split in split_data
        }

    if target_size >= total_images:
        return {
            split.name: len(split.images)
            for split in split_data
        }

    raw_counts: dict[str, float] = {}
    counts: dict[str, int] = {}

    for split in split_data:
        raw_count = (
            len(split.images)
            / total_images
            * target_size
        )

        raw_counts[split.name] = raw_count
        counts[split.name] = int(raw_count)

    assigned = sum(counts.values())
    remaining = target_size - assigned

    ranked_splits = sorted(
        split_data,
        key=lambda split: (
            raw_counts[split.name]
            - counts[split.name]
        ),
        reverse=True,
    )

    for split in ranked_splits:
        if remaining <= 0:
            break

        current_count = counts[split.name]

        if current_count >= len(split.images):
            continue

        counts[split.name] += 1
        remaining -= 1

    return counts


def sample_split(
    images: list[Path],
    sample_count: int,
    rng: random.Random,
) -> list[Path]:
    """Randomly select images from one split."""

    if sample_count <= 0:
        return []

    if sample_count >= len(images):
        return images.copy()

    return rng.sample(images, sample_count)


# ============================================================================
# File Copying
# ============================================================================


def get_dest(
    source_file: Path,
    source_split: Path,
    dest_split: Path,
) -> Path:
    """Build the destination path for one file."""

    if PRESERVE_STRUCTURE:
        relative_path = source_file.relative_to(source_split)
        return dest_split / relative_path

    return dest_split / source_file.name


def copy_file(
    source_file: Path,
    dest_file: Path,
) -> str:
    """Copy one image to its destination."""

    dest_file.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if dest_file.exists() and not OVERWRITE_FILES:
        return "skipped"

    shutil.copy2(source_file, dest_file)
    return "copied"


def copy_images(
    sampled_images: list[Path],
    source_split: Path,
    dest_split: Path,
) -> CopyResult:
    """Copy selected images using worker threads."""

    copied_count = 0
    skipped_count = 0
    failed_count = 0

    if not sampled_images:
        return CopyResult(
            copied=0,
            skipped=0,
            failed=0,
        )

    dest_split.mkdir(
        parents=True,
        exist_ok=True,
    )

    worker_count = min(
        MAX_WORKERS,
        len(sampled_images),
    )

    with ThreadPoolExecutor(
        max_workers=worker_count
    ) as executor:
        future_map = {
            executor.submit(
                copy_file,
                source_file,
                get_dest(
                    source_file,
                    source_split,
                    dest_split,
                ),
            ): source_file
            for source_file in sampled_images
        }

        for future in as_completed(future_map):
            source_file = future_map[future]

            try:
                status = future.result()

                if status == "copied":
                    copied_count += 1
                else:
                    skipped_count += 1

            except (OSError, shutil.Error) as error:
                failed_count += 1

                logger.error(
                    "Failed to copy '%s': %s",
                    source_file,
                    error,
                )

    return CopyResult(
        copied=copied_count,
        skipped=skipped_count,
        failed=failed_count,
    )


# ============================================================================
# Processing
# ============================================================================


def process_split(
    split: SplitData,
    sample_count: int,
    rng: random.Random,
) -> CopyResult:
    """Sample and copy one dataset split."""

    sampled_images = sample_split(
        split.images,
        sample_count,
        rng,
    )

    logger.info(
        "Processing '%s': available=%d, selected=%d",
        split.name,
        len(split.images),
        len(sampled_images),
    )

    result = copy_images(
        sampled_images,
        split.source,
        split.destination,
    )

    logger.info(
        "Completed '%s': copied=%d, skipped=%d, failed=%d",
        split.name,
        result.copied,
        result.skipped,
        result.failed,
    )

    return result


def main() -> None:
    """Run the dataset sampling process."""

    validate_cfg()

    split_data = load_splits()

    total_images = sum(
        len(split.images)
        for split in split_data
    )

    target_size = get_target(total_images)
    sample_scale = get_scale(
        total_images,
        target_size,
    )

    sample_counts = alloc_counts(
        split_data,
        target_size,
    )

    logger.info("Source root: %s", SOURCE_ROOT)
    logger.info("Destination root: %s", DEST_ROOT)
    logger.info("Available images: %d", total_images)
    logger.info("Requested maximum: %s", MAX_SAMPLE_SIZE)
    logger.info("Final sample target: %d", target_size)
    logger.info("Computed scale: %.6f", sample_scale)
    logger.info("Copy workers: %d", MAX_WORKERS)

    if total_images == 0:
        logger.warning("No images found in configured splits.")
        return

    rng = random.Random(RANDOM_SEED)

    total_copied = 0
    total_skipped = 0
    total_failed = 0

    for split in split_data:
        sample_count = sample_counts[split.name]

        logger.info(
            "Allocation '%s': %d of %d images",
            split.name,
            sample_count,
            len(split.images),
        )

        result = process_split(
            split,
            sample_count,
            rng,
        )

        total_copied += result.copied
        total_skipped += result.skipped
        total_failed += result.failed

    logger.info(
        "All splits completed: target=%d, copied=%d, "
        "skipped=%d, failed=%d",
        target_size,
        total_copied,
        total_skipped,
        total_failed,
    )


if __name__ == "__main__":
    main()