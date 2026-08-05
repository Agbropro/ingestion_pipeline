"""Create automatically balanced YOLO dataset samples by camera channel."""

from __future__ import annotations

import csv
import logging
import random
import re
import shutil
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path


# ============================================================================
# Configuration
# ============================================================================

SOURCE_ROOT = Path(
    "/mnt/secondary/ingestion_pipeline/exports/nvr1_v001"
)

DEST_ROOT = Path(
    "/mnt/secondary/ingestion_pipeline/exports/nvr1_v001_balanced"
)

# Expected source structure:
#
# SOURCE_ROOT/
# ├── images/
# │   ├── train/
# │   ├── val/
# │   └── test/
# └── labels/
#     ├── train/
#     ├── val/
#     └── test/

SOURCE_IMAGE_ROOT = SOURCE_ROOT / "images"
SOURCE_LABEL_ROOT = SOURCE_ROOT / "labels"

DEST_IMAGE_ROOT = DEST_ROOT / "images"
DEST_LABEL_ROOT = DEST_ROOT / "labels"

SPLITS = (
    "train",
    "val",
    "test",
)

# Desired maximum image count for each split.
#
# The script automatically divides each target across all detected channels.
# Unused quota from smaller channels is redistributed to larger channels.
#
# Use None to copy all available images for that split.
SPLIT_TARGET_SIZE: dict[str, int | None] = {
    "train": 1_600,
    "val": 200,
    "test": 200,
}

IMAGE_EXTS = {
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp",
    ".tif",
    ".tiff",
}

# Use a fixed seed for repeatable sampling.
RANDOM_SEED: int | None = 42

# Number of simultaneous file-copy tasks.
MAX_WORKERS = 12

# Search for images inside nested split directories.
RECURSIVE_SEARCH = False

# Keep nested directories from the source split.
PRESERVE_STRUCTURE = False

# Replace files that already exist at the destination.
OVERWRITE_FILES = False

# Require every selected image to have a matching YOLO label.
#
# True:
#   Images without labels are excluded from sampling.
#
# False:
#   Images without labels can still be copied.
REQUIRE_LABEL = True

# Copy matching YOLO label files.
COPY_LABELS = True

# Copy images with empty YOLO label files.
#
# Empty labels commonly represent valid background images.
ALLOW_EMPTY_LABEL = True

# Print warnings for invalid filenames.
LOG_INVALID_FILES = True

# Print warnings when labels are missing.
LOG_MISSING_LABELS = True

REPORT_PATH = DEST_ROOT / "channel_distribution.csv"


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
# Filename Pattern
# ============================================================================

# Expected filename:
#
# YYYY-MM-DD_nvr{int}_ch{int}_HHMMSS.ext
#
# Example:
#
# 2026-07-01_nvr6_ch1_045542.jpg

FILE_PATTERN = re.compile(
    r"^"
    r"(?P<date>\d{4}-\d{2}-\d{2})"
    r"_nvr(?P<nvr>\d+)"
    r"_ch(?P<channel>\d+)"
    r"_(?P<time>\d{6})"
    r"$",
    re.IGNORECASE,
)


# ============================================================================
# Models
# ============================================================================


@dataclass(frozen=True, slots=True)
class SampleItem:
    """Store one image and its matching label."""

    image: Path
    label: Path | None
    channel: int


@dataclass(frozen=True, slots=True)
class SplitData:
    """Store grouped samples for one dataset split."""

    name: str
    image_source: Path
    label_source: Path
    image_dest: Path
    label_dest: Path
    channels: dict[int, list[SampleItem]]
    image_count: int
    invalid_count: int
    missing_count: int


@dataclass(frozen=True, slots=True)
class CopyResult:
    """Store copy totals for one dataset split."""

    copied: int
    skipped: int
    failed: int


@dataclass(frozen=True, slots=True)
class CopyTask:
    """Store one image and label copy operation."""

    item: SampleItem
    image_dest: Path
    label_dest: Path | None


# ============================================================================
# Validation
# ============================================================================


def validate_cfg() -> None:
    """Validate script configuration."""

    if not SOURCE_IMAGE_ROOT.exists():
        raise FileNotFoundError(
            f"Image root does not exist: {SOURCE_IMAGE_ROOT}"
        )

    if not SOURCE_IMAGE_ROOT.is_dir():
        raise NotADirectoryError(
            f"Image root is not a directory: {SOURCE_IMAGE_ROOT}"
        )

    if COPY_LABELS and not SOURCE_LABEL_ROOT.exists():
        raise FileNotFoundError(
            f"Label root does not exist: {SOURCE_LABEL_ROOT}"
        )

    if not SPLITS:
        raise ValueError("SPLITS cannot be empty.")

    if MAX_WORKERS < 1:
        raise ValueError(
            f"MAX_WORKERS must be at least 1: {MAX_WORKERS}"
        )

    for split_name in SPLITS:
        target_size = SPLIT_TARGET_SIZE.get(split_name)

        if target_size is not None and target_size < 0:
            raise ValueError(
                f"Target size for '{split_name}' cannot be negative."
            )


# ============================================================================
# File Discovery
# ============================================================================


def get_images(folder: Path) -> list[Path]:
    """Get supported images from one directory."""

    iterator = (
        folder.rglob("*")
        if RECURSIVE_SEARCH
        else folder.glob("*")
    )

    return sorted(
        path
        for path in iterator
        if path.is_file()
        and path.suffix.lower() in IMAGE_EXTS
    )


def get_channel(image_path: Path) -> int | None:
    """Extract the channel number from an image filename."""

    match = FILE_PATTERN.fullmatch(image_path.stem)

    if match is None:
        return None

    return int(match.group("channel"))


def get_label(
    image_path: Path,
    image_root: Path,
    label_root: Path,
) -> Path:
    """Build the matching YOLO label path."""

    if PRESERVE_STRUCTURE:
        relative_path = image_path.relative_to(image_root)
        return (label_root / relative_path).with_suffix(".txt")

    return label_root / f"{image_path.stem}.txt"


def valid_label(label_path: Path) -> bool:
    """Check whether a label is acceptable."""

    if not label_path.exists():
        return False

    if not label_path.is_file():
        return False

    if ALLOW_EMPTY_LABEL:
        return True

    return label_path.stat().st_size > 0


def group_channels(
    images: list[Path],
    image_root: Path,
    label_root: Path,
) -> tuple[dict[int, list[SampleItem]], int, int]:
    """Group valid samples by camera channel."""

    grouped: defaultdict[int, list[SampleItem]] = defaultdict(list)

    invalid_count = 0
    missing_count = 0

    for image_path in images:
        channel = get_channel(image_path)

        if channel is None:
            invalid_count += 1

            if LOG_INVALID_FILES:
                logger.warning(
                    "Invalid filename pattern: %s",
                    image_path.name,
                )

            continue

        label_path: Path | None = None

        if COPY_LABELS or REQUIRE_LABEL:
            expected_label = get_label(
                image_path,
                image_root,
                label_root,
            )

            if valid_label(expected_label):
                label_path = expected_label
            else:
                missing_count += 1

                if LOG_MISSING_LABELS:
                    logger.warning(
                        "Missing or invalid label: %s",
                        expected_label,
                    )

                if REQUIRE_LABEL:
                    continue

        grouped[channel].append(
            SampleItem(
                image=image_path,
                label=label_path,
                channel=channel,
            )
        )

    return (
        dict(sorted(grouped.items())),
        invalid_count,
        missing_count,
    )


def load_split(split_name: str) -> SplitData | None:
    """Load and group one dataset split."""

    image_source = SOURCE_IMAGE_ROOT / split_name
    label_source = SOURCE_LABEL_ROOT / split_name

    image_dest = DEST_IMAGE_ROOT / split_name
    label_dest = DEST_LABEL_ROOT / split_name

    if not image_source.exists():
        logger.warning(
            "Image split does not exist, skipping: %s",
            image_source,
        )
        return None

    if not image_source.is_dir():
        logger.warning(
            "Image split is not a directory, skipping: %s",
            image_source,
        )
        return None

    images = get_images(image_source)

    channels, invalid_count, missing_count = group_channels(
        images,
        image_source,
        label_source,
    )

    valid_count = sum(
        len(items)
        for items in channels.values()
    )

    logger.info(
        "Loaded '%s': images=%d, usable=%d, invalid=%d, "
        "missing_labels=%d, channels=%d",
        split_name,
        len(images),
        valid_count,
        invalid_count,
        missing_count,
        len(channels),
    )

    for channel, items in channels.items():
        logger.info(
            "Available '%s/ch%d': %d",
            split_name,
            channel,
            len(items),
        )

    return SplitData(
        name=split_name,
        image_source=image_source,
        label_source=label_source,
        image_dest=image_dest,
        label_dest=label_dest,
        channels=channels,
        image_count=len(images),
        invalid_count=invalid_count,
        missing_count=missing_count,
    )


# ============================================================================
# Balanced Allocation
# ============================================================================


def get_target(split: SplitData) -> int:
    """Get the final target size for one split."""

    available_total = sum(
        len(items)
        for items in split.channels.values()
    )

    configured_target = SPLIT_TARGET_SIZE.get(split.name)

    if configured_target is None:
        return available_total

    return min(
        configured_target,
        available_total,
    )


def alloc_counts(
    channels: dict[int, list[SampleItem]],
    target_size: int,
) -> dict[int, int]:
    """Allocate a balanced count across detected channels."""

    if target_size < 0:
        raise ValueError("Target size cannot be negative.")

    channel_ids = sorted(channels)

    if not channel_ids:
        return {}

    if target_size == 0:
        return {
            channel: 0
            for channel in channel_ids
        }

    available_total = sum(
        len(channels[channel])
        for channel in channel_ids
    )

    final_target = min(
        target_size,
        available_total,
    )

    counts = {
        channel: 0
        for channel in channel_ids
    }

    remaining = final_target

    # Water-filling allocation:
    # repeatedly add one sample to channels with the smallest
    # current allocation while they still have capacity.
    while remaining > 0:
        candidates = [
            channel
            for channel in channel_ids
            if counts[channel] < len(channels[channel])
        ]

        if not candidates:
            break

        minimum_count = min(
            counts[channel]
            for channel in candidates
        )

        level_channels = [
            channel
            for channel in candidates
            if counts[channel] == minimum_count
        ]

        for channel in level_channels:
            if remaining <= 0:
                break

            if counts[channel] >= len(channels[channel]):
                continue

            counts[channel] += 1
            remaining -= 1

    return counts


def sample_channels(
    channels: dict[int, list[SampleItem]],
    target_size: int,
    rng: random.Random,
) -> dict[int, list[SampleItem]]:
    """Select a balanced random sample across channels."""

    sample_counts = alloc_counts(
        channels,
        target_size,
    )

    sampled: dict[int, list[SampleItem]] = {}

    for channel, items in channels.items():
        sample_count = sample_counts.get(channel, 0)

        if sample_count <= 0:
            sampled[channel] = []
            continue

        if sample_count >= len(items):
            selected = items.copy()
        else:
            selected = rng.sample(
                items,
                sample_count,
            )

        sampled[channel] = selected

    return sampled


# ============================================================================
# Destination Paths
# ============================================================================


def get_image_dest(
    image_path: Path,
    split: SplitData,
) -> Path:
    """Build the destination image path."""

    if PRESERVE_STRUCTURE:
        relative_path = image_path.relative_to(
            split.image_source
        )

        return split.image_dest / relative_path

    return split.image_dest / image_path.name


def get_label_dest(
    item: SampleItem,
    split: SplitData,
) -> Path | None:
    """Build the destination label path."""

    if not COPY_LABELS or item.label is None:
        return None

    if PRESERVE_STRUCTURE:
        relative_path = item.image.relative_to(
            split.image_source
        )

        return (
            split.label_dest / relative_path
        ).with_suffix(".txt")

    return split.label_dest / f"{item.image.stem}.txt"


def build_tasks(
    sampled: dict[int, list[SampleItem]],
    split: SplitData,
) -> list[CopyTask]:
    """Build image and label copy tasks."""

    tasks: list[CopyTask] = []

    for items in sampled.values():
        for item in items:
            tasks.append(
                CopyTask(
                    item=item,
                    image_dest=get_image_dest(
                        item.image,
                        split,
                    ),
                    label_dest=get_label_dest(
                        item,
                        split,
                    ),
                )
            )

    return tasks


# ============================================================================
# File Copying
# ============================================================================


def copy_one(
    source: Path,
    destination: Path,
) -> str:
    """Copy one file to its destination."""

    destination.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    if destination.exists() and not OVERWRITE_FILES:
        return "skipped"

    shutil.copy2(
        source,
        destination,
    )

    return "copied"


def copy_task(task: CopyTask) -> str:
    """Copy one image and its label."""

    image_status = copy_one(
        task.item.image,
        task.image_dest,
    )

    if task.label_dest is not None and task.item.label is not None:
        copy_one(
            task.item.label,
            task.label_dest,
        )

    return image_status


def copy_tasks(tasks: list[CopyTask]) -> CopyResult:
    """Copy selected samples using worker threads."""

    if not tasks:
        return CopyResult(
            copied=0,
            skipped=0,
            failed=0,
        )

    copied_count = 0
    skipped_count = 0
    failed_count = 0

    worker_count = min(
        MAX_WORKERS,
        len(tasks),
    )

    with ThreadPoolExecutor(
        max_workers=worker_count
    ) as executor:
        future_map = {
            executor.submit(copy_task, task): task
            for task in tasks
        }

        for future in as_completed(future_map):
            task = future_map[future]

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
                    task.item.image,
                    error,
                )

    return CopyResult(
        copied=copied_count,
        skipped=skipped_count,
        failed=failed_count,
    )


# ============================================================================
# Reporting
# ============================================================================


def save_report(
    distribution: dict[str, dict[int, int]],
) -> None:
    """Save selected channel distribution to CSV."""

    all_channels = sorted(
        {
            channel
            for split_counts in distribution.values()
            for channel in split_counts
        }
    )

    split_names = [
        split
        for split in SPLITS
        if split in distribution
    ]

    REPORT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with REPORT_PATH.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as csv_file:
        writer = csv.writer(csv_file)

        writer.writerow(
            [
                "channel",
                *split_names,
                "total",
            ]
        )

        for channel in all_channels:
            split_values = [
                distribution[split].get(channel, 0)
                for split in split_names
            ]

            writer.writerow(
                [
                    f"ch{channel}",
                    *split_values,
                    sum(split_values),
                ]
            )

    logger.info(
        "Distribution report saved: %s",
        REPORT_PATH,
    )


def print_report(
    distribution: dict[str, dict[int, int]],
) -> None:
    """Print selected channel distribution."""

    all_channels = sorted(
        {
            channel
            for split_counts in distribution.values()
            for channel in split_counts
        }
    )

    split_names = [
        split
        for split in SPLITS
        if split in distribution
    ]

    if not all_channels:
        logger.warning("No channel distribution is available.")
        return

    headers = [
        "channel",
        *split_names,
        "total",
    ]

    rows: list[list[str]] = []

    for channel in all_channels:
        split_values = [
            distribution[split].get(channel, 0)
            for split in split_names
        ]

        rows.append(
            [
                f"ch{channel}",
                *[str(value) for value in split_values],
                str(sum(split_values)),
            ]
        )

    total_values = [
        sum(
            distribution[split].values()
        )
        for split in split_names
    ]

    rows.append(
        [
            "total",
            *[str(value) for value in total_values],
            str(sum(total_values)),
        ]
    )

    column_widths = [
        max(
            len(headers[index]),
            max(
                len(row[index])
                for row in rows
            ),
        )
        for index in range(len(headers))
    ]

    header_line = " | ".join(
        header.ljust(column_widths[index])
        for index, header in enumerate(headers)
    )

    separator = "-+-".join(
        "-" * width
        for width in column_widths
    )

    print()
    print(header_line)
    print(separator)

    for row in rows:
        print(
            " | ".join(
                value.ljust(column_widths[index])
                for index, value in enumerate(row)
            )
        )

    print()


# ============================================================================
# Split Processing
# ============================================================================


def process_split(
    split: SplitData,
    rng: random.Random,
) -> tuple[CopyResult, dict[int, int]]:
    """Balance, sample, and copy one dataset split."""

    if not split.channels:
        logger.warning(
            "No usable channels found in '%s'.",
            split.name,
        )

        return (
            CopyResult(
                copied=0,
                skipped=0,
                failed=0,
            ),
            {},
        )

    target_size = get_target(split)

    sampled = sample_channels(
        split.channels,
        target_size,
        rng,
    )

    distribution = {
        channel: len(items)
        for channel, items in sampled.items()
    }

    selected_total = sum(
        distribution.values()
    )

    logger.info(
        "Sampling '%s': target=%d, selected=%d, channels=%d",
        split.name,
        target_size,
        selected_total,
        len(split.channels),
    )

    for channel in sorted(split.channels):
        available_count = len(
            split.channels[channel]
        )

        selected_count = distribution.get(
            channel,
            0,
        )

        logger.info(
            "Allocation '%s/ch%d': selected=%d, available=%d",
            split.name,
            channel,
            selected_count,
            available_count,
        )

    tasks = build_tasks(
        sampled,
        split,
    )

    result = copy_tasks(tasks)

    logger.info(
        "Completed '%s': selected=%d, copied=%d, "
        "skipped=%d, failed=%d",
        split.name,
        selected_total,
        result.copied,
        result.skipped,
        result.failed,
    )

    return result, distribution


# ============================================================================
# Main
# ============================================================================


def main() -> None:
    """Create an automatically balanced YOLO dataset."""

    validate_cfg()

    rng = random.Random(
        RANDOM_SEED
    )

    distribution: dict[str, dict[int, int]] = {}

    total_copied = 0
    total_skipped = 0
    total_failed = 0

    logger.info(
        "Source image root: %s",
        SOURCE_IMAGE_ROOT,
    )

    logger.info(
        "Source label root: %s",
        SOURCE_LABEL_ROOT,
    )

    logger.info(
        "Destination root: %s",
        DEST_ROOT,
    )

    logger.info(
        "Configured splits: %s",
        ", ".join(SPLITS),
    )

    logger.info(
        "Copy workers: %d",
        MAX_WORKERS,
    )

    for split_name in SPLITS:
        split = load_split(split_name)

        if split is None:
            continue

        result, split_distribution = process_split(
            split,
            rng,
        )

        distribution[split_name] = split_distribution

        total_copied += result.copied
        total_skipped += result.skipped
        total_failed += result.failed

    print_report(distribution)
    save_report(distribution)

    logger.info(
        "All splits completed: copied=%d, skipped=%d, failed=%d",
        total_copied,
        total_skipped,
        total_failed,
    )


if __name__ == "__main__":
    main()