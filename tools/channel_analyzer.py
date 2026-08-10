"""Count channel distribution for each dataset split."""

from __future__ import annotations

import csv
import logging
import re
from collections import Counter
from pathlib import Path


# ============================================================================
# Configuration
# ============================================================================

DATASET_ROOT = Path(
    "/mnt/secondary/ingestion_pipeline/exports/nvr8_correction_v001/images"
)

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

# Search images inside nested folders.
RECURSIVE_SEARCH = False

# Save the distribution into a CSV file.
SAVE_CSV = True

CSV_PATH = DATASET_ROOT / "channel_distribution.csv"

# Print filenames that do not match the expected pattern.
LOG_INVALID_FILES = True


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
# YYYY-MM-DD_nvr{int}_ch{int}_HHMMSS.ext
#
# Example:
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
# Functions
# ============================================================================


def get_images(folder: Path) -> list[Path]:
    """Get supported images from one folder."""

    iterator = folder.rglob("*") if RECURSIVE_SEARCH else folder.glob("*")

    return sorted(
        path
        for path in iterator
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS
    )


def get_channel(image_path: Path) -> int | None:
    """Extract the channel number from an image filename."""

    match = FILE_PATTERN.fullmatch(image_path.stem)

    if match is None:
        return None

    return int(match.group("channel"))


def count_folder(
    folder: Path,
) -> tuple[Counter[int], int, int]:
    """Count channel values inside one folder."""

    channel_counts: Counter[int] = Counter()
    invalid_count = 0

    images = get_images(folder)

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

        channel_counts[channel] += 1

    return channel_counts, len(images), invalid_count


def print_table(
    split_counts: dict[str, Counter[int]],
) -> None:
    """Print channel distribution as a table."""

    all_channels = sorted(
        {
            channel
            for counts in split_counts.values()
            for channel in counts
        }
    )

    if not all_channels:
        logger.warning("No valid channel filenames were found.")
        return

    split_names = list(split_counts)

    headers = [
        "channel",
        *split_names,
        "total",
    ]

    rows: list[list[str]] = []

    for channel in all_channels:
        split_values = [
            split_counts[split].get(channel, 0)
            for split in split_names
        ]

        rows.append(
            [
                f"ch{channel}",
                *[str(value) for value in split_values],
                str(sum(split_values)),
            ]
        )

    column_widths = [
        max(
            len(headers[index]),
            max(len(row[index]) for row in rows),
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


def save_csv(
    split_counts: dict[str, Counter[int]],
) -> None:
    """Save channel distribution into a CSV file."""

    all_channels = sorted(
        {
            channel
            for counts in split_counts.values()
            for channel in counts
        }
    )

    split_names = list(split_counts)

    CSV_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with CSV_PATH.open(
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
                split_counts[split].get(channel, 0)
                for split in split_names
            ]

            writer.writerow(
                [
                    f"ch{channel}",
                    *split_values,
                    sum(split_values),
                ]
            )

    logger.info("CSV saved: %s", CSV_PATH)


def main() -> None:
    """Count channels across configured dataset splits."""

    if not DATASET_ROOT.exists():
        raise FileNotFoundError(
            f"Dataset root does not exist: {DATASET_ROOT}"
        )

    if not DATASET_ROOT.is_dir():
        raise NotADirectoryError(
            f"Dataset root is not a directory: {DATASET_ROOT}"
        )

    split_counts: dict[str, Counter[int]] = {}

    total_images = 0
    total_invalid = 0

    for split_name in SPLITS:
        split_path = DATASET_ROOT / split_name

        if not split_path.exists():
            logger.warning(
                "Split does not exist, skipping: %s",
                split_path,
            )
            continue

        if not split_path.is_dir():
            logger.warning(
                "Split is not a directory, skipping: %s",
                split_path,
            )
            continue

        counts, image_count, invalid_count = count_folder(
            split_path
        )

        split_counts[split_name] = counts
        total_images += image_count
        total_invalid += invalid_count

        valid_count = image_count - invalid_count

        logger.info(
            "Split '%s': images=%d, valid=%d, invalid=%d, channels=%d",
            split_name,
            image_count,
            valid_count,
            invalid_count,
            len(counts),
        )

        for channel in sorted(counts):
            logger.info(
                "Split '%s': ch%d=%d",
                split_name,
                channel,
                counts[channel],
            )

    if not split_counts:
        logger.warning("No valid dataset split folders were found.")
        return

    print_table(split_counts)

    logger.info(
        "Completed: images=%d, valid=%d, invalid=%d",
        total_images,
        total_images - total_invalid,
        total_invalid,
    )

    if SAVE_CSV:
        save_csv(split_counts)


if __name__ == "__main__":
    main()