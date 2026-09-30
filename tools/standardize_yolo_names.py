"""Standardize YOLO image names and matching label names."""

from __future__ import annotations

import logging
import re
import uuid
from dataclasses import dataclass
from pathlib import Path


# ============================================================================
# Configuration
# ============================================================================

DATASET_ROOT = Path(
    "/mnt/secondary/ingestion_pipeline/exports/1_3_0_nvr4_v001"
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

# Search inside nested directories while preserving their relative structure.
RECURSIVE_SEARCH = True

# Stop before renaming when an image has no corresponding TXT label.
REQUIRE_LABEL = False

# Preview every rename without changing files. Set to False after inspection.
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

logger = logging.getLogger("NAME_STANDARDIZER")


# Match the NVR, channel, and time portion anywhere in the source stem.
SOURCE_PATTERN = re.compile(
    r"(?:^|_)"
    r"nvr(?P<nvr>\d+)"
    r"_ch(?P<channel>\d+)"
    r"_(?P<time>\d{6})"
    r"(?:_\d+)?$",
    re.IGNORECASE,
)


@dataclass(frozen=True, slots=True)
class RenameItem:
    """Store one coordinated image and label rename."""

    image_source: Path
    image_target: Path
    label_source: Path | None
    label_target: Path | None


@dataclass(frozen=True, slots=True)
class TempMove:
    """Store one temporary two-phase filesystem move."""

    source: Path
    temporary: Path
    target: Path


def get_images(folder: Path) -> list[Path]:
    """Find supported images in one split."""

    iterator = folder.rglob("*") if RECURSIVE_SEARCH else folder.glob("*")
    return sorted(
        path
        for path in iterator
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS
    )


def canonical_stem(path: Path) -> str | None:
    """Build the standard stem from a source image name."""

    match = SOURCE_PATTERN.search(path.stem)
    if match is None:
        return None
    return (
        f"nvr{int(match.group('nvr'))}"
        f"_ch{int(match.group('channel'))}"
        f"_{match.group('time')}"
    )


def label_path(
    image_path: Path,
    image_root: Path,
    label_root: Path,
) -> Path:
    """Resolve the YOLO label corresponding to an image."""

    relative = image_path.relative_to(image_root)
    return (label_root / relative).with_suffix(".txt")


def target_free(
    image_target: Path,
    label_target: Path | None,
    movable_images: set[Path],
    movable_labels: set[Path],
    reserved_images: set[Path],
    reserved_labels: set[Path],
) -> bool:
    """Return whether coordinated target paths are available."""

    image_blocked = (
        image_target in reserved_images
        or image_target.exists() and image_target not in movable_images
    )
    if image_blocked:
        return False
    if label_target is None:
        return True
    return not (
        label_target in reserved_labels
        or label_target.exists() and label_target not in movable_labels
    )


def choose_target(
    image_path: Path,
    base_stem: str,
    image_root: Path,
    label_root: Path,
    has_label: bool,
    movable_images: set[Path],
    movable_labels: set[Path],
    reserved_images: set[Path],
    reserved_labels: set[Path],
) -> tuple[Path, Path | None]:
    """Choose a unique canonical image and label target."""

    duplicate_index = 0
    while True:
        suffix = f"_{duplicate_index}"
        target_name = f"{base_stem}{suffix}{image_path.suffix.lower()}"
        image_target = image_path.with_name(target_name)
        target_label = (
            label_path(image_target, image_root, label_root)
            if has_label
            else None
        )
        if target_free(
            image_target,
            target_label,
            movable_images,
            movable_labels,
            reserved_images,
            reserved_labels,
        ):
            return image_target, target_label
        duplicate_index += 1


def plan_split(split: str) -> tuple[list[RenameItem], int]:
    """Plan coordinated renames for one dataset split."""

    image_root = DATASET_ROOT / "images" / split
    label_root = DATASET_ROOT / "labels" / split
    if not image_root.is_dir():
        logger.warning("Image split does not exist, skipping: %s", image_root)
        return [], 0

    images = get_images(image_root)
    parsed = [(image, canonical_stem(image)) for image in images]
    invalid = [image for image, stem in parsed if stem is None]
    for image in invalid:
        logger.warning("Unrecognized filename, skipping: %s", image)

    sources = [(image, stem) for image, stem in parsed if stem is not None]
    movable_images = {image for image, _ in sources}
    source_labels = {
        image: label_path(image, image_root, label_root)
        for image, _ in sources
    }
    movable_labels = {
        label for label in source_labels.values() if label.is_file()
    }
    missing = [image for image, label in source_labels.items() if not label.is_file()]
    if missing and REQUIRE_LABEL:
        examples = ", ".join(str(path) for path in missing[:5])
        raise FileNotFoundError(
            f"Split {split} has {len(missing)} images without labels: {examples}"
        )
    for image in missing:
        logger.warning("Matching label not found: %s", image)

    reserved_images: set[Path] = set()
    reserved_labels: set[Path] = set()
    planned: list[RenameItem] = []
    for image, stem in sources:
        source_label = source_labels[image]
        has_label = source_label.is_file()
        image_target, target_label = choose_target(
            image,
            stem,
            image_root,
            label_root,
            has_label,
            movable_images,
            movable_labels,
            reserved_images,
            reserved_labels,
        )
        reserved_images.add(image_target)
        if target_label is not None:
            reserved_labels.add(target_label)
        planned.append(
            RenameItem(
                image_source=image,
                image_target=image_target,
                label_source=source_label if has_label else None,
                label_target=target_label,
            )
        )
    return planned, len(invalid)


def make_moves(items: list[RenameItem]) -> list[TempMove]:
    """Create temporary moves for changed image and label paths."""

    moves: list[TempMove] = []
    for item in items:
        pairs = [(item.image_source, item.image_target)]
        if item.label_source is not None and item.label_target is not None:
            pairs.append((item.label_source, item.label_target))
        for source, target in pairs:
            if source == target:
                continue
            temporary = source.with_name(f".{source.name}.{uuid.uuid4().hex}.rename")
            moves.append(TempMove(source, temporary, target))
    return moves


def apply_moves(moves: list[TempMove]) -> None:
    """Apply planned renames without overwriting existing files."""

    staged: list[TempMove] = []
    try:
        for move in moves:
            move.source.rename(move.temporary)
            staged.append(move)
        for move in moves:
            move.target.parent.mkdir(parents=True, exist_ok=True)
            move.temporary.rename(move.target)
    except OSError:
        for move in reversed(staged):
            if move.temporary.exists() and not move.source.exists():
                move.temporary.rename(move.source)
        raise


def main() -> None:
    """Standardize configured YOLO image and label filenames."""

    if not DATASET_ROOT.is_dir():
        raise NotADirectoryError(f"Dataset root does not exist: {DATASET_ROOT}")

    all_items: list[RenameItem] = []
    invalid_count = 0
    for split in SPLITS:
        items, invalid = plan_split(split)
        all_items.extend(items)
        invalid_count += invalid

    moves = make_moves(all_items)
    logger.info(
        "Planned files=%d renames=%d invalid_images=%d dry_run=%s",
        len(all_items),
        len(moves),
        invalid_count,
        DRY_RUN,
    )
    for move in moves:
        logger.info("%s -> %s", move.source, move.target)

    if DRY_RUN:
        logger.info("Dry run complete; no files were changed")
        return

    apply_moves(moves)
    logger.info("Rename complete: %d files renamed", len(moves))


if __name__ == "__main__":
    main()
