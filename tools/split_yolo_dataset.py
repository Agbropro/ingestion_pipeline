"""Split flat YOLO image-label datasets into train, validation, and test sets."""

from __future__ import annotations

import logging
import random
import shutil
from dataclasses import dataclass
from pathlib import Path


# ============================================================================
# Configuration
# ============================================================================

# Each source must contain an images/ folder and a labels/ folder.
SOURCE_ROOTS = (
    #Path("/mnt/secondary/tools/manual_image_sorter/annotate/nvr4"),
    Path("/mnt/secondary/tools/manual_image_sorter/annotate/nvr8"),
)

DEST_ROOT = Path(
    "/mnt/secondary/ingestion_pipeline/exports/1_3_0_nvr8_v001"
)

SPLIT_RATIOS = {
    "train": 0.80,
    "val": 0.10,
    "test": 0.10,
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

RANDOM_SEED = 42
RECURSIVE_SEARCH = True
REQUIRE_LABEL = True
OVERWRITE = False

# Preview without copying. Change to False when the plan looks correct.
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

logger = logging.getLogger("YOLO_SPLITTER")


@dataclass(frozen=True, slots=True)
class SamplePair:
    """Store one image and its matching YOLO label."""

    image: Path
    label: Path | None


@dataclass(frozen=True, slots=True)
class CopyTask:
    """Store one coordinated image-label copy."""

    pair: SamplePair
    image_target: Path
    label_target: Path | None
    split: str


def validate_cfg() -> None:
    """Validate configured paths and split ratios."""

    if not SOURCE_ROOTS:
        raise ValueError("SOURCE_ROOTS cannot be empty")
    for source_root in SOURCE_ROOTS:
        if not (source_root / "images").is_dir():
            raise NotADirectoryError(source_root / "images")
        if not (source_root / "labels").is_dir():
            raise NotADirectoryError(source_root / "labels")
        if DEST_ROOT.resolve() == source_root.resolve():
            raise ValueError("Destination cannot equal a source root")
        if source_root.resolve() in DEST_ROOT.resolve().parents:
            raise ValueError("Destination cannot be inside a source root")

    expected = {"train", "val", "test"}
    if set(SPLIT_RATIOS) != expected:
        raise ValueError("SPLIT_RATIOS must contain train, val, and test")
    if any(ratio < 0 or ratio > 1 for ratio in SPLIT_RATIOS.values()):
        raise ValueError("Every split ratio must be between zero and one")
    if abs(sum(SPLIT_RATIOS.values()) - 1.0) > 1e-9:
        raise ValueError("Split ratios must add up to 1.0")


def get_images(image_root: Path) -> list[Path]:
    """Find supported source images."""

    iterator = (
        image_root.rglob("*")
        if RECURSIVE_SEARCH
        else image_root.glob("*")
    )
    return sorted(
        path
        for path in iterator
        if path.is_file()
        and not path.is_symlink()
        and path.suffix.lower() in IMAGE_EXTS
    )


def load_pairs() -> list[SamplePair]:
    """Load image-label pairs from all configured sources."""

    pairs: list[SamplePair] = []
    missing: list[Path] = []
    for source_root in SOURCE_ROOTS:
        image_root = source_root / "images"
        label_root = source_root / "labels"
        images = get_images(image_root)
        logger.info("Found source=%s images=%d", source_root, len(images))
        for image in images:
            relative = image.relative_to(image_root)
            label = (label_root / relative).with_suffix(".txt")
            if label.is_file():
                pairs.append(SamplePair(image, label))
                continue
            missing.append(label)
            if not REQUIRE_LABEL:
                pairs.append(SamplePair(image, None))

    if missing and REQUIRE_LABEL:
        examples = ", ".join(str(path) for path in missing[:5])
        raise FileNotFoundError(
            f"Found {len(missing)} images without labels: {examples}"
        )
    for label in missing:
        logger.warning("Matching label not found: %s", label)
    return pairs


def split_counts(total: int) -> dict[str, int]:
    """Allocate exact counts using configured proportions."""

    raw = {
        split: total * ratio
        for split, ratio in SPLIT_RATIOS.items()
    }
    counts = {split: int(value) for split, value in raw.items()}
    remaining = total - sum(counts.values())
    order = sorted(
        raw,
        key=lambda split: (raw[split] - counts[split], split),
        reverse=True,
    )
    for split in order[:remaining]:
        counts[split] += 1
    return counts


def assign_splits(pairs: list[SamplePair]) -> dict[str, list[SamplePair]]:
    """Assign every pair to one deterministic random split."""

    shuffled = list(pairs)
    random.Random(RANDOM_SEED).shuffle(shuffled)
    counts = split_counts(len(shuffled))
    assigned: dict[str, list[SamplePair]] = {}
    start = 0
    for split in ("train", "val", "test"):
        end = start + counts[split]
        assigned[split] = shuffled[start:end]
        start = end
    return assigned


def build_tasks(
    assignments: dict[str, list[SamplePair]],
) -> list[CopyTask]:
    """Build and validate destination copy tasks."""

    tasks: list[CopyTask] = []
    image_targets: set[Path] = set()
    label_targets: set[Path] = set()
    for split, pairs in assignments.items():
        for pair in pairs:
            image_target = DEST_ROOT / "images" / split / pair.image.name
            label_target = (
                DEST_ROOT / "labels" / split / f"{pair.image.stem}.txt"
                if pair.label is not None
                else None
            )
            if image_target in image_targets:
                raise FileExistsError(
                    f"Duplicate image filename across sources: {image_target.name}"
                )
            if label_target is not None and label_target in label_targets:
                raise FileExistsError(
                    f"Duplicate label filename across sources: {label_target.name}"
                )
            image_targets.add(image_target)
            if label_target is not None:
                label_targets.add(label_target)
            tasks.append(CopyTask(pair, image_target, label_target, split))

    if not OVERWRITE:
        conflicts = [
            target
            for task in tasks
            for target in (task.image_target, task.label_target)
            if target is not None and target.exists()
        ]
        if conflicts:
            raise FileExistsError(f"Destination already exists: {conflicts[0]}")
    return tasks


def copy_file(source: Path, target: Path) -> None:
    """Copy one file according to overwrite policy."""

    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and OVERWRITE:
        target.unlink()
    shutil.copy2(source, target)


def copy_tasks(tasks: list[CopyTask]) -> None:
    """Copy all planned image-label pairs."""

    for task in tasks:
        logger.info(
            "%s image: %s -> %s",
            "Would copy" if DRY_RUN else "Copying",
            task.pair.image,
            task.image_target,
        )
        if DRY_RUN:
            continue
        copy_file(task.pair.image, task.image_target)
        if task.pair.label is not None and task.label_target is not None:
            copy_file(task.pair.label, task.label_target)


def main() -> None:
    """Split and copy the configured YOLO datasets."""

    validate_cfg()
    pairs = load_pairs()
    assignments = assign_splits(pairs)
    tasks = build_tasks(assignments)
    for split, samples in assignments.items():
        logger.info("Split %s: %d samples", split, len(samples))
    logger.info("Total samples: %d dry_run=%s", len(pairs), DRY_RUN)
    copy_tasks(tasks)
    logger.info(
        "%s: %d image-label pairs",
        "Dry run complete" if DRY_RUN else "Copy complete",
        len(tasks),
    )


if __name__ == "__main__":
    main()
