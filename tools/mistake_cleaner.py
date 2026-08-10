"""Remove mistakenly copied YOLO samples by comparing with a reference split."""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass
from pathlib import Path

REFERENCE_IMAGE_DIR = Path(
    "/mnt/secondary/ingestion_pipeline/training_data/sprint11_myjangum/images/train"
)
TARGET_IMAGE_DIR = Path(
    "/mnt/secondary/ingestion_pipeline/training_data/sprint11_myjangum/images/train"
)
TARGET_LABEL_DIR = Path(
    "/mnt/secondary/ingestion_pipeline/training_data/sprint11_myjangum/labels/train"
)
RECURSIVE = False
REQUIRE_HASH_MATCH = True
DRY_RUN = True

IMAGE_EXTENSIONS = {".bmp", ".jpeg", ".jpg", ".png", ".tif", ".tiff", ".webp"}
HASH_CHUNK_SIZE = 1024 * 1024

logging.basicConfig(
    level=logging.INFO,
    format="[%(asctime)s.%(msecs)03d] [%(levelname)s] [%(name)s] %(message)s",
    datefmt="%Y-%m-%d] [%H:%M:%S",
)
logger = logging.getLogger("MISTAKE_CLEANER")


@dataclass(frozen=True, slots=True)
class CleanResult:
    """Store cleanup totals."""

    matched: int
    deleted: int
    hash_mismatches: int
    missing_labels: int


def file_hash(path: Path) -> str:
    """Calculate a file SHA-256 hash without loading it into memory."""

    digest = hashlib.sha256()
    with path.open("rb") as file_handle:
        while chunk := file_handle.read(HASH_CHUNK_SIZE):
            digest.update(chunk)
    return digest.hexdigest()


def validate_paths(reference_dir: Path, target_dir: Path, label_dir: Path) -> None:
    """Validate cleanup directories and their separation."""

    for path in (reference_dir, target_dir, label_dir):
        if not path.is_dir():
            raise NotADirectoryError(path)

    reference_path = reference_dir.resolve()
    target_path = target_dir.resolve()
    if reference_path == target_path:
        raise ValueError("Reference and target image directories must differ")
    if target_path == label_dir.resolve():
        raise ValueError("Target image and label directories must differ")


def clean_mistakes(
    reference_dir: Path,
    target_dir: Path,
    label_dir: Path,
    *,
    recursive: bool = False,
    require_hash: bool = True,
    dry_run: bool = True,
) -> CleanResult:
    """Delete target samples also present in a reference directory."""

    validate_paths(reference_dir, target_dir, label_dir)
    iterator = reference_dir.rglob("*") if recursive else reference_dir.glob("*")
    reference_images = sorted(
        path
        for path in iterator
        if path.is_file()
        and not path.is_symlink()
        and path.suffix.lower() in IMAGE_EXTENSIONS
    )

    matched = 0
    deleted = 0
    hash_mismatches = 0
    missing_labels = 0
    for reference_image in reference_images:
        relative_path = reference_image.relative_to(reference_dir)
        target_image = target_dir / relative_path
        if not target_image.is_file() or target_image.is_symlink():
            continue

        matched += 1
        if require_hash and file_hash(reference_image) != file_hash(target_image):
            hash_mismatches += 1
            logger.warning("Same name but different content, keeping: %s", target_image)
            continue

        target_label = (label_dir / relative_path).with_suffix(".txt")
        if dry_run:
            logger.info("Would delete image: %s", target_image)
            if target_label.is_file():
                logger.info("Would delete label: %s", target_label)
            else:
                missing_labels += 1
                logger.warning("Matching target label not found: %s", target_label)
            continue

        target_image.unlink()
        logger.info("Deleted image: %s", target_image)
        try:
            target_label.unlink()
            logger.info("Deleted label: %s", target_label)
        except FileNotFoundError:
            missing_labels += 1
            logger.warning("Matching target label not found: %s", target_label)
        deleted += 1

    return CleanResult(matched, deleted, hash_mismatches, missing_labels)


def main() -> None:
    """Run the configured mistaken-copy cleanup."""

    result = clean_mistakes(
        REFERENCE_IMAGE_DIR,
        TARGET_IMAGE_DIR,
        TARGET_LABEL_DIR,
        recursive=RECURSIVE,
        require_hash=REQUIRE_HASH_MATCH,
        dry_run=DRY_RUN,
    )
    logger.info(
        "Finished: matched=%d deleted=%d hash_mismatches=%d "
        "missing_labels=%d dry_run=%s",
        result.matched,
        result.deleted,
        result.hash_mismatches,
        result.missing_labels,
        DRY_RUN,
    )


if __name__ == "__main__":
    main()
