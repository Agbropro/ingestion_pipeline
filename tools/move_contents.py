"""Move the contents of one directory into another directory."""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass
from pathlib import Path

SOURCE_DIR = Path(
    "/mnt/secondary/ingestion_pipeline/exports/"
    "nvr8_v001_balanced/images/val"
)
DEST_DIR = SOURCE_DIR / "images"
DRY_RUN = False
OVERWRITE = False

logging.basicConfig(
    level=logging.INFO,
    format=(
        "[%(asctime)s.%(msecs)03d] "
        "[%(levelname)s] [%(name)s] %(message)s"
    ),
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("MOVE_CONTENTS")


@dataclass(frozen=True, slots=True)
class MoveResult:
    """Store move operation totals."""

    moved: int
    skipped: int


def resolve_path(path: Path) -> Path:
    """Return a normalized absolute path."""

    return path.expanduser().resolve(strict=False)


def get_entries(source: Path, destination: Path) -> list[Path]:
    """Get source entries without selecting a nested destination."""

    return sorted(
        (entry for entry in source.iterdir() if entry != destination),
        key=lambda entry: entry.name,
    )


def validate_paths(source: Path, destination: Path) -> None:
    """Validate source and destination paths."""

    if not source.exists():
        raise FileNotFoundError(f"Source directory does not exist: {source}")
    if not source.is_dir():
        raise NotADirectoryError(f"Source path is not a directory: {source}")
    if source == destination:
        raise ValueError("Source and destination directories must differ.")
    if destination.exists() and not destination.is_dir():
        raise NotADirectoryError(
            f"Destination path is not a directory: {destination}"
        )
    if destination.is_relative_to(source) and destination.parent != source:
        raise ValueError(
            "A destination inside the source must be a direct child directory."
        )


def get_conflicts(entries: list[Path], destination: Path) -> list[str]:
    """Get names that already exist in the destination."""

    return [
        entry.name
        for entry in entries
        if (destination / entry.name).exists()
        or (destination / entry.name).is_symlink()
    ]


def remove_entry(path: Path) -> None:
    """Remove one conflicting destination entry."""

    if path.is_dir() and not path.is_symlink():
        shutil.rmtree(path)
        return
    path.unlink()


def move_contents(
    source_dir: Path,
    dest_dir: Path,
    *,
    dry_run: bool = False,
    overwrite: bool = False,
) -> MoveResult:
    """Move all direct source entries into a destination directory."""

    source = resolve_path(source_dir)
    destination = resolve_path(dest_dir)
    validate_paths(source, destination)
    entries = get_entries(source, destination)
    conflicts = get_conflicts(entries, destination)
    if conflicts and not overwrite:
        names = ", ".join(conflicts[:5])
        suffix = " ..." if len(conflicts) > 5 else ""
        raise FileExistsError(
            f"Destination contains {len(conflicts)} conflicting entries: "
            f"{names}{suffix}"
        )

    logger.info(
        "Moving entries source=%s destination=%s count=%d dry_run=%s",
        source,
        destination,
        len(entries),
        dry_run,
    )
    if dry_run:
        for entry in entries:
            logger.info("Would move %s", entry)
        return MoveResult(moved=0, skipped=len(entries))

    destination.mkdir(parents=True, exist_ok=True)
    moved = 0
    for entry in entries:
        target = destination / entry.name
        if target.exists() or target.is_symlink():
            remove_entry(target)
        shutil.move(str(entry), str(target))
        moved += 1
    return MoveResult(moved=moved, skipped=0)


def main() -> None:
    """Run the configured move operation."""

    result = move_contents(
        SOURCE_DIR,
        DEST_DIR,
        dry_run=DRY_RUN,
        overwrite=OVERWRITE,
    )
    logger.info("Move complete moved=%d skipped=%d", result.moved, result.skipped)


if __name__ == "__main__":
    main()
