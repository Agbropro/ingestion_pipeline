"""Move event images selected by use case, IP address, and date range."""

from __future__ import annotations

import errno
import logging
import os
import shutil
import time
import uuid
from collections.abc import Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import date, timedelta
from pathlib import Path
from typing import Literal

import yaml  # type: ignore[import-untyped]
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator

CONFIG_PATH = Path(__file__).with_name("event_move.yaml")
LOGGER = logging.getLogger("EVENT_MOVE")


class ToolModel(BaseModel):
    """Reject unknown tool configuration fields."""

    model_config = ConfigDict(extra="forbid")


class MoveJob(ToolModel):
    """Select one use-case and IP date range."""

    usecase: str = Field(min_length=1)
    ip: str = Field(min_length=1)
    start_date: date
    end_date: date

    @field_validator("usecase", "ip")
    @classmethod
    def validate_name(cls, value: str) -> str:
        """Reject path separators and traversal components."""

        if value in {".", ".."} or "/" in value or "\\" in value:
            raise ValueError("usecase and ip must be single directory names")
        return value


class MoveConfig(ToolModel):
    """Configure bounded event image moves."""

    source_root: Path
    destination_root: Path
    jobs: list[MoveJob] = Field(min_length=1)
    extensions: list[str] = Field(min_length=1)
    preserve_structure: bool = True
    worker_count: int = Field(default=1, ge=1, le=16)
    queue_size: int = Field(default=32, ge=1, le=1024)
    progress_interval: int = Field(default=500, ge=1)
    overwrite: bool = False
    dry_run: bool = True
    cleanup_empty_dirs: bool = True
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"

    @field_validator("extensions")
    @classmethod
    def validate_exts(cls, values: list[str]) -> list[str]:
        """Normalize configured image extensions."""

        normalized = []
        for value in values:
            extension = value.lower()
            if not extension.startswith("."):
                raise ValueError("extensions must start with a dot")
            normalized.append(extension)
        return sorted(set(normalized))


@dataclass(frozen=True, slots=True)
class MoveTask:
    """Describe one source and destination image pair."""

    source: Path
    destination: Path
    size: int


@dataclass(frozen=True, slots=True)
class FileResult:
    """Describe one attempted file move."""

    status: Literal["moved", "planned", "skipped", "failed"]
    size: int = 0


@dataclass(frozen=True, slots=True)
class MoveResult:
    """Store complete move operation totals."""

    moved: int = 0
    planned: int = 0
    skipped: int = 0
    failed: int = 0
    bytes_moved: int = 0


def configure_logs(level: str) -> None:
    """Configure structured tool logging."""

    logging.basicConfig(
        level=getattr(logging, level),
        format=("[%(asctime)s.%(msecs)03d] [%(levelname)s] [%(name)s] %(message)s"),
        datefmt="%Y-%m-%d] [%H:%M:%S",
        force=True,
    )


def load_config(path: Path = CONFIG_PATH) -> MoveConfig:
    """Load and validate the standalone YAML configuration."""

    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ValueError(f"Unable to read configuration: {path}") from exc
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid YAML configuration: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError("Configuration root must be a mapping")
    try:
        config = MoveConfig.model_validate(raw)
    except ValidationError as exc:
        raise ValueError(f"Invalid event move configuration:\n{exc}") from exc
    source = config.source_root.expanduser().resolve(strict=False)
    destination = config.destination_root.expanduser().resolve(strict=False)
    validate_roots(source, destination)
    for job in config.jobs:
        if job.start_date > job.end_date:
            raise ValueError(
                f"start_date must not exceed end_date for {job.usecase}/{job.ip}"
            )
    return config.model_copy(
        update={"source_root": source, "destination_root": destination}
    )


def validate_roots(source: Path, destination: Path) -> None:
    """Reject missing, identical, or overlapping roots."""

    if not source.exists():
        raise FileNotFoundError(f"Source root does not exist: {source}")
    if not source.is_dir():
        raise NotADirectoryError(f"Source root is not a directory: {source}")
    if source == destination:
        raise ValueError("Source and destination roots must differ")
    if source.is_relative_to(destination) or destination.is_relative_to(source):
        raise ValueError("Source and destination roots must not overlap")
    if destination.exists() and not destination.is_dir():
        raise NotADirectoryError(f"Destination root is not a directory: {destination}")


def iter_dates(job: MoveJob) -> Iterator[date]:
    """Yield every configured date inclusively."""

    current = job.start_date
    while current <= job.end_date:
        yield current
        current += timedelta(days=1)


def get_sources(config: MoveConfig) -> list[tuple[Path, Path]]:
    """Resolve existing source and destination date directories."""

    directories: list[tuple[Path, Path]] = []
    seen: set[Path] = set()
    for job in config.jobs:
        source_base = config.source_root / job.usecase / job.ip
        destination_base = config.destination_root / job.usecase / job.ip
        if not source_base.is_dir():
            LOGGER.warning("Source selection does not exist: %s", source_base)
            continue
        for selected_date in iter_dates(job):
            name = selected_date.isoformat()
            source_date = source_base / name
            if source_date in seen or not source_date.is_dir():
                continue
            if source_date.is_symlink():
                LOGGER.warning("Skipping symbolic-link date directory: %s", source_date)
                continue
            seen.add(source_date)
            directories.append((source_date, destination_base / name))
    return directories


def scan_files(
    directories: list[tuple[Path, Path]],
    config: MoveConfig,
) -> Iterator[MoveTask]:
    """Stream supported images from selected date directories."""

    extensions = set(config.extensions)
    for source_date, destination_date in directories:
        for root, child_names, file_names in os.walk(
            source_date,
            topdown=True,
            followlinks=False,
        ):
            root_path = Path(root)
            child_names[:] = sorted(
                name for name in child_names if not (root_path / name).is_symlink()
            )
            for file_name in sorted(file_names):
                source = root_path / file_name
                if source.is_symlink() or source.suffix.lower() not in extensions:
                    continue
                relative = source.relative_to(source_date)
                target_name = relative if config.preserve_structure else Path(file_name)
                yield MoveTask(
                    source=source,
                    destination=destination_date / target_name,
                    size=source.stat().st_size,
                )


def move_file(task: MoveTask, config: MoveConfig) -> FileResult:
    """Move one image atomically or copy it safely across filesystems."""

    destination = task.destination
    if destination.exists() and not config.overwrite:
        LOGGER.warning("Destination exists; keeping source: %s", destination)
        return FileResult("skipped")
    if config.dry_run:
        LOGGER.debug("Would move %s to %s", task.source, destination)
        return FileResult("planned", task.size)
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        if config.overwrite:
            os.replace(task.source, destination)
        else:
            os.rename(task.source, destination)
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            LOGGER.error("Unable to move %s: %s", task.source, exc)
            return FileResult("failed")
        return copy_file(task, config.overwrite)
    return FileResult("moved", task.size)


def copy_file(task: MoveTask, overwrite: bool) -> FileResult:
    """Copy then delete one image when roots use different filesystems."""

    destination = task.destination
    temporary = destination.with_name(f".{destination.name}.{uuid.uuid4().hex}.partial")
    try:
        shutil.copy2(task.source, temporary)
        if temporary.stat().st_size != task.size:
            raise OSError("copied file size does not match source")
        if destination.exists() and not overwrite:
            temporary.unlink()
            LOGGER.warning("Destination appeared; keeping source: %s", destination)
            return FileResult("skipped")
        if overwrite:
            os.replace(temporary, destination)
        else:
            os.rename(temporary, destination)
        task.source.unlink()
    except OSError as exc:
        if temporary.exists():
            temporary.unlink()
        LOGGER.error("Unable to copy and remove %s: %s", task.source, exc)
        return FileResult("failed")
    return FileResult("moved", task.size)


def add_result(total: MoveResult, result: FileResult) -> MoveResult:
    """Add one file result to operation totals."""

    return MoveResult(
        moved=total.moved + (result.status == "moved"),
        planned=total.planned + (result.status == "planned"),
        skipped=total.skipped + (result.status == "skipped"),
        failed=total.failed + (result.status == "failed"),
        bytes_moved=total.bytes_moved + result.size,
    )


def log_progress(total: MoveResult, started: float) -> None:
    """Log bounded move throughput."""

    completed = total.moved + total.planned + total.skipped + total.failed
    elapsed = max(time.perf_counter() - started, 0.001)
    LOGGER.info(
        "Progress completed=%d moved=%d planned=%d skipped=%d failed=%d "
        "rate=%.1f files/s throughput=%.1f MiB/s",
        completed,
        total.moved,
        total.planned,
        total.skipped,
        total.failed,
        completed / elapsed,
        total.bytes_moved / elapsed / 1024**2,
    )


def run_moves(config: MoveConfig) -> tuple[MoveResult, list[Path]]:
    """Run bounded concurrent moves for all selected jobs."""

    directories = get_sources(config)
    LOGGER.info(
        "Selected %d date directories source=%s destination=%s dry_run=%s",
        len(directories),
        config.source_root,
        config.destination_root,
        config.dry_run,
    )
    result = MoveResult()
    started = time.perf_counter()
    pending: dict[Future[FileResult], Path] = {}
    reserved: set[Path] = set()
    with ThreadPoolExecutor(
        max_workers=config.worker_count,
        thread_name_prefix="event-move",
    ) as executor:
        for task in scan_files(directories, config):
            while len(pending) >= config.queue_size:
                result = collect_done(pending, reserved, result, config, started)
            if task.destination in reserved:
                LOGGER.warning(
                    "Duplicate destination in active queue: %s", task.destination
                )
                result = add_result(result, FileResult("skipped"))
                continue
            reserved.add(task.destination)
            pending[executor.submit(move_file, task, config)] = task.destination
        while pending:
            result = collect_done(pending, reserved, result, config, started)
    log_progress(result, started)
    return result, [source for source, _ in directories]


def collect_done(
    pending: dict[Future[FileResult], Path],
    reserved: set[Path],
    total: MoveResult,
    config: MoveConfig,
    started: float,
) -> MoveResult:
    """Collect at least one completed bounded move."""

    done, _ = wait(pending, return_when=FIRST_COMPLETED)
    for future in done:
        reserved.remove(pending.pop(future))
        try:
            result = future.result()
        except Exception as exc:
            LOGGER.exception("Unexpected move worker failure: %s", exc)
            result = FileResult("failed")
        total = add_result(total, result)
        completed = total.moved + total.planned + total.skipped + total.failed
        if completed % config.progress_interval == 0:
            log_progress(total, started)
    return total


def cleanup_dirs(directories: list[Path]) -> int:
    """Remove directories left empty after successful moves."""

    removed = 0
    for source_date in directories:
        for root, _, _ in os.walk(source_date, topdown=False, followlinks=False):
            path = Path(root)
            try:
                path.rmdir()
            except OSError:
                continue
            removed += 1
    return removed


def main() -> int:
    """Load configuration and move the selected event images."""

    try:
        config = load_config()
    except (OSError, ValueError) as exc:
        configure_logs("INFO")
        LOGGER.critical("Startup failed: %s", exc)
        return 1
    configure_logs(config.log_level)
    try:
        result, directories = run_moves(config)
        removed_dirs = 0
        if config.cleanup_empty_dirs and not config.dry_run:
            removed_dirs = cleanup_dirs(directories)
    except (OSError, ValueError) as exc:
        LOGGER.exception("Event image move failed: %s", exc)
        return 1
    LOGGER.info(
        "Finished moved=%d planned=%d skipped=%d failed=%d empty_dirs_removed=%d",
        result.moved,
        result.planned,
        result.skipped,
        result.failed,
        removed_dirs,
    )
    return 1 if result.failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
