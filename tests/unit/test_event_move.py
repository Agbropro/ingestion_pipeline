"""Test the configured event image date-range mover."""

import errno
import os
from datetime import date
from pathlib import Path

from tools.move_event_images import (
    MoveConfig,
    MoveJob,
    MoveTask,
    cleanup_dirs,
    move_file,
    run_moves,
)


def make_config(
    tmp_path: Path,
    *,
    dry_run: bool = False,
    preserve_structure: bool = True,
) -> MoveConfig:
    """Build deterministic mover configuration."""

    return MoveConfig(
        source_root=tmp_path / "source",
        destination_root=tmp_path / "destination",
        jobs=[
            MoveJob(
                usecase="intrusion",
                ip="192.168.1.10",
                start_date=date(2026, 6, 25),
                end_date=date(2026, 6, 26),
            )
        ],
        extensions=[".jpg", ".png"],
        preserve_structure=preserve_structure,
        worker_count=2,
        queue_size=2,
        progress_interval=1,
        overwrite=False,
        dry_run=dry_run,
        cleanup_empty_dirs=True,
    )


def test_moves_range(tmp_path: Path) -> None:
    """Move an inclusive date range while preserving child folders."""

    config = make_config(tmp_path)
    base = config.source_root / "intrusion" / "192.168.1.10"
    first = base / "2026-06-25" / "event_a" / "first.jpg"
    second = base / "2026-06-26" / "event_b" / "second.png"
    outside = base / "2026-06-27" / "event_c" / "outside.jpg"
    for path in (first, second, outside):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(path.name.encode())

    result, directories = run_moves(config)
    removed = cleanup_dirs(directories)

    assert result.moved == 2
    assert result.skipped == 0
    assert removed == 4
    assert not first.exists()
    assert not second.exists()
    assert outside.exists()
    assert (
        config.destination_root
        / "intrusion"
        / "192.168.1.10"
        / "2026-06-25"
        / "event_a"
        / "first.jpg"
    ).read_bytes() == b"first.jpg"


def test_dry_run(tmp_path: Path) -> None:
    """Plan selected images without changing either root."""

    config = make_config(tmp_path, dry_run=True)
    source = (
        config.source_root
        / "intrusion"
        / "192.168.1.10"
        / "2026-06-25"
        / "event"
        / "frame.jpg"
    )
    source.parent.mkdir(parents=True)
    source.write_bytes(b"image")

    result, _ = run_moves(config)

    assert result.planned == 1
    assert result.moved == 0
    assert source.exists()
    assert not config.destination_root.exists()


def test_flatten_conflict(tmp_path: Path) -> None:
    """Keep one source when flattened child names conflict."""

    config = make_config(tmp_path, preserve_structure=False)
    date_root = config.source_root / "intrusion" / "192.168.1.10" / "2026-06-25"
    for child in ("event_a", "event_b"):
        source = date_root / child / "frame.jpg"
        source.parent.mkdir(parents=True)
        source.write_bytes(child.encode())

    result, _ = run_moves(config)

    assert result.moved == 1
    assert result.skipped == 1
    remaining = list(date_root.rglob("frame.jpg"))
    assert len(remaining) == 1


def test_cross_device(tmp_path: Path, monkeypatch: object) -> None:
    """Copy then remove when an atomic rename crosses filesystems."""

    source = tmp_path / "source.jpg"
    destination = tmp_path / "destination" / "source.jpg"
    source.write_bytes(b"image")
    task = MoveTask(source, destination, source.stat().st_size)
    config = make_config(tmp_path)
    original_rename = os.rename

    def fake_rename(old: str | bytes | Path, new: str | bytes | Path) -> None:
        if Path(old) == source:
            raise OSError(errno.EXDEV, "cross-device link")
        original_rename(old, new)

    monkeypatch.setattr(os, "rename", fake_rename)  # type: ignore[attr-defined]

    result = move_file(task, config)

    assert result.status == "moved"
    assert not source.exists()
    assert destination.read_bytes() == b"image"
