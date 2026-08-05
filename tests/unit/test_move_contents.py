"""Test the directory content move tool."""

from pathlib import Path

import pytest

from tools.move_contents import move_contents


def test_moves_into_child(tmp_path: Path) -> None:
    """Move files and folders into a direct child directory."""

    source = tmp_path / "test"
    source.mkdir()
    (source / "frame.jpg").write_bytes(b"image")
    nested = source / "camera"
    nested.mkdir()
    (nested / "frame.txt").write_text("label", encoding="utf-8")

    result = move_contents(source, source / "images")

    assert result.moved == 2
    assert (source / "images" / "frame.jpg").read_bytes() == b"image"
    assert (source / "images" / "camera" / "frame.txt").read_text() == "label"


def test_dry_run(tmp_path: Path) -> None:
    """Keep source entries unchanged during a dry run."""

    source = tmp_path / "source"
    source.mkdir()
    item = source / "frame.jpg"
    item.write_bytes(b"image")

    result = move_contents(source, tmp_path / "destination", dry_run=True)

    assert result.moved == 0
    assert result.skipped == 1
    assert item.exists()
    assert not (tmp_path / "destination").exists()


def test_rejects_conflict(tmp_path: Path) -> None:
    """Reject name conflicts before moving any entries."""

    source = tmp_path / "source"
    destination = tmp_path / "destination"
    source.mkdir()
    destination.mkdir()
    (source / "same.jpg").write_bytes(b"new")
    (destination / "same.jpg").write_bytes(b"old")

    with pytest.raises(FileExistsError, match="conflicting entries"):
        move_contents(source, destination)

    assert (source / "same.jpg").read_bytes() == b"new"
    assert (destination / "same.jpg").read_bytes() == b"old"


def test_rejects_deep_child(tmp_path: Path) -> None:
    """Reject a deeply nested destination that could move into itself."""

    source = tmp_path / "source"
    source.mkdir()

    with pytest.raises(ValueError, match="direct child"):
        move_contents(source, source / "nested" / "images")
