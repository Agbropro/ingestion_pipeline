"""Filesystem discovery integration tests."""

import logging
from pathlib import Path

import pytest

from src.infrastructure.filesystem import ImageDiscovery
from tests.conftest import make_config, make_image


def test_discovery_filters(tmp_path: Path) -> None:
    """Discover nested images while applying exclusions."""

    config = make_config(tmp_path)
    root = config.source.root_path
    make_image(root / "images" / "a.jpg")
    make_image(root / "images" / "nested" / "b.png", "blue")
    make_image(root / "images" / "skip" / "c.jpg", "green")
    (root / "images" / "note.txt").write_text("ignore", encoding="utf-8")
    config.source.exclude_paths = [Path("images/skip")]
    items = list(ImageDiscovery(config.source, config.project.task).scan_files())
    assert [item.relative_path.as_posix() for item in items] == [
        "images/a.jpg",
        "images/nested/b.png",
    ]


def test_duplicate_hash(tmp_path: Path) -> None:
    """Suppress duplicate media content."""

    config = make_config(tmp_path)
    first = config.source.root_path / "images" / "a.jpg"
    second = config.source.root_path / "images" / "b.jpg"
    make_image(first)
    second.write_bytes(first.read_bytes())
    items = list(ImageDiscovery(config.source, config.project.task).scan_files())
    assert len(items) == 1


def test_multiple_children(tmp_path: Path) -> None:
    """Discover several configured folders in one scan."""

    config = make_config(tmp_path)
    config.source.child_paths = [
        Path("data/A"),
        Path("data/B"),
        Path("data/C"),
    ]
    root = config.source.root_path
    make_image(root / "data" / "A" / "a.jpg", "red")
    make_image(root / "data" / "B" / "b.jpg", "green")
    make_image(root / "data" / "C" / "c.jpg", "blue")
    items = list(ImageDiscovery(config.source, config.project.task).scan_files())
    assert [item.relative_path.as_posix() for item in items] == [
        "data/A/a.jpg",
        "data/B/b.jpg",
        "data/C/c.jpg",
    ]


def test_symlink_policy(tmp_path: Path) -> None:
    """Ignore source symlinks by default."""

    config = make_config(tmp_path)
    first = config.source.root_path / "images" / "a.jpg"
    make_image(first)
    link = config.source.root_path / "images" / "link.jpg"
    link.symlink_to(first)
    items = list(ImageDiscovery(config.source, config.project.task).scan_files())
    assert len(items) == 1


def test_registered_skip(tmp_path: Path) -> None:
    """Skip hashing a source path already stored in SQLite."""

    config = make_config(tmp_path)
    image = config.source.root_path / "images" / "a.jpg"
    make_image(image)
    discovery = ImageDiscovery(
        config.source,
        config.project.task,
        workers=2,
        known_paths=lambda: {image.resolve()},
    )
    assert list(discovery.scan_files()) == []


def test_progress_log(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Log bounded progress during parallel discovery."""

    config = make_config(tmp_path)
    root = config.source.root_path
    make_image(root / "images" / "a.jpg", "red")
    make_image(root / "images" / "b.jpg", "blue")
    discovery = ImageDiscovery(
        config.source,
        config.project.task,
        workers=2,
        log_interval=1,
    )
    with caplog.at_level(logging.INFO, logger="DISCOVERY"):
        assert len(list(discovery.scan_files())) == 2
    assert "Discovery progress: examined=1" in caplog.text
    assert "Discovery finished: examined=2" in caplog.text
