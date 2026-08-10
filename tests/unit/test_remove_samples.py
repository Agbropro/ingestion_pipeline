"""Test paired image and YOLO label removal."""

from pathlib import Path

import pytest

from tools.remove_samples import remove_samples


def test_removes_pairs(tmp_path: Path) -> None:
    """Remove exactly the requested number of pairs."""

    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    for index in range(3):
        (images / f"frame_{index}.jpg").write_bytes(b"image")
        (labels / f"frame_{index}.txt").write_text("label", encoding="utf-8")

    result = remove_samples(images, labels, 2, seed=7, dry_run=False)

    assert result.removed == 2
    assert result.missing_labels == 0
    assert len(list(images.iterdir())) == 1
    assert len(list(labels.iterdir())) == 1
    assert next(images.iterdir()).stem == next(labels.iterdir()).stem


def test_keeps_dry_run(tmp_path: Path) -> None:
    """Keep files during a dry run."""

    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()
    image = images / "frame.jpg"
    label = labels / "frame.txt"
    image.write_bytes(b"image")
    label.write_text("label", encoding="utf-8")

    result = remove_samples(images, labels, 1)

    assert result.removed == 0
    assert image.exists()
    assert label.exists()


def test_rejects_oversample(tmp_path: Path) -> None:
    """Reject sampling more images than exist."""

    images = tmp_path / "images"
    labels = tmp_path / "labels"
    images.mkdir()
    labels.mkdir()

    with pytest.raises(ValueError, match="only 0 are available"):
        remove_samples(images, labels, 1)
