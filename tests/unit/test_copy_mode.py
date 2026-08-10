"""Test copy mode for random image-label samples."""

from pathlib import Path

import pytest

from tools.move_samples import move_samples


def make_pairs(root: Path, count: int) -> tuple[Path, Path]:
    """Create paired image and label fixtures."""

    images = root / "images"
    labels = root / "labels"
    images.mkdir(parents=True)
    labels.mkdir(parents=True)
    for index in range(count):
        (images / f"frame_{index}.jpg").write_bytes(b"image")
        (labels / f"frame_{index}.txt").write_text("label", encoding="utf-8")
    return images, labels


def test_copies_pairs(tmp_path: Path) -> None:
    """Copy sampled pairs without removing source files."""

    images, labels = make_pairs(tmp_path / "source", 2)
    dest_images = tmp_path / "destination" / "images"
    dest_labels = tmp_path / "destination" / "labels"

    result = move_samples(
        images,
        labels,
        dest_images,
        dest_labels,
        1,
        mode="copy",
        dry_run=False,
    )

    assert result.moved == 1
    assert len(list(images.iterdir())) == 2
    assert len(list(labels.iterdir())) == 2
    assert len(list(dest_images.iterdir())) == 1
    assert len(list(dest_labels.iterdir())) == 1


def test_rejects_mode(tmp_path: Path) -> None:
    """Reject unsupported operation modes."""

    images, labels = make_pairs(tmp_path / "source", 1)

    with pytest.raises(ValueError, match="mode must"):
        move_samples(
            images,
            labels,
            tmp_path / "destination" / "images",
            tmp_path / "destination" / "labels",
            1,
            mode="delete",
        )
