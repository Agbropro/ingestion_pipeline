"""Test random image and label sample moves."""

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


def test_moves_pairs(tmp_path: Path) -> None:
    """Move exactly the requested number of pairs."""

    images, labels = make_pairs(tmp_path / "source", 3)
    dest_images = tmp_path / "destination" / "images"
    dest_labels = tmp_path / "destination" / "labels"

    result = move_samples(
        images,
        labels,
        dest_images,
        dest_labels,
        2,
        seed=7,
        dry_run=False,
    )

    assert result.moved == 2
    assert len(list(images.iterdir())) == 1
    assert len(list(labels.iterdir())) == 1
    assert len(list(dest_images.iterdir())) == 2
    assert len(list(dest_labels.iterdir())) == 2


def test_keeps_dry_run(tmp_path: Path) -> None:
    """Keep source files during a dry run."""

    images, labels = make_pairs(tmp_path / "source", 1)

    result = move_samples(
        images,
        labels,
        tmp_path / "destination" / "images",
        tmp_path / "destination" / "labels",
        1,
    )

    assert result.moved == 0
    assert len(list(images.iterdir())) == 1
    assert len(list(labels.iterdir())) == 1
    assert not (tmp_path / "destination").exists()


def test_rejects_conflict(tmp_path: Path) -> None:
    """Reject destination conflicts before moving files."""

    images, labels = make_pairs(tmp_path / "source", 1)
    dest_images = tmp_path / "destination" / "images"
    dest_labels = tmp_path / "destination" / "labels"
    dest_images.mkdir(parents=True)
    dest_labels.mkdir(parents=True)
    (dest_images / "frame_0.jpg").write_bytes(b"existing")

    with pytest.raises(FileExistsError, match="Destination already exists"):
        move_samples(
            images,
            labels,
            dest_images,
            dest_labels,
            1,
            dry_run=False,
        )

    assert (images / "frame_0.jpg").exists()
    assert (labels / "frame_0.txt").exists()
