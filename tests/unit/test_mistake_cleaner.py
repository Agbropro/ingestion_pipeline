"""Test mistaken sample cleanup."""

from pathlib import Path

from tools.mistake_cleaner import clean_mistakes


def make_dirs(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create reference, target, and label directories."""

    reference = tmp_path / "reference"
    target = tmp_path / "target"
    labels = tmp_path / "labels"
    reference.mkdir()
    target.mkdir()
    labels.mkdir()
    return reference, target, labels


def test_deletes_copy(tmp_path: Path) -> None:
    """Delete an identical target image and its label."""

    reference, target, labels = make_dirs(tmp_path)
    (reference / "frame.jpg").write_bytes(b"same image")
    (target / "frame.jpg").write_bytes(b"same image")
    (labels / "frame.txt").write_text("label", encoding="utf-8")

    result = clean_mistakes(reference, target, labels, dry_run=False)

    assert result.deleted == 1
    assert not (target / "frame.jpg").exists()
    assert not (labels / "frame.txt").exists()


def test_keeps_different(tmp_path: Path) -> None:
    """Keep same-name files when their contents differ."""

    reference, target, labels = make_dirs(tmp_path)
    (reference / "frame.jpg").write_bytes(b"test image")
    (target / "frame.jpg").write_bytes(b"original val image")
    (labels / "frame.txt").write_text("label", encoding="utf-8")

    result = clean_mistakes(reference, target, labels, dry_run=False)

    assert result.hash_mismatches == 1
    assert (target / "frame.jpg").exists()
    assert (labels / "frame.txt").exists()


def test_keeps_dry_run(tmp_path: Path) -> None:
    """Keep matching target samples during a dry run."""

    reference, target, labels = make_dirs(tmp_path)
    (reference / "frame.jpg").write_bytes(b"same image")
    (target / "frame.jpg").write_bytes(b"same image")
    (labels / "frame.txt").write_text("label", encoding="utf-8")

    result = clean_mistakes(reference, target, labels)

    assert result.matched == 1
    assert result.deleted == 0
    assert (target / "frame.jpg").exists()
    assert (labels / "frame.txt").exists()
