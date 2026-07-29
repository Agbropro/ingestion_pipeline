"""Filesystem routing and export integration tests."""

import json
from pathlib import Path

from src.domain.models import DataItem, Detection, ExportProgress, RouteResult
from src.domain.states import ReviewStatus, RouteKind, TaskType
from src.infrastructure.datasets import YoloExporter
from src.infrastructure.filesystem import FileRouter
from tests.conftest import make_config, make_image


def make_item(
    path: Path,
    identifier: int = 1,
    relative_path: Path = Path("session/image.jpg"),
    file_hash: str = "abc",
    dataset_split: str | None = None,
) -> DataItem:
    """Build an exportable item."""

    return DataItem(
        id=identifier,
        source_path=path,
        relative_path=relative_path,
        file_hash=file_hash,
        width=100,
        height=80,
        task=TaskType.DETECTION,
        review_status=ReviewStatus.APPROVED,
        dataset_split=dataset_split,
    )


def test_dry_run(tmp_path: Path) -> None:
    """Calculate a destination without changing media."""

    config = make_config(tmp_path)
    image = config.source.root_path / "images" / "image.jpg"
    make_image(image)
    item = make_item(image)
    router = FileRouter(config.source.root_path, config.routing, config.operation)
    result = RouteResult(
        RouteKind.NEEDS_REVIEW,
        "test",
        ReviewStatus.NEEDS_REVIEW,
    )
    destination = router.route_item(item, result)
    assert destination is not None
    assert not destination.exists()
    assert image.exists()


def test_versioned_export(tmp_path: Path) -> None:
    """Create immutable version structure and normalized labels."""

    config = make_config(tmp_path)
    image = tmp_path / "source.jpg"
    make_image(image)
    item = make_item(image)
    labels = (Detection(0, "object", 1.0, 10, 20, 50, 60),)
    exporter = YoloExporter(config.export, config.split)
    first, identifiers, assignments = exporter.export_data(
        [(item, labels)],
        {0: "object"},
    )
    second, _, _ = exporter.export_data([(item, labels)], {0: "object"})
    assert first.name == "test_dataset_v001"
    assert second.name == "test_dataset_v002"
    assert identifiers == [1]
    assert assignments[1] in {"train", "val", "test"}
    split = assignments[1]
    label = first / "labels" / split / "session" / "image.txt"
    assert (
        label.read_text(encoding="utf-8") == "0 0.300000 0.500000 0.400000 0.500000\n"
    )
    metadata = json.loads((first / "version.json").read_text(encoding="utf-8"))
    assert metadata["approved_image_count"] == 1
    assert metadata["name_prefix"] == "test_dataset"
    assert metadata["split_counts"].keys() == {"train", "val", "test"}
    assert (first / "data.yaml").exists()
    for folder in ("images", "labels"):
        for split_name in ("train", "val", "test"):
            assert (first / folder / split_name).is_dir()


def test_three_way_split(tmp_path: Path) -> None:
    """Populate train, validation, and test for three independent groups."""

    config = make_config(tmp_path)
    labels = (Detection(0, "object", 1.0, 10, 20, 50, 60),)
    items = []
    for index, group in enumerate(("A", "B", "C"), start=1):
        image = tmp_path / f"{group}.jpg"
        make_image(image, ("red", "green", "blue")[index - 1])
        item = make_item(
            image,
            index,
            Path(f"data/{group}/image.jpg"),
            f"hash-{group}",
        )
        items.append((item, labels))
    exporter = YoloExporter(config.export, config.split)
    _, _, assignments = exporter.export_data(items, {0: "object"})
    assert set(assignments.values()) == {"train", "val", "test"}


def test_group_split(tmp_path: Path) -> None:
    """Reuse a persisted split for every item in the same group."""

    config = make_config(tmp_path)
    labels = (Detection(0, "object", 1.0, 10, 20, 50, 60),)
    first_image = tmp_path / "first.jpg"
    second_image = tmp_path / "second.jpg"
    make_image(first_image)
    make_image(second_image, "blue")
    first = make_item(
        first_image,
        1,
        Path("data/A/first.jpg"),
        "first",
        "val",
    )
    second = make_item(
        second_image,
        2,
        Path("data/A/second.jpg"),
        "second",
    )
    exporter = YoloExporter(config.export, config.split)
    _, _, assignments = exporter.export_data(
        [(first, labels), (second, labels)],
        {0: "object"},
    )
    assert assignments == {1: "val", 2: "val"}


def test_export_progress(tmp_path: Path) -> None:
    """Report bounded parallel export progress and copied bytes."""

    config = make_config(tmp_path)
    config.export.copy_workers = 2
    config.export.progress_interval = 1
    labels = (Detection(0, "object", 1.0, 10, 20, 50, 60),)
    items = []
    for index, color in enumerate(("red", "green", "blue"), start=1):
        image = tmp_path / f"{index}.jpg"
        make_image(image, color)
        item = make_item(
            image,
            index,
            Path(f"session/{index}.jpg"),
            f"hash-{index}",
        )
        items.append((item, labels))
    progress: list[ExportProgress] = []
    exporter = YoloExporter(config.export, config.split)
    target, _, _ = exporter.export_data(items, {0: "object"}, progress.append)
    assert progress[0].completed == 0
    assert progress[0].total == 3
    assert progress[-1].completed == 3
    assert progress[-1].bytes_copied > 0
    metadata = json.loads((target / "version.json").read_text(encoding="utf-8"))
    assert metadata["copy_workers"] == 2
