"""Browser editor rendering tests."""

from pathlib import Path

from src.domain.models import DataItem, Detection
from src.domain.states import ReviewStatus, TaskType
from src.presentation.ui.editor import render_editor


def test_editor_payload() -> None:
    """Render existing labels and privacy-safe media URLs."""

    item = DataItem(
        id=7,
        source_path=Path("/private/source.jpg"),
        relative_path=Path("camera/source.jpg"),
        file_hash="hash",
        width=1920,
        height=1080,
        task=TaskType.DETECTION,
        review_status=ReviewStatus.IN_ANNOTATION,
    )
    label = Detection(0, "person", 0.8, 10, 20, 200, 400)
    content = render_editor(item, (label,), {0: "person"})
    assert "Correct bounding boxes" in content
    assert "image.src = `/media/${data.itemId}`" in content
    assert "/private/source.jpg" not in content
    assert '"class_name":"person"' in content
    assert "Save &amp; approve" in content
