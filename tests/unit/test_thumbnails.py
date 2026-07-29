"""Annotated thumbnail cache tests."""

from pathlib import Path

from src.domain.models import DataItem, Detection
from src.domain.states import TaskType
from src.infrastructure.cache import ThumbnailCache
from tests.conftest import make_image


def test_label_cache(tmp_path: Path) -> None:
    """Regenerate thumbnails when box coordinates change."""

    source = tmp_path / "source.jpg"
    make_image(source)
    item = DataItem(
        source_path=source,
        relative_path=Path("source.jpg"),
        file_hash="source-hash",
        width=100,
        height=80,
        task=TaskType.DETECTION,
    )
    first = Detection(0, "person", 0.9, 10, 10, 40, 50)
    second = Detection(0, "person", 0.9, 20, 10, 50, 50)
    cache = ThumbnailCache(tmp_path / "thumbs", 640)
    first_path = cache.get_thumb(item, (first,))
    second_path = cache.get_thumb(item, (second,))
    assert first_path != second_path
    assert first_path.exists()
    assert second_path.exists()
