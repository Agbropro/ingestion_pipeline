"""Disk-backed annotated thumbnail cache."""

import hashlib
from pathlib import Path

from PIL import Image, ImageDraw

from ...domain.models import DataItem, Detection


class ThumbnailCache:
    """Create bounded thumbnails and reuse cached output."""

    def __init__(self, root: Path, size: int) -> None:
        self._root = root
        self._size = size

    def get_thumb(self, item: DataItem, labels: tuple[Detection, ...]) -> Path:
        """Return a cached thumbnail path."""

        label_key = "|".join(
            (
                f"{label.class_id}:{label.class_name}:{label.confidence:.6f}:"
                f"{label.x1:.3f}:{label.y1:.3f}:{label.x2:.3f}:{label.y2:.3f}"
            )
            for label in labels
        )
        label_hash = hashlib.sha256(label_key.encode()).hexdigest()[:16]
        name = f"{item.file_hash}-{label_hash}.jpg"
        target = self._root / name
        if target.exists():
            return target
        target.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(item.source_path) as source:
            image = source.convert("RGB")
            scale = min(self._size / image.width, self._size / image.height, 1.0)
            draw = ImageDraw.Draw(image)
            for label in labels:
                draw.rectangle(
                    (label.x1, label.y1, label.x2, label.y2),
                    outline=(26, 222, 163),
                    width=max(2, round(3 / scale)),
                )
                draw.text(
                    (label.x1 + 2, label.y1 + 2),
                    f"{label.class_name} {label.confidence:.2f}",
                    fill=(255, 255, 255),
                    stroke_width=2,
                    stroke_fill=(0, 0, 0),
                )
            image.thumbnail((self._size, self._size))
            image.save(target, "JPEG", quality=84, optimize=True)
        return target
