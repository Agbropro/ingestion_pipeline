"""Source media resolution."""

from pathlib import Path

from ...domain.models import DataItem


class LocalMedia:
    """Resolve readable local media for presentation."""

    def get_media(self, item: DataItem) -> Path:
        """Return readable media for an item."""

        if item.source_path.is_file():
            return item.source_path
        if item.destination_path is not None and item.destination_path.is_file():
            return item.destination_path
        raise FileNotFoundError(f"Media is unavailable for item {item.id}")
