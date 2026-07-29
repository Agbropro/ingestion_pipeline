"""Application-facing boundary protocols."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Protocol

from .models import (
    ApprovalChange,
    AuditEntry,
    DataItem,
    Detection,
    ExportProgress,
    Prediction,
    RouteResult,
    SuggestedLabel,
)
from .states import ProcessStatus, ReviewStatus, RouteKind


class ItemRepo(Protocol):
    """Persist processing and review state."""

    def initialize(self) -> None:
        """Create required storage structures."""

    def save_items(self, items: Iterable[DataItem]) -> int:
        """Persist new items and return the inserted count."""

    def get_pending(self, limit: int) -> list[DataItem]:
        """Return a bounded pending batch."""

    def get_item(self, item_id: int) -> DataItem | None:
        """Return one item by identifier."""

    def source_paths(self) -> set[Path]:
        """Return registered source paths for discovery deduplication."""

    def get_reviewable(self, after_id: int, limit: int) -> list[DataItem]:
        """Return a bounded keyset page of reviewable items."""

    def get_review_batch(
        self,
        after_id: int,
        limit: int,
        suggestion_field: str,
        ground_truth_field: str,
    ) -> list[tuple[DataItem, tuple[Detection, ...]]]:
        """Return reviewable items with their candidate labels."""

    def list_items(
        self,
        page: int,
        page_size: int,
        process: ProcessStatus | None = None,
        review: ReviewStatus | None = None,
        route: RouteKind | None = None,
    ) -> tuple[list[DataItem], int]:
        """Return one filtered page and total count."""

    def save_result(
        self,
        item: DataItem,
        prediction: Prediction,
        suggestion: SuggestedLabel | None,
    ) -> None:
        """Persist inference output atomically."""

    def fail_item(self, item: DataItem) -> None:
        """Persist a failed item."""

    def set_route(self, item: DataItem) -> None:
        """Persist routing fields for a reviewed item."""

    def set_review(
        self,
        item_id: int,
        status: ReviewStatus,
        labels: tuple[Detection, ...] | None,
        audit: AuditEntry,
    ) -> None:
        """Update review status and optional ground truth."""

    def approve_batch(self, changes: list[ApprovalChange]) -> None:
        """Persist a batch of approvals atomically."""

    def remove_batch(self, after_id: int, limit: int) -> tuple[int, int]:
        """Remove one bounded batch of active approvals."""

    def get_labels(self, item_id: int, field: str) -> tuple[Detection, ...]:
        """Return labels from a named logical field."""

    def has_labels(self, item_id: int, field: str) -> bool:
        """Return whether a logical label record exists."""

    def approved_items(self) -> Iterable[tuple[DataItem, tuple[Detection, ...]]]:
        """Stream approved items and ground-truth labels."""

    def set_split(self, item_id: int, split: str) -> None:
        """Persist a dataset split."""

    def mark_exported(self, item_ids: list[int]) -> None:
        """Mark items as exported."""

    def finalize_export(self, assignments: dict[int, str]) -> None:
        """Persist split assignments and export audits atomically."""

    def status_counts(self) -> dict[str, int]:
        """Return lightweight status counts."""


class ModelPort(Protocol):
    """Run model inference without leaking backend objects."""

    def predict(self, items: list[DataItem], run_id: str) -> list[Prediction]:
        """Predict one bounded item batch."""


class RouterPort(Protocol):
    """Route source media using a domain decision."""

    def route_item(self, item: DataItem, result: RouteResult) -> Path | None:
        """Route one source image."""


class ThumbnailPort(Protocol):
    """Generate and cache list-view thumbnails."""

    def get_thumb(self, item: DataItem, labels: tuple[Detection, ...]) -> Path:
        """Return a cached thumbnail path."""


class MediaPort(Protocol):
    """Resolve source media without exposing storage decisions."""

    def get_media(self, item: DataItem) -> Path:
        """Return readable media for an item."""


class ExportPort(Protocol):
    """Create immutable training dataset versions."""

    def export_data(
        self,
        items: Iterable[tuple[DataItem, tuple[Detection, ...]]],
        class_names: dict[int, str],
        progress: Callable[[ExportProgress], None] | None = None,
    ) -> tuple[Path, list[int], dict[int, str]]:
        """Export data and return its path, identifiers, and split assignments."""
