"""Core pipeline entities."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path

from .states import ProcessStatus, ReviewStatus, RouteKind, TaskType


def utc_now() -> datetime:
    """Return the current UTC time."""

    return datetime.now(timezone.utc)


@dataclass(frozen=True, slots=True)
class Detection:
    """Store one absolute-coordinate detection."""

    class_id: int
    class_name: str
    confidence: float
    x1: float
    y1: float
    x2: float
    y2: float
    polygon: tuple[tuple[float, float], ...] = ()

    def __post_init__(self) -> None:
        if self.class_id < 0:
            raise ValueError("class_id must be non-negative")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("confidence must be between 0 and 1")
        coordinates = (self.x1, self.y1, self.x2, self.y2)
        if not all(isfinite(value) for value in coordinates):
            raise ValueError("detection coordinates must be finite")
        if self.x1 < 0 or self.y1 < 0:
            raise ValueError("detection coordinates must be non-negative")
        if self.x2 < self.x1 or self.y2 < self.y1:
            raise ValueError("detection coordinates are invalid")


@dataclass(frozen=True, slots=True)
class Prediction:
    """Store converted model output and provenance."""

    item_id: int
    detections: tuple[Detection, ...]
    model_name: str
    model_version: str
    weights_path: str
    run_id: str
    confidence: float
    nms_iou: float
    created_at: datetime = field(default_factory=utc_now)

    @property
    def max_confidence(self) -> float:
        """Return the strongest detection confidence."""

        return max((item.confidence for item in self.detections), default=0.0)


@dataclass(frozen=True, slots=True)
class SuggestedLabel:
    """Store a reviewable label separately from predictions."""

    item_id: int
    detections: tuple[Detection, ...]
    prediction_run: str
    review_status: ReviewStatus
    created_at: datetime = field(default_factory=utc_now)


@dataclass(slots=True)
class DataItem:
    """Represent a persistently tracked source image."""

    source_path: Path
    relative_path: Path
    file_hash: str
    width: int
    height: int
    task: TaskType
    id: int | None = None
    process_status: ProcessStatus = ProcessStatus.PENDING
    review_status: ReviewStatus = ReviewStatus.NEW
    prediction_count: int = 0
    max_confidence: float = 0.0
    route: RouteKind | None = None
    route_reason: str | None = None
    destination_path: Path | None = None
    model_run: str | None = None
    dataset_split: str | None = None
    error_message: str | None = None
    processing_ms: float | None = None
    created_at: datetime = field(default_factory=utc_now)
    updated_at: datetime = field(default_factory=utc_now)

    def __post_init__(self) -> None:
        if self.width <= 0 or self.height <= 0:
            raise ValueError("image dimensions must be positive")
        if self.relative_path.is_absolute():
            raise ValueError("relative_path must be relative")


@dataclass(frozen=True, slots=True)
class RouteResult:
    """Describe a routing decision."""

    kind: RouteKind
    reason: str
    review_status: ReviewStatus


@dataclass(frozen=True, slots=True)
class AuditEntry:
    """Record a review state change."""

    item_id: int
    action: str
    old_status: ReviewStatus
    new_status: ReviewStatus
    detail: str = ""
    created_at: datetime = field(default_factory=utc_now)


@dataclass(frozen=True, slots=True)
class ApprovalChange:
    """Describe one bulk ground-truth approval."""

    item_id: int
    labels: tuple[Detection, ...]
    old_status: ReviewStatus
    route: RouteKind
    reason: str
    destination_path: Path | None
    detail: str
    created_at: datetime = field(default_factory=utc_now)


@dataclass(frozen=True, slots=True)
class ExportProgress:
    """Describe bounded dataset export progress."""

    completed: int
    total: int
    bytes_copied: int
    elapsed_seconds: float
    images_per_second: float
    bytes_per_second: float
    eta_seconds: float
