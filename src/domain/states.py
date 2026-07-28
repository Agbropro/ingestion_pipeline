"""Domain state enumerations."""

from enum import Enum


class TaskType(str, Enum):
    """Identify the computer vision task."""

    DETECTION = "detection"
    SEGMENTATION = "segmentation"
    CLASSIFICATION = "classification"


class ProcessStatus(str, Enum):
    """Track sample processing progress."""

    PENDING = "pending"
    PROCESSING = "processing"
    COMPLETED = "completed"
    FAILED = "failed"


class ReviewStatus(str, Enum):
    """Track the human review workflow."""

    NEW = "new"
    INFERRED = "inferred"
    PRE_APPROVED = "pre_approved"
    NEEDS_REVIEW = "needs_review"
    IN_ANNOTATION = "in_annotation"
    REVIEWED = "reviewed"
    APPROVED = "approved"
    REJECTED = "rejected"
    EXPORTED = "exported"
    FAILED = "failed"


class RouteKind(str, Enum):
    """Identify configured routing destinations."""

    PRE_APPROVED = "pre_approved"
    NEEDS_REVIEW = "needs_review"
    NO_DETECTION = "no_detection"
    CONFIRMED_NEGATIVE = "confirmed_negative"
    REJECTED = "rejected"
    FAILED = "failed"
    APPROVED = "approved"
