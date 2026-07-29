"""Domain routing and review rules."""

from .errors import StateError
from .models import Prediction, RouteResult
from .states import ReviewStatus, RouteKind


def route_prediction(
    prediction: Prediction,
    auto_accept: float,
    review_minimum: float,
    reject_below: float,
) -> RouteResult:
    """Choose a route from model confidence."""

    maximum = prediction.max_confidence
    if not prediction.detections:
        return RouteResult(
            RouteKind.NO_DETECTION,
            "no_valid_prediction",
            ReviewStatus.NEEDS_REVIEW,
        )
    if maximum >= auto_accept:
        return RouteResult(
            RouteKind.PRE_APPROVED,
            "confidence_auto_accept",
            ReviewStatus.PRE_APPROVED,
        )
    if maximum >= review_minimum:
        return RouteResult(
            RouteKind.NEEDS_REVIEW,
            "confidence_needs_review",
            ReviewStatus.NEEDS_REVIEW,
        )
    if maximum < reject_below:
        return RouteResult(
            RouteKind.NO_DETECTION,
            "low_confidence_rejected",
            ReviewStatus.NEEDS_REVIEW,
        )
    return RouteResult(
        RouteKind.NEEDS_REVIEW,
        "confidence_needs_review",
        ReviewStatus.NEEDS_REVIEW,
    )


_REVIEW_TRANSITIONS = {
    ReviewStatus.NEW: {ReviewStatus.FAILED},
    ReviewStatus.INFERRED: {
        ReviewStatus.PRE_APPROVED,
        ReviewStatus.NEEDS_REVIEW,
        ReviewStatus.FAILED,
    },
    ReviewStatus.PRE_APPROVED: {
        ReviewStatus.APPROVED,
        ReviewStatus.IN_ANNOTATION,
        ReviewStatus.REJECTED,
    },
    ReviewStatus.NEEDS_REVIEW: {
        ReviewStatus.APPROVED,
        ReviewStatus.IN_ANNOTATION,
        ReviewStatus.REJECTED,
    },
    ReviewStatus.IN_ANNOTATION: {
        ReviewStatus.REVIEWED,
        ReviewStatus.REJECTED,
    },
    ReviewStatus.REVIEWED: {
        ReviewStatus.APPROVED,
        ReviewStatus.IN_ANNOTATION,
        ReviewStatus.REJECTED,
    },
    ReviewStatus.APPROVED: {
        ReviewStatus.NEEDS_REVIEW,
        ReviewStatus.IN_ANNOTATION,
        ReviewStatus.REJECTED,
        ReviewStatus.EXPORTED,
    },
    ReviewStatus.REJECTED: {ReviewStatus.IN_ANNOTATION},
    ReviewStatus.EXPORTED: {
        ReviewStatus.APPROVED,
        ReviewStatus.NEEDS_REVIEW,
    },
    ReviewStatus.FAILED: set(),
}


def allow_review(old: ReviewStatus, new: ReviewStatus) -> None:
    """Validate a review status transition."""

    if new not in _REVIEW_TRANSITIONS[old]:
        raise StateError(f"Cannot change review status from {old.value} to {new.value}")
