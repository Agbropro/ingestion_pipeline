"""Confidence routing and workflow tests."""

import pytest

from src.domain.errors import StateError
from src.domain.models import Detection, Prediction
from src.domain.rules import allow_review, route_prediction
from src.domain.states import ReviewStatus, RouteKind


def make_prediction(confidence: float | None) -> Prediction:
    """Build a test prediction."""

    detections = ()
    if confidence is not None:
        detections = (Detection(0, "object", confidence, 1.0, 2.0, 10.0, 12.0),)
    return Prediction(
        item_id=1,
        detections=detections,
        model_name="test",
        model_version="1",
        weights_path="test.pt",
        run_id="run",
        confidence=0.4,
        nms_iou=0.6,
    )


@pytest.mark.parametrize(
    ("confidence", "route", "review"),
    [
        (0.95, RouteKind.PRE_APPROVED, ReviewStatus.PRE_APPROVED),
        (0.60, RouteKind.NEEDS_REVIEW, ReviewStatus.NEEDS_REVIEW),
        (0.20, RouteKind.NO_DETECTION, ReviewStatus.NEEDS_REVIEW),
        (None, RouteKind.NO_DETECTION, ReviewStatus.NEEDS_REVIEW),
    ],
)
def test_confidence_routes(
    confidence: float | None,
    route: RouteKind,
    review: ReviewStatus,
) -> None:
    """Route confidence bands and no-detection separately."""

    result = route_prediction(make_prediction(confidence), 0.9, 0.4, 0.4)
    assert result.kind is route
    assert result.review_status is review


def test_review_transition() -> None:
    """Permit review actions and reject invalid transitions."""

    allow_review(ReviewStatus.NEEDS_REVIEW, ReviewStatus.APPROVED)
    allow_review(ReviewStatus.APPROVED, ReviewStatus.NEEDS_REVIEW)
    allow_review(ReviewStatus.EXPORTED, ReviewStatus.NEEDS_REVIEW)
    with pytest.raises(StateError, match="Cannot change"):
        allow_review(ReviewStatus.NEW, ReviewStatus.APPROVED)
