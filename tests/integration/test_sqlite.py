"""SQLite repository integration tests."""

from datetime import datetime, timezone
from pathlib import Path

from src.application.services import ReviewService
from src.domain.models import (
    AuditEntry,
    DataItem,
    Detection,
    Prediction,
    RouteResult,
    SuggestedLabel,
)
from src.domain.states import ProcessStatus, ReviewStatus, RouteKind, TaskType
from src.infrastructure.persistence import SqliteRepo


class FakeRouter:
    """Record review routing decisions."""

    def __init__(self, root: Path) -> None:
        self._root = root
        self.decisions: list[RouteResult] = []

    def route_item(self, item: DataItem, result: RouteResult) -> Path:
        """Record and return a planned destination."""

        self.decisions.append(result)
        return self._root / result.kind.value / item.relative_path


def make_item(path: Path) -> DataItem:
    """Build a repository item."""

    return DataItem(
        source_path=path,
        relative_path=Path(path.name),
        file_hash="hash-" + path.name,
        width=100,
        height=80,
        task=TaskType.DETECTION,
    )


def seed_suggestion(
    repo: SqliteRepo,
    path: Path,
    detection: Detection,
) -> DataItem:
    """Persist one processed item with a suggestion."""

    repo.save_items([make_item(path)])
    item = repo.get_pending(1)[0]
    prediction = Prediction(
        item_id=item.id or 0,
        detections=(detection,),
        model_name="model",
        model_version="1",
        weights_path="best.pt",
        run_id="run",
        confidence=0.4,
        nms_iou=0.6,
    )
    item.process_status = ProcessStatus.COMPLETED
    item.review_status = ReviewStatus.NEEDS_REVIEW
    item.route = RouteKind.NEEDS_REVIEW
    suggestion = SuggestedLabel(
        item_id=item.id or 0,
        detections=(detection,),
        prediction_run="run",
        review_status=ReviewStatus.NEEDS_REVIEW,
    )
    repo.save_result(item, prediction, suggestion)
    return item


def test_repo_resume(tmp_path: Path) -> None:
    """Reset interrupted processing and preserve completed work."""

    repo = SqliteRepo(tmp_path / "state.db")
    repo.initialize()
    assert repo.save_items([make_item(tmp_path / "a.jpg")]) == 1
    assert repo.source_paths() == {(tmp_path / "a.jpg").resolve()}
    claimed = repo.get_pending(1)
    assert claimed[0].process_status is ProcessStatus.PROCESSING
    repo.initialize()
    assert repo.get_pending(1)[0].id == claimed[0].id


def test_label_separation(tmp_path: Path) -> None:
    """Keep predictions, suggestions, and ground truth separate."""

    repo = SqliteRepo(tmp_path / "state.db")
    repo.initialize()
    repo.save_items([make_item(tmp_path / "a.jpg")])
    item = repo.get_pending(1)[0]
    detection = Detection(0, "object", 0.8, 1, 2, 20, 30)
    prediction = Prediction(
        item_id=item.id or 0,
        detections=(detection,),
        model_name="model",
        model_version="1",
        weights_path="best.pt",
        run_id="run",
        confidence=0.4,
        nms_iou=0.6,
    )
    item.process_status = ProcessStatus.COMPLETED
    item.review_status = ReviewStatus.NEEDS_REVIEW
    suggestion = SuggestedLabel(
        item_id=item.id or 0,
        detections=(detection,),
        prediction_run="run",
        review_status=ReviewStatus.NEEDS_REVIEW,
    )
    repo.save_result(item, prediction, suggestion)
    audit = AuditEntry(
        item_id=item.id or 0,
        action="approve",
        old_status=ReviewStatus.NEEDS_REVIEW,
        new_status=ReviewStatus.APPROVED,
        created_at=datetime.now(timezone.utc),
    )
    repo.set_review(item.id or 0, ReviewStatus.APPROVED, (detection,), audit)
    assert repo.get_labels(item.id or 0, "predictions") == (detection,)
    assert repo.get_labels(item.id or 0, "suggested_labels") == (detection,)
    assert repo.get_labels(item.id or 0, "ground_truth") == (detection,)
    assert len(list(repo.approved_items())) == 1
    repo.finalize_export({item.id or 0: "val"})
    exported = repo.get_item(item.id or 0)
    assert exported is not None
    assert exported.review_status is ReviewStatus.EXPORTED
    assert exported.dataset_split == "val"


def test_database_paging(tmp_path: Path) -> None:
    """Return bounded pages and correct totals."""

    repo = SqliteRepo(tmp_path / "state.db")
    repo.initialize()
    repo.save_items(make_item(tmp_path / f"{index}.jpg") for index in range(5))
    items, total = repo.list_items(2, 2)
    assert total == 5
    assert len(items) == 2


def test_correction_flow(tmp_path: Path) -> None:
    """Preserve corrected ground truth through final approval."""

    repo = SqliteRepo(tmp_path / "state.db")
    repo.initialize()
    suggestion = Detection(0, "person", 0.8, 1, 2, 20, 30)
    item = seed_suggestion(repo, tmp_path / "a.jpg", suggestion)
    router = FakeRouter(tmp_path / "routes")
    review = ReviewService(
        repo,
        router,
        "suggested_labels",
        "ground_truth",
        10,
    )
    item_id = item.id or 0

    review.reject_item(item_id)
    review.send_annotation(item_id)
    editing = repo.get_item(item_id)
    assert editing is not None
    assert editing.review_status is ReviewStatus.IN_ANNOTATION
    assert editing.route is RouteKind.NEEDS_REVIEW
    assert editing.route_reason == "human_correction_started"

    corrected = Detection(1, "visitor", 1.0, 5, 6, 40, 50)
    review.save_correction(item_id, (corrected,))
    reviewed = repo.get_item(item_id)
    assert reviewed is not None
    assert reviewed.review_status is ReviewStatus.REVIEWED
    assert reviewed.route_reason == "human_modified"
    assert repo.has_labels(item_id, "ground_truth") is True

    review.approve_item(item_id)
    approved = repo.get_item(item_id)
    assert approved is not None
    assert approved.review_status is ReviewStatus.APPROVED
    assert approved.route is RouteKind.APPROVED
    assert repo.get_labels(item_id, "ground_truth") == (corrected,)
    assert repo.get_labels(item_id, "suggested_labels") == (suggestion,)


def test_negative_flow(tmp_path: Path) -> None:
    """Approve an empty correction as a confirmed negative."""

    repo = SqliteRepo(tmp_path / "state.db")
    repo.initialize()
    suggestion = Detection(0, "person", 0.8, 1, 2, 20, 30)
    item = seed_suggestion(repo, tmp_path / "a.jpg", suggestion)
    review = ReviewService(
        repo,
        FakeRouter(tmp_path / "routes"),
        "suggested_labels",
        "ground_truth",
        10,
    )
    item_id = item.id or 0
    review.send_annotation(item_id)
    review.save_correction(item_id, ())
    assert repo.has_labels(item_id, "ground_truth") is True
    review.approve_item(item_id)
    approved = repo.get_item(item_id)
    assert approved is not None
    assert approved.route is RouteKind.CONFIRMED_NEGATIVE


def test_bulk_approval(tmp_path: Path) -> None:
    """Bulk approve positives while preserving no-detection review."""

    repo = SqliteRepo(tmp_path / "state.db")
    repo.initialize()
    detection = Detection(0, "person", 0.8, 1, 2, 20, 30)
    first = seed_suggestion(repo, tmp_path / "first.jpg", detection)
    second = seed_suggestion(repo, tmp_path / "second.jpg", detection)
    negative = seed_suggestion(repo, tmp_path / "negative.jpg", detection)
    negative.route = RouteKind.NO_DETECTION
    negative.route_reason = "no_valid_prediction"
    repo.set_route(negative)

    review = ReviewService(
        repo,
        FakeRouter(tmp_path / "routes"),
        "suggested_labels",
        "ground_truth",
        2,
    )
    review.send_annotation(second.id or 0)
    corrected = Detection(0, "person", 1.0, 5, 6, 40, 50)
    review.save_correction(second.id or 0, (corrected,))

    approved, skipped = review.approve_all()
    assert (approved, skipped) == (2, 1)
    assert repo.get_item(first.id or 0).review_status is ReviewStatus.APPROVED
    assert repo.get_item(second.id or 0).review_status is ReviewStatus.APPROVED
    remaining = repo.get_item(negative.id or 0)
    assert remaining is not None
    assert remaining.review_status is ReviewStatus.NEEDS_REVIEW
    assert remaining.route is RouteKind.NO_DETECTION


def test_bulk_removal(tmp_path: Path) -> None:
    """Remove active approvals while preserving exports and suggestions."""

    repo = SqliteRepo(tmp_path / "state.db")
    repo.initialize()
    detection = Detection(0, "person", 0.8, 1, 2, 20, 30)
    first = seed_suggestion(repo, tmp_path / "first.jpg", detection)
    second = seed_suggestion(repo, tmp_path / "second.jpg", detection)
    third = seed_suggestion(repo, tmp_path / "third.jpg", detection)
    review = ReviewService(
        repo,
        FakeRouter(tmp_path / "routes"),
        "suggested_labels",
        "ground_truth",
        1,
    )
    assert review.approve_all() == (3, 0)
    repo.finalize_export({first.id or 0: "train"})

    assert review.remove_approved() == 2
    exported = repo.get_item(first.id or 0)
    assert exported is not None
    assert exported.review_status is ReviewStatus.EXPORTED
    assert repo.has_labels(first.id or 0, "ground_truth") is True
    for item in (second, third):
        item_id = item.id or 0
        updated = repo.get_item(item_id)
        assert updated is not None
        assert updated.review_status is ReviewStatus.NEEDS_REVIEW
        assert updated.route is RouteKind.NEEDS_REVIEW
        assert updated.route_reason == "bulk_approval_removed"
        assert updated.destination_path is None
        assert repo.has_labels(item_id, "ground_truth") is False
        assert repo.get_labels(item_id, "suggested_labels") == (detection,)
