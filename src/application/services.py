"""Application workflow orchestration."""

from __future__ import annotations

import logging
import threading
import time
import uuid
from collections.abc import Callable, Iterable
from dataclasses import replace
from datetime import datetime, timezone

from ..domain.errors import PipelineError
from ..domain.models import (
    ApprovalChange,
    AuditEntry,
    DataItem,
    Detection,
    ExportProgress,
    RouteResult,
    SuggestedLabel,
)
from ..domain.ports import ExportPort, ItemRepo, ModelPort, RouterPort
from ..domain.rules import allow_review, route_prediction
from ..domain.states import ProcessStatus, ReviewStatus, RouteKind
from .settings import AutoLabelSettings, RuntimeSettings

LOGGER = logging.getLogger("PIPELINE")


class PipelineService:
    """Discover, infer, route, and export dataset items."""

    def __init__(
        self,
        repo: ItemRepo,
        model: ModelPort,
        router: RouterPort,
        exporter: ExportPort,
        discovery: Callable[[], Iterable[DataItem]],
        auto_label: AutoLabelSettings,
        runtime: RuntimeSettings,
        class_names: dict[int, str],
    ) -> None:
        self._repo = repo
        self._model = model
        self._router = router
        self._exporter = exporter
        self._discovery = discovery
        self._auto_label = auto_label
        self._runtime = runtime
        self._class_names = class_names
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._last_error: str | None = None
        self._export_thread: threading.Thread | None = None
        self._export_lock = threading.Lock()
        self._export_status = "idle"
        self._export_error: str | None = None
        self._export_path: str | None = None
        self._export_progress: ExportProgress | None = None

    def discover_data(self) -> int:
        """Discover and register source images."""

        inserted = self._repo.save_items(self._discovery())
        LOGGER.info("Registered %d new source images", inserted)
        return inserted

    def start_run(self) -> bool:
        """Start background inference when idle."""

        if self._export_thread is not None and self._export_thread.is_alive():
            raise ValueError("Wait for the active export before processing")
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                return False
            self._stop.clear()
            self._last_error = None
            self._thread = threading.Thread(
                target=self.run_inference,
                name="pipeline-inference",
                daemon=True,
            )
            self._thread.start()
            return True

    def stop_run(self) -> None:
        """Request a safe stop after the current batch."""

        self._stop.set()

    def run_inference(self) -> int:
        """Process pending items in bounded batches."""

        run_id = uuid.uuid4().hex
        processed = 0
        LOGGER.info("Started inference run %s", run_id)
        try:
            while not self._stop.is_set():
                items = self._repo.get_pending(self._runtime.batch_size)
                if not items:
                    break
                processed += self._process_batch(items, run_id)
                LOGGER.info("Run %s processed %d items", run_id, processed)
        except Exception as exc:
            self._last_error = str(exc)
            LOGGER.exception("Inference run %s failed", run_id)
            if self._runtime.fail_fast:
                raise
        LOGGER.info("Finished inference run %s with %d items", run_id, processed)
        return processed

    def export_data(self) -> str:
        """Export approved ground truth as a dataset version."""

        path, identifiers, assignments = self._exporter.export_data(
            self._repo.approved_items(),
            self._class_names,
            self._set_progress,
        )
        self._repo.finalize_export(assignments)
        LOGGER.info("Exported %d samples to %s", len(identifiers), path)
        return str(path)

    def start_export(self) -> bool:
        """Start a background dataset export when idle."""

        if self._thread is not None and self._thread.is_alive():
            raise ValueError("Stop processing before starting an export")
        with self._export_lock:
            if self._export_thread is not None and self._export_thread.is_alive():
                return False
            self._export_status = "running"
            self._export_error = None
            self._export_path = None
            self._export_progress = None
            self._export_thread = threading.Thread(
                target=self._run_export,
                name="pipeline-export",
                daemon=True,
            )
            self._export_thread.start()
        return True

    def export_state(self) -> dict[str, object]:
        """Return lightweight background export state."""

        with self._export_lock:
            progress = self._export_progress
            return {
                "status": self._export_status,
                "running": (
                    self._export_thread is not None and self._export_thread.is_alive()
                ),
                "error": self._export_error,
                "path": self._export_path,
                "completed": progress.completed if progress else 0,
                "total": progress.total if progress else 0,
                "bytes_copied": progress.bytes_copied if progress else 0,
                "images_per_second": (progress.images_per_second if progress else 0.0),
                "bytes_per_second": progress.bytes_per_second if progress else 0.0,
                "eta_seconds": progress.eta_seconds if progress else 0.0,
            }

    def run_state(self) -> dict[str, object]:
        """Return lightweight processing state."""

        running = self._thread is not None and self._thread.is_alive()
        counts = self._repo.status_counts()
        pending = counts.get(f"process_status:{ProcessStatus.PENDING.value}", 0)
        processed = sum(
            counts.get(f"process_status:{status.value}", 0)
            for status in (ProcessStatus.COMPLETED, ProcessStatus.FAILED)
        )
        status = "idle"
        if running:
            status = "running"
        elif self._last_error is not None:
            status = "failed"
        elif processed > 0 and pending == 0:
            status = "finished"
        return {
            "running": running,
            "status": status,
            "stop_requested": self._stop.is_set(),
            "last_error": self._last_error,
            "counts": counts,
            "export": self.export_state(),
        }

    def _run_export(self) -> None:
        """Run one export at the background boundary."""

        try:
            path = self.export_data()
        except Exception as exc:
            with self._export_lock:
                self._export_status = "failed"
                self._export_error = str(exc)
            LOGGER.exception("Background export failed")
            return
        with self._export_lock:
            self._export_status = "finished"
            self._export_path = path

    def _set_progress(self, progress: ExportProgress) -> None:
        """Store the latest bounded export progress."""

        with self._export_lock:
            self._export_progress = progress

    def _process_batch(self, items: list[DataItem], run_id: str) -> int:
        """Predict and persist one batch."""

        started = time.perf_counter()
        try:
            predictions = self._model.predict(items, run_id)
            if len(predictions) != len(items):
                raise RuntimeError("Model returned an unexpected result count")
        except Exception as exc:
            for item in items:
                self._record_failure(item, exc, started)
            if self._runtime.fail_fast:
                raise
            return len(items)
        for item, prediction in zip(items, predictions, strict=True):
            eligible = tuple(
                detection
                for detection in prediction.detections
                if detection.confidence
                >= self._auto_label.class_thresholds.get(
                    detection.class_id,
                    self._auto_label.reject_below,
                )
            )
            routed_prediction = replace(prediction, detections=eligible)
            result = route_prediction(
                routed_prediction,
                self._auto_label.auto_accept,
                self._auto_label.review_minimum,
                self._auto_label.reject_below,
            )
            suggestion = None
            if self._auto_label.enabled and eligible:
                suggestion = SuggestedLabel(
                    item_id=item.id or 0,
                    detections=eligible,
                    prediction_run=run_id,
                    review_status=result.review_status,
                )
            item.process_status = ProcessStatus.COMPLETED
            item.review_status = result.review_status
            item.prediction_count = len(prediction.detections)
            item.max_confidence = routed_prediction.max_confidence
            item.route = result.kind
            item.route_reason = result.reason
            item.model_run = run_id
            item.processing_ms = (time.perf_counter() - started) * 1000 / len(items)
            item.updated_at = datetime.now(timezone.utc)
            try:
                item.destination_path = self._router.route_item(item, result)
                self._repo.save_result(item, prediction, suggestion)
            except Exception as exc:
                self._record_failure(item, exc, started)
                if self._runtime.fail_fast:
                    raise
        return len(items)

    def _record_failure(
        self,
        item: DataItem,
        error: Exception,
        started: float,
    ) -> None:
        """Persist one recoverable item failure."""

        item.process_status = ProcessStatus.FAILED
        item.review_status = ReviewStatus.FAILED
        item.route = RouteKind.FAILED
        item.route_reason = "processing_failure"
        item.error_message = str(error)
        item.processing_ms = (time.perf_counter() - started) * 1000
        item.updated_at = datetime.now(timezone.utc)
        try:
            result = RouteResult(
                RouteKind.FAILED,
                "processing_failure",
                ReviewStatus.FAILED,
            )
            item.destination_path = self._router.route_item(item, result)
        except Exception as route_error:
            item.error_message = f"{error}; failed routing: {route_error}"
        self._repo.fail_item(item)
        LOGGER.error("Item %s failed: %s", item.id, error)


class ReviewService:
    """Apply audited human review decisions."""

    def __init__(
        self,
        repo: ItemRepo,
        router: RouterPort,
        suggestion_field: str,
        ground_truth_field: str,
        batch_size: int,
    ) -> None:
        self._repo = repo
        self._router = router
        self._suggestion_field = suggestion_field
        self._ground_truth_field = ground_truth_field
        self._batch_size = batch_size

    def approve_item(self, item_id: int) -> None:
        """Approve suggested labels as ground truth."""

        item = self._require_item(item_id)
        allow_review(item.review_status, ReviewStatus.APPROVED)
        corrected = item.review_status is ReviewStatus.REVIEWED
        field = self._ground_truth_field if corrected else self._suggestion_field
        labels = self._repo.get_labels(item_id, field)
        audit = AuditEntry(
            item_id=item_id,
            action="approve",
            old_status=item.review_status,
            new_status=ReviewStatus.APPROVED,
            detail=(
                "Approved corrected ground truth"
                if corrected
                else "Accepted suggested labels unchanged"
            ),
        )
        route = RouteKind.CONFIRMED_NEGATIVE if not labels else RouteKind.APPROVED
        reason = (
            "human_confirmed_negative"
            if route is RouteKind.CONFIRMED_NEGATIVE
            else "human_approved"
        )
        self._route_review(item, route, reason, ReviewStatus.APPROVED)
        self._repo.set_review(item_id, ReviewStatus.APPROVED, labels, audit)

    def send_annotation(self, item_id: int) -> None:
        """Start an audited correction session."""

        item = self._require_item(item_id)
        if item.review_status is ReviewStatus.IN_ANNOTATION:
            self._route_review(
                item,
                RouteKind.NEEDS_REVIEW,
                "human_correction_started",
                ReviewStatus.IN_ANNOTATION,
            )
            return
        allow_review(item.review_status, ReviewStatus.IN_ANNOTATION)
        audit = AuditEntry(
            item_id=item_id,
            action="send_annotation",
            old_status=item.review_status,
            new_status=ReviewStatus.IN_ANNOTATION,
            detail="Opened the in-browser label editor",
        )
        self._route_review(
            item,
            RouteKind.NEEDS_REVIEW,
            "human_correction_started",
            ReviewStatus.IN_ANNOTATION,
        )
        self._repo.set_review(item_id, ReviewStatus.IN_ANNOTATION, None, audit)

    def save_correction(
        self,
        item_id: int,
        labels: tuple[Detection, ...],
    ) -> None:
        """Save human-corrected labels for approval."""

        item = self._require_item(item_id)
        allow_review(item.review_status, ReviewStatus.REVIEWED)
        self._validate_labels(item, labels)
        suggested = self._repo.get_labels(item_id, self._suggestion_field)
        audit = AuditEntry(
            item_id=item_id,
            action="save_correction",
            old_status=item.review_status,
            new_status=ReviewStatus.REVIEWED,
            detail=(
                f"Saved {len(labels)} corrected labels "
                f"from {len(suggested)} suggestions"
            ),
        )
        self._route_review(
            item,
            RouteKind.NEEDS_REVIEW,
            "human_modified",
            ReviewStatus.REVIEWED,
        )
        self._repo.set_review(item_id, ReviewStatus.REVIEWED, labels, audit)

    def approve_all(self) -> tuple[int, int]:
        """Approve every reviewable positive sample in bounded pages."""

        started = time.perf_counter()
        approved = 0
        skipped = 0
        after_id = 0
        while True:
            batch = self._repo.get_review_batch(
                after_id,
                self._batch_size,
                self._suggestion_field,
                self._ground_truth_field,
            )
            if not batch:
                break
            after_id = batch[-1][0].id or after_id
            changes: list[ApprovalChange] = []
            for item, labels in batch:
                if (
                    item.id is None
                    or item.route is RouteKind.NO_DETECTION
                    or not labels
                ):
                    skipped += 1
                    continue
                try:
                    allow_review(item.review_status, ReviewStatus.APPROVED)
                    result = RouteResult(
                        RouteKind.APPROVED,
                        "human_approved",
                        ReviewStatus.APPROVED,
                    )
                    destination = self._router.route_item(item, result)
                except (PipelineError, OSError, ValueError) as exc:
                    skipped += 1
                    LOGGER.error("Bulk approval skipped item %s: %s", item.id, exc)
                    continue
                changes.append(
                    ApprovalChange(
                        item_id=item.id,
                        labels=labels,
                        old_status=item.review_status,
                        route=RouteKind.APPROVED,
                        reason="human_approved",
                        destination_path=destination,
                        detail=(
                            "Approved corrected ground truth"
                            if item.review_status is ReviewStatus.REVIEWED
                            else "Accepted suggested labels unchanged"
                        ),
                    )
                )
            self._repo.approve_batch(changes)
            approved += len(changes)
            elapsed = max(time.perf_counter() - started, 0.001)
            LOGGER.info(
                "Bulk approval progress: approved=%d skipped=%d rate=%.1f items/s",
                approved,
                skipped,
                (approved + skipped) / elapsed,
            )
        LOGGER.info(
            "Bulk approval finished: approved=%d skipped=%d elapsed=%.1fs",
            approved,
            skipped,
            time.perf_counter() - started,
        )
        return approved, skipped

    def remove_approved(self) -> int:
        """Return all active approvals to review in bounded batches."""

        started = time.perf_counter()
        removed = 0
        after_id = 0
        while True:
            after_id, count = self._repo.remove_batch(after_id, self._batch_size)
            if count == 0:
                break
            removed += count
            elapsed = max(time.perf_counter() - started, 0.001)
            LOGGER.info(
                "Approval removal progress: removed=%d rate=%.1f items/s",
                removed,
                removed / elapsed,
            )
        LOGGER.info(
            "Approval removal finished: removed=%d elapsed=%.1fs",
            removed,
            time.perf_counter() - started,
        )
        return removed

    def reject_item(self, item_id: int) -> None:
        """Reject an item with an audit record."""

        item = self._require_item(item_id)
        allow_review(item.review_status, ReviewStatus.REJECTED)
        audit = AuditEntry(
            item_id=item_id,
            action="reject",
            old_status=item.review_status,
            new_status=ReviewStatus.REJECTED,
        )
        self._route_review(
            item,
            RouteKind.REJECTED,
            "human_rejected",
            ReviewStatus.REJECTED,
        )
        self._repo.set_review(item_id, ReviewStatus.REJECTED, None, audit)

    def _route_review(
        self,
        item: DataItem,
        kind: RouteKind,
        reason: str,
        status: ReviewStatus,
    ) -> None:
        """Route media after a human review decision."""

        result = RouteResult(kind, reason, status)
        item.destination_path = self._router.route_item(item, result)
        item.route = kind
        item.route_reason = reason
        item.updated_at = datetime.now(timezone.utc)
        self._repo.set_route(item)

    @staticmethod
    def _validate_labels(
        item: DataItem,
        labels: tuple[Detection, ...],
    ) -> None:
        """Validate corrected labels against image bounds."""

        if len(labels) > 1000:
            raise ValueError("A correction cannot contain more than 1000 labels")
        for label in labels:
            if not label.class_name.strip():
                raise ValueError("Corrected labels require a class name")
            if label.x1 < 0 or label.y1 < 0:
                raise ValueError("Corrected label coordinates cannot be negative")
            if label.x2 > item.width or label.y2 > item.height:
                raise ValueError("Corrected labels must stay inside the image")

    def _require_item(self, item_id: int) -> DataItem:
        """Return an item or raise a clear error."""

        item = self._repo.get_item(item_id)
        if item is None:
            raise ValueError(f"Unknown item: {item_id}")
        return item
