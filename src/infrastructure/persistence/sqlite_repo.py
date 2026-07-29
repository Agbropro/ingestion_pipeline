"""SQLite processing and label repository."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any

from ...domain.models import (
    ApprovalChange,
    AuditEntry,
    DataItem,
    Detection,
    Prediction,
    SuggestedLabel,
)
from ...domain.states import ProcessStatus, ReviewStatus, RouteKind, TaskType

_SCHEMA = """
CREATE TABLE IF NOT EXISTS items (
    id INTEGER PRIMARY KEY,
    source_path TEXT NOT NULL UNIQUE,
    relative_path TEXT NOT NULL,
    file_hash TEXT NOT NULL UNIQUE,
    width INTEGER NOT NULL,
    height INTEGER NOT NULL,
    task TEXT NOT NULL,
    process_status TEXT NOT NULL,
    review_status TEXT NOT NULL,
    prediction_count INTEGER NOT NULL DEFAULT 0,
    max_confidence REAL NOT NULL DEFAULT 0,
    route TEXT,
    route_reason TEXT,
    destination_path TEXT,
    model_run TEXT,
    dataset_split TEXT,
    error_message TEXT,
    processing_ms REAL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_items_status
ON items(process_status, review_status, route);
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY,
    item_id INTEGER NOT NULL,
    labels_json TEXT NOT NULL,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    weights_path TEXT NOT NULL,
    run_id TEXT NOT NULL,
    confidence REAL NOT NULL,
    nms_iou REAL NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY(item_id) REFERENCES items(id)
);
CREATE TABLE IF NOT EXISTS suggested_labels (
    item_id INTEGER PRIMARY KEY,
    labels_json TEXT NOT NULL,
    prediction_run TEXT NOT NULL,
    review_status TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY(item_id) REFERENCES items(id)
);
CREATE TABLE IF NOT EXISTS ground_truth (
    item_id INTEGER PRIMARY KEY,
    labels_json TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY(item_id) REFERENCES items(id)
);
CREATE TABLE IF NOT EXISTS review_audit (
    id INTEGER PRIMARY KEY,
    item_id INTEGER NOT NULL,
    action TEXT NOT NULL,
    old_status TEXT NOT NULL,
    new_status TEXT NOT NULL,
    detail TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY(item_id) REFERENCES items(id)
);
"""


class SqliteRepo:
    """Persist pipeline state in SQLite."""

    def __init__(self, path: Path) -> None:
        self._path = path

    def initialize(self) -> None:
        """Create required storage structures."""

        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.executescript(_SCHEMA)
            connection.execute(
                """
                UPDATE items SET process_status = ?, updated_at = ?
                WHERE process_status = ?
                """,
                (
                    ProcessStatus.PENDING.value,
                    datetime.now().astimezone().isoformat(),
                    ProcessStatus.PROCESSING.value,
                ),
            )

    def save_items(self, items: Iterable[DataItem]) -> int:
        """Persist new items and return the inserted count."""

        count = 0
        with self._connect() as connection:
            for item in items:
                cursor = connection.execute(
                    """
                    INSERT OR IGNORE INTO items (
                        source_path, relative_path, file_hash, width, height, task,
                        process_status, review_status, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        str(item.source_path),
                        item.relative_path.as_posix(),
                        item.file_hash,
                        item.width,
                        item.height,
                        item.task.value,
                        item.process_status.value,
                        item.review_status.value,
                        item.created_at.isoformat(),
                        item.updated_at.isoformat(),
                    ),
                )
                count += cursor.rowcount
        return count

    def get_pending(self, limit: int) -> list[DataItem]:
        """Return and claim a bounded pending batch."""

        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            rows = connection.execute(
                """
                SELECT * FROM items WHERE process_status = ?
                ORDER BY id LIMIT ?
                """,
                (ProcessStatus.PENDING.value, limit),
            ).fetchall()
            identifiers = [row["id"] for row in rows]
            if identifiers:
                placeholders = ",".join("?" for _ in identifiers)
                connection.execute(
                    f"""
                    UPDATE items SET process_status = ?, updated_at = ?
                    WHERE id IN ({placeholders})
                    """,
                    (
                        ProcessStatus.PROCESSING.value,
                        datetime.now().astimezone().isoformat(),
                        *identifiers,
                    ),
                )
            return [self._to_item(row, ProcessStatus.PROCESSING) for row in rows]

    def get_item(self, item_id: int) -> DataItem | None:
        """Return one item by identifier."""

        with self._connect() as connection:
            row = connection.execute(
                "SELECT * FROM items WHERE id = ?",
                (item_id,),
            ).fetchone()
        return self._to_item(row) if row else None

    def source_paths(self) -> set[Path]:
        """Return registered source paths for discovery deduplication."""

        with self._connect() as connection:
            rows = connection.execute("SELECT source_path FROM items").fetchall()
        return {Path(str(row["source_path"])).resolve() for row in rows}

    def get_reviewable(self, after_id: int, limit: int) -> list[DataItem]:
        """Return a bounded keyset page of reviewable items."""

        statuses = (
            ReviewStatus.PRE_APPROVED.value,
            ReviewStatus.NEEDS_REVIEW.value,
            ReviewStatus.REVIEWED.value,
        )
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT * FROM items
                WHERE id > ? AND process_status = ?
                  AND review_status IN (?, ?, ?)
                ORDER BY id LIMIT ?
                """,
                (
                    after_id,
                    ProcessStatus.COMPLETED.value,
                    *statuses,
                    limit,
                ),
            ).fetchall()
        return [self._to_item(row) for row in rows]

    def get_review_batch(
        self,
        after_id: int,
        limit: int,
        suggestion_field: str,
        ground_truth_field: str,
    ) -> list[tuple[DataItem, tuple[Detection, ...]]]:
        """Return reviewable items with their candidate labels."""

        suggestion = self._label_table(suggestion_field)
        ground_truth = self._label_table(ground_truth_field)
        statuses = (
            ReviewStatus.PRE_APPROVED.value,
            ReviewStatus.NEEDS_REVIEW.value,
            ReviewStatus.REVIEWED.value,
        )
        with self._connect() as connection:
            rows = connection.execute(
                f"""
                SELECT items.*,
                    suggested.labels_json AS suggested_json,
                    ground.labels_json AS ground_json
                FROM items
                LEFT JOIN {suggestion} AS suggested
                    ON suggested.item_id = items.id
                LEFT JOIN {ground_truth} AS ground
                    ON ground.item_id = items.id
                WHERE items.id > ? AND items.process_status = ?
                  AND items.review_status IN (?, ?, ?)
                ORDER BY items.id LIMIT ?
                """,
                (
                    after_id,
                    ProcessStatus.COMPLETED.value,
                    *statuses,
                    limit,
                ),
            ).fetchall()
        batch = []
        for row in rows:
            value = (
                row["ground_json"]
                if row["review_status"] == ReviewStatus.REVIEWED.value
                else row["suggested_json"]
            )
            labels = self._decode_labels(value) if value is not None else ()
            batch.append((self._to_item(row), labels))
        return batch

    def list_items(
        self,
        page: int,
        page_size: int,
        process: ProcessStatus | None = None,
        review: ReviewStatus | None = None,
        route: RouteKind | None = None,
    ) -> tuple[list[DataItem], int]:
        """Return one filtered page and total count."""

        clauses: list[str] = []
        values: list[str | int] = []
        for column, state in (
            ("process_status", process),
            ("review_status", review),
            ("route", route),
        ):
            if state is not None:
                clauses.append(f"{column} = ?")
                values.append(state.value)
        where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
        offset = max(page - 1, 0) * page_size
        with self._connect() as connection:
            total = connection.execute(
                f"SELECT COUNT(*) FROM items{where}",
                values,
            ).fetchone()[0]
            rows = connection.execute(
                f"SELECT * FROM items{where} ORDER BY id DESC LIMIT ? OFFSET ?",
                (*values, page_size, offset),
            ).fetchall()
        return [self._to_item(row) for row in rows], int(total)

    def save_result(
        self,
        item: DataItem,
        prediction: Prediction,
        suggestion: SuggestedLabel | None,
    ) -> None:
        """Persist inference output atomically."""

        if item.id is None:
            raise ValueError("item must be persisted before inference")
        with self._connect() as connection:
            connection.execute(
                """
                INSERT INTO predictions (
                    item_id, labels_json, model_name, model_version, weights_path,
                    run_id, confidence, nms_iou, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    item.id,
                    self._encode_labels(prediction.detections),
                    prediction.model_name,
                    prediction.model_version,
                    prediction.weights_path,
                    prediction.run_id,
                    prediction.confidence,
                    prediction.nms_iou,
                    prediction.created_at.isoformat(),
                ),
            )
            if suggestion is not None:
                connection.execute(
                    """
                    INSERT INTO suggested_labels (
                        item_id, labels_json, prediction_run, review_status, created_at
                    ) VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(item_id) DO UPDATE SET
                        labels_json = excluded.labels_json,
                        prediction_run = excluded.prediction_run,
                        review_status = excluded.review_status,
                        created_at = excluded.created_at
                    """,
                    (
                        item.id,
                        self._encode_labels(suggestion.detections),
                        suggestion.prediction_run,
                        suggestion.review_status.value,
                        suggestion.created_at.isoformat(),
                    ),
                )
            self._update_item(connection, item)

    def fail_item(self, item: DataItem) -> None:
        """Persist a failed item."""

        with self._connect() as connection:
            self._update_item(connection, item)

    def set_route(self, item: DataItem) -> None:
        """Persist routing fields for a reviewed item."""

        with self._connect() as connection:
            connection.execute(
                """
                UPDATE items SET route = ?, route_reason = ?,
                    destination_path = ?, updated_at = ?
                WHERE id = ?
                """,
                (
                    item.route.value if item.route else None,
                    item.route_reason,
                    str(item.destination_path) if item.destination_path else None,
                    item.updated_at.isoformat(),
                    item.id,
                ),
            )

    def set_review(
        self,
        item_id: int,
        status: ReviewStatus,
        labels: tuple[Detection, ...] | None,
        audit: AuditEntry,
    ) -> None:
        """Update review status and optional ground truth."""

        timestamp = audit.created_at.isoformat()
        with self._connect() as connection:
            connection.execute(
                "UPDATE items SET review_status = ?, updated_at = ? WHERE id = ?",
                (status.value, timestamp, item_id),
            )
            if labels is not None:
                connection.execute(
                    """
                    INSERT INTO ground_truth (item_id, labels_json, updated_at)
                    VALUES (?, ?, ?)
                    ON CONFLICT(item_id) DO UPDATE SET
                        labels_json = excluded.labels_json,
                        updated_at = excluded.updated_at
                    """,
                    (item_id, self._encode_labels(labels), timestamp),
                )
            connection.execute(
                """
                INSERT INTO review_audit (
                    item_id, action, old_status, new_status, detail, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    item_id,
                    audit.action,
                    audit.old_status.value,
                    audit.new_status.value,
                    audit.detail,
                    timestamp,
                ),
            )

    def approve_batch(self, changes: list[ApprovalChange]) -> None:
        """Persist a batch of approvals atomically."""

        if not changes:
            return
        with self._connect() as connection:
            connection.executemany(
                """
                UPDATE items SET review_status = ?, route = ?, route_reason = ?,
                    destination_path = ?, updated_at = ?
                WHERE id = ?
                """,
                [
                    (
                        ReviewStatus.APPROVED.value,
                        change.route.value,
                        change.reason,
                        (
                            str(change.destination_path)
                            if change.destination_path is not None
                            else None
                        ),
                        change.created_at.isoformat(),
                        change.item_id,
                    )
                    for change in changes
                ],
            )
            connection.executemany(
                """
                INSERT INTO ground_truth (item_id, labels_json, updated_at)
                VALUES (?, ?, ?)
                ON CONFLICT(item_id) DO UPDATE SET
                    labels_json = excluded.labels_json,
                    updated_at = excluded.updated_at
                """,
                [
                    (
                        change.item_id,
                        self._encode_labels(change.labels),
                        change.created_at.isoformat(),
                    )
                    for change in changes
                ],
            )
            connection.executemany(
                """
                INSERT INTO review_audit (
                    item_id, action, old_status, new_status, detail, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        change.item_id,
                        "approve",
                        change.old_status.value,
                        ReviewStatus.APPROVED.value,
                        change.detail,
                        change.created_at.isoformat(),
                    )
                    for change in changes
                ],
            )

    def remove_batch(self, after_id: int, limit: int) -> tuple[int, int]:
        """Clear one bounded batch of export selections."""

        timestamp = datetime.now().astimezone().isoformat()
        with self._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            rows = connection.execute(
                """
                SELECT id, review_status FROM items
                WHERE id > ? AND review_status IN (?, ?)
                ORDER BY id LIMIT ?
                """,
                (
                    after_id,
                    ReviewStatus.APPROVED.value,
                    ReviewStatus.EXPORTED.value,
                    limit,
                ),
            ).fetchall()
            identifiers = [int(row["id"]) for row in rows]
            old_status = {int(row["id"]): str(row["review_status"]) for row in rows}
            if not identifiers:
                return after_id, 0
            placeholders = ",".join("?" for _ in identifiers)
            connection.execute(
                f"""
                UPDATE items SET review_status = ?, route = ?, route_reason = ?,
                    destination_path = NULL, updated_at = ?
                WHERE id IN ({placeholders}) AND review_status IN (?, ?)
                """,
                (
                    ReviewStatus.NEEDS_REVIEW.value,
                    RouteKind.NEEDS_REVIEW.value,
                    "bulk_approval_removed",
                    timestamp,
                    *identifiers,
                    ReviewStatus.APPROVED.value,
                    ReviewStatus.EXPORTED.value,
                ),
            )
            connection.execute(
                f"DELETE FROM ground_truth WHERE item_id IN ({placeholders})",
                identifiers,
            )
            connection.executemany(
                """
                INSERT INTO review_audit (
                    item_id, action, old_status, new_status, detail, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        item_id,
                        "remove_approval",
                        old_status[item_id],
                        ReviewStatus.NEEDS_REVIEW.value,
                        "Cleared export selection; suggestions preserved",
                        timestamp,
                    )
                    for item_id in identifiers
                ],
            )
        return identifiers[-1], len(identifiers)

    def get_labels(self, item_id: int, field: str) -> tuple[Detection, ...]:
        """Return labels from a named logical field."""

        table = self._label_table(field)
        order = " ORDER BY id DESC" if table == "predictions" else ""
        with self._connect() as connection:
            row = connection.execute(
                f"SELECT labels_json FROM {table} WHERE item_id = ?{order} LIMIT 1",
                (item_id,),
            ).fetchone()
        return self._decode_labels(row["labels_json"]) if row else ()

    def has_labels(self, item_id: int, field: str) -> bool:
        """Return whether a logical label record exists."""

        table = self._label_table(field)
        with self._connect() as connection:
            row = connection.execute(
                f"SELECT 1 FROM {table} WHERE item_id = ? LIMIT 1",
                (item_id,),
            ).fetchone()
        return row is not None

    def approved_items(self) -> Iterator[tuple[DataItem, tuple[Detection, ...]]]:
        """Stream approved items and ground-truth labels."""

        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT items.*, ground_truth.labels_json
                FROM items JOIN ground_truth ON ground_truth.item_id = items.id
                WHERE items.review_status IN (?, ?)
                ORDER BY items.id
                """,
                (ReviewStatus.APPROVED.value, ReviewStatus.EXPORTED.value),
            )
            for row in rows:
                yield self._to_item(row), self._decode_labels(row["labels_json"])

    def set_split(self, item_id: int, split: str) -> None:
        """Persist a dataset split."""

        with self._connect() as connection:
            connection.execute(
                "UPDATE items SET dataset_split = ?, updated_at = ? WHERE id = ?",
                (split, datetime.now().astimezone().isoformat(), item_id),
            )

    def mark_exported(self, item_ids: list[int]) -> None:
        """Mark items as exported."""

        if not item_ids:
            return
        placeholders = ",".join("?" for _ in item_ids)
        timestamp = datetime.now().astimezone().isoformat()
        with self._connect() as connection:
            rows = connection.execute(
                f"SELECT id, review_status FROM items WHERE id IN ({placeholders})",
                item_ids,
            ).fetchall()
            connection.execute(
                f"""
                UPDATE items SET review_status = ?, updated_at = ?
                WHERE id IN ({placeholders})
                """,
                (
                    ReviewStatus.EXPORTED.value,
                    timestamp,
                    *item_ids,
                ),
            )
            connection.executemany(
                """
                INSERT INTO review_audit (
                    item_id, action, old_status, new_status, detail, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        int(row["id"]),
                        "export",
                        str(row["review_status"]),
                        ReviewStatus.EXPORTED.value,
                        "Included in immutable dataset export",
                        timestamp,
                    )
                    for row in rows
                ],
            )

    def finalize_export(self, assignments: dict[int, str]) -> None:
        """Persist split assignments and export audits atomically."""

        if not assignments:
            return
        identifiers = set(assignments)
        timestamp = datetime.now().astimezone().isoformat()
        with self._connect() as connection:
            rows = connection.execute(
                """
                SELECT id, review_status FROM items
                WHERE review_status IN (?, ?)
                """,
                (ReviewStatus.APPROVED.value, ReviewStatus.EXPORTED.value),
            ).fetchall()
            old_status = {
                int(row["id"]): str(row["review_status"])
                for row in rows
                if int(row["id"]) in identifiers
            }
            eligible = {
                item_id: split
                for item_id, split in assignments.items()
                if item_id in old_status
            }
            connection.executemany(
                """
                UPDATE items SET dataset_split = ?, review_status = ?,
                    updated_at = ? WHERE id = ?
                """,
                [
                    (
                        split,
                        ReviewStatus.EXPORTED.value,
                        timestamp,
                        item_id,
                    )
                    for item_id, split in eligible.items()
                ],
            )
            connection.executemany(
                """
                INSERT INTO review_audit (
                    item_id, action, old_status, new_status, detail, created_at
                ) VALUES (?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        item_id,
                        "export",
                        old_status.get(item_id, ReviewStatus.APPROVED.value),
                        ReviewStatus.EXPORTED.value,
                        "Included in immutable dataset export",
                        timestamp,
                    )
                    for item_id in eligible
                ],
            )

    def status_counts(self) -> dict[str, int]:
        """Return lightweight status counts."""

        counts: dict[str, int] = {}
        with self._connect() as connection:
            for column in ("process_status", "review_status", "route"):
                rows = connection.execute(
                    f"SELECT {column}, COUNT(*) AS count FROM items GROUP BY {column}"
                ).fetchall()
                for row in rows:
                    if row[column] is not None:
                        counts[f"{column}:{row[column]}"] = int(row["count"])
        return counts

    def _update_item(self, connection: sqlite3.Connection, item: DataItem) -> None:
        """Update mutable processing fields."""

        connection.execute(
            """
            UPDATE items SET
                process_status = ?, review_status = ?, prediction_count = ?,
                max_confidence = ?, route = ?, route_reason = ?,
                destination_path = ?, model_run = ?, dataset_split = ?,
                error_message = ?, processing_ms = ?, updated_at = ?
            WHERE id = ?
            """,
            (
                item.process_status.value,
                item.review_status.value,
                item.prediction_count,
                item.max_confidence,
                item.route.value if item.route else None,
                item.route_reason,
                str(item.destination_path) if item.destination_path else None,
                item.model_run,
                item.dataset_split,
                item.error_message,
                item.processing_ms,
                item.updated_at.isoformat(),
                item.id,
            ),
        )

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        """Open a configured SQLite connection."""

        connection = sqlite3.connect(self._path, timeout=30)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA foreign_keys = ON")
        connection.execute("PRAGMA journal_mode = WAL")
        try:
            yield connection
            connection.commit()
        except Exception:
            connection.rollback()
            raise
        finally:
            connection.close()

    @staticmethod
    def _to_item(
        row: sqlite3.Row,
        process_status: ProcessStatus | None = None,
    ) -> DataItem:
        """Convert one row into a domain entity."""

        route = RouteKind(row["route"]) if row["route"] else None
        return DataItem(
            id=int(row["id"]),
            source_path=Path(row["source_path"]),
            relative_path=Path(row["relative_path"]),
            file_hash=str(row["file_hash"]),
            width=int(row["width"]),
            height=int(row["height"]),
            task=TaskType(row["task"]),
            process_status=process_status or ProcessStatus(row["process_status"]),
            review_status=ReviewStatus(row["review_status"]),
            prediction_count=int(row["prediction_count"]),
            max_confidence=float(row["max_confidence"]),
            route=route,
            route_reason=row["route_reason"],
            destination_path=(
                Path(row["destination_path"]) if row["destination_path"] else None
            ),
            model_run=row["model_run"],
            dataset_split=row["dataset_split"],
            error_message=row["error_message"],
            processing_ms=row["processing_ms"],
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
        )

    @staticmethod
    def _encode_labels(labels: tuple[Detection, ...]) -> str:
        """Serialize domain detections."""

        values = [
            {
                "class_id": label.class_id,
                "class_name": label.class_name,
                "confidence": label.confidence,
                "x1": label.x1,
                "y1": label.y1,
                "x2": label.x2,
                "y2": label.y2,
                "polygon": label.polygon,
            }
            for label in labels
        ]
        return json.dumps(values, separators=(",", ":"))

    @staticmethod
    def _decode_labels(value: str) -> tuple[Detection, ...]:
        """Deserialize domain detections."""

        raw: list[dict[str, Any]] = json.loads(value)
        return tuple(
            Detection(
                class_id=int(item["class_id"]),
                class_name=str(item["class_name"]),
                confidence=float(item["confidence"]),
                x1=float(item["x1"]),
                y1=float(item["y1"]),
                x2=float(item["x2"]),
                y2=float(item["y2"]),
                polygon=tuple(
                    (float(point[0]), float(point[1]))
                    for point in item.get("polygon", [])
                ),
            )
            for item in raw
        )

    @staticmethod
    def _label_table(field: str) -> str:
        """Resolve a logical label field to a safe table name."""

        table = {
            "predictions": "predictions",
            "suggested_labels": "suggested_labels",
            "ground_truth": "ground_truth",
        }.get(field)
        if table is None:
            raise ValueError(f"Unknown label field: {field}")
        return table
