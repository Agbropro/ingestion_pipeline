"""Configuration-driven local media routing."""

from __future__ import annotations

import shutil
from pathlib import Path

from ...domain.errors import PathError
from ...domain.models import DataItem, RouteResult
from ...domain.states import RouteKind
from ..config.models import OperationConfig, RoutingConfig


class FileRouter:
    """Copy or move routed media safely."""

    def __init__(
        self,
        source_root: Path,
        routing: RoutingConfig,
        operation: OperationConfig,
    ) -> None:
        self._source_root = source_root.resolve()
        self._routing = routing
        self._operation = operation

    def route_item(self, item: DataItem, result: RouteResult) -> Path | None:
        """Route one source image."""

        base = self._destination(result.kind).resolve()
        relative = (
            item.relative_path
            if self._operation.preserve_structure
            else Path(item.source_path.name)
        )
        destination = (base / relative).resolve()
        if not destination.is_relative_to(base):
            raise PathError(
                f"Routing destination escapes configured root: {destination}"
            )
        if self._operation.dry_run:
            return destination
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists() and not self._operation.overwrite:
            return destination
        if self._operation.mode == "copy":
            shutil.copy2(item.source_path, destination)
        else:
            shutil.move(item.source_path, destination)
        return destination

    def _destination(self, kind: RouteKind) -> Path:
        """Return a destination for a route kind."""

        route = {
            RouteKind.PRE_APPROVED: self._routing.pre_approved,
            RouteKind.NEEDS_REVIEW: self._routing.needs_review,
            RouteKind.NO_DETECTION: self._routing.no_detection,
            RouteKind.CONFIRMED_NEGATIVE: self._routing.confirmed_negative,
            RouteKind.REJECTED: self._routing.rejected,
            RouteKind.FAILED: self._routing.failed,
            RouteKind.APPROVED: self._routing.approved,
        }[kind]
        return route.destination_path
