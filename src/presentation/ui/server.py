"""Lightweight paginated browser review server."""

# ruff: noqa: E501

from __future__ import annotations

import html
import json
import logging
import math
import mimetypes
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TypeVar, cast
from urllib.parse import parse_qs, urlencode, urlparse

from ...application.services import PipelineService, ReviewService
from ...domain.models import DataItem, Detection
from ...domain.ports import ItemRepo, MediaPort, ThumbnailPort
from ...domain.states import ProcessStatus, ReviewStatus, RouteKind
from .editor import render_editor

LOGGER = logging.getLogger("UI")
StateType = TypeVar("StateType", bound=Enum)


def run_button(state: dict[str, object]) -> tuple[str, str, str]:
    """Return processing button label, state, and disabled attribute."""

    status = str(state.get("status", "idle"))
    if status == "running":
        return "Processing…", status, " disabled"
    if status == "finished":
        return "Finished", status, " disabled"
    if status == "failed":
        return "Retry processing", status, ""
    return "Start processing", "idle", ""


def export_button(state: dict[str, object]) -> tuple[str, str, str, str]:
    """Return export button and summary display values."""

    status = str(state.get("status", "idle"))
    raw_completed = state.get("completed", 0)
    raw_total = state.get("total", 0)
    completed = raw_completed if isinstance(raw_completed, int) else 0
    total = raw_total if isinstance(raw_total, int) else 0
    if status == "running":
        progress = f" {completed}/{total}" if total else ""
        return f"Exporting…{progress}", status, " disabled", ""
    if status == "failed":
        return "Retry export", status, "", f"Export failed: {state.get('error', '')}"
    if status == "finished":
        return "Export again", status, "", f"Export finished: {state.get('path', '')}"
    return "Export approved", "idle", "", ""


def safe_return(return_to: str) -> str:
    """Validate a local dashboard return URL."""

    parsed = urlparse(return_to)
    if parsed.scheme or parsed.netloc or parsed.path != "/":
        return "/"
    values = {
        key: entries
        for key, entries in parse_qs(parsed.query).items()
        if key in {"page", "process", "review", "route", "scroll"}
    }
    query = urlencode(values, doseq=True)
    return f"/?{query}" if query else "/"


@dataclass(frozen=True, slots=True)
class UiContext:
    """Provide UI-facing application dependencies."""

    pipeline: PipelineService
    review: ReviewService
    repo: ItemRepo
    thumbnails: ThumbnailPort
    media: MediaPort
    config_path: Path
    page_size: int
    suggestion_field: str
    ground_truth_field: str
    class_names: dict[int, str]
    dry_run: bool
    routing_mode: str


class UiServer:
    """Serve a local review UI over HTTP."""

    def __init__(self, host: str, port: int, context: UiContext) -> None:
        handler = self._build_handler(context)
        self._server = ThreadingHTTPServer((host, port), handler)

    def serve(self) -> None:
        """Serve until interrupted."""

        host, port = self._server.server_address[:2]
        LOGGER.info("Review UI listening on http://%s:%s", host, port)
        try:
            self._server.serve_forever()
        finally:
            self._server.server_close()
            LOGGER.info("Review UI stopped")

    @staticmethod
    def _build_handler(context: UiContext) -> type[BaseHTTPRequestHandler]:
        """Bind application dependencies to a request handler."""

        class RequestHandler(BaseHTTPRequestHandler):
            """Handle UI and media requests."""

            def do_GET(self) -> None:
                """Handle list, status, and thumbnail requests."""

                parsed = urlparse(self.path)
                if parsed.path == "/":
                    self._render_index(parse_qs(parsed.query))
                    return
                if parsed.path == "/api/status":
                    self._send_json(context.pipeline.run_state())
                    return
                if parsed.path.startswith("/edit/"):
                    self._render_editor(parsed.path, parsed.query)
                    return
                if parsed.path.startswith("/media/"):
                    self._send_media(parsed.path)
                    return
                if parsed.path.startswith("/thumbnails/"):
                    self._send_thumb(parsed.path)
                    return
                self.send_error(HTTPStatus.NOT_FOUND)

            def do_POST(self) -> None:
                """Handle pipeline and review actions."""

                parsed = urlparse(self.path)
                if parsed.path.startswith("/api/items/") and parsed.path.endswith(
                    "/labels"
                ):
                    try:
                        self._save_labels(parsed.path)
                    except Exception as exc:
                        LOGGER.exception("Label correction failed")
                        self._send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
                    return
                body = self._read_form()
                return_to = body.get("return_to", ["/"])[0]
                raw_item = body.get("item_id", [None])[0]
                item_id = int(raw_item) if raw_item is not None else None
                scroll_y = body.get("scroll_y", [None])[0]
                try:
                    if parsed.path == "/actions/annotate":
                        if item_id is None:
                            raise ValueError("Correction action requires an item")
                        context.review.send_annotation(item_id)
                        parsed_return = urlparse(safe_return(return_to))
                        values = parse_qs(parsed_return.query)
                        if scroll_y is not None:
                            try:
                                position = max(int(float(scroll_y)), 0)
                            except ValueError:
                                position = 0
                            values["scroll"] = [str(position)]
                        return_to = f"/?{urlencode(values, doseq=True)}"
                        query = urlencode({"return_to": return_to})
                        self._redirect_path(f"/edit/{item_id}?{query}")
                        return
                    message = self._run_action(parsed.path, body)
                    self._redirect_result(message, return_to, item_id, scroll_y)
                except Exception as exc:
                    LOGGER.exception("UI action failed")
                    self._redirect_result(
                        f"Error: {exc}",
                        return_to,
                        item_id,
                        scroll_y,
                    )

            def log_message(self, pattern: str, *args: object) -> None:
                """Send access records through structured logging."""

                LOGGER.debug(pattern, *args)

            def _run_action(
                self,
                path: str,
                body: dict[str, list[str]],
            ) -> str:
                """Run one explicit mutation."""

                if path == "/actions/discover":
                    return f"Registered {context.pipeline.discover_data()} new images"
                if path == "/actions/start":
                    started = context.pipeline.start_run()
                    return (
                        "Processing started"
                        if started
                        else "Processing already running"
                    )
                if path == "/actions/stop":
                    context.pipeline.stop_run()
                    return "Stop requested"
                if path == "/actions/approve-all":
                    approved, skipped = context.review.approve_all()
                    return (
                        f"Approved {approved} positive samples; "
                        f"skipped {skipped} items requiring individual review"
                    )
                if path == "/actions/remove-approved":
                    if context.pipeline.export_state().get("running"):
                        raise ValueError(
                            "Wait for the active export before removing approvals"
                        )
                    removed = context.review.remove_approved()
                    return (
                        f"Returned {removed} approved or exported samples "
                        "to needs_review"
                    )
                if path == "/actions/export":
                    started = context.pipeline.start_export()
                    return (
                        "Export started in background"
                        if started
                        else "Export already running"
                    )
                item_id = int(body.get("item_id", ["0"])[0])
                actions: dict[str, Callable[[int], None]] = {
                    "/actions/approve": context.review.approve_item,
                    "/actions/reject": context.review.reject_item,
                }
                action = actions.get(path)
                if action is None:
                    raise ValueError(f"Unknown action: {path}")
                action(item_id)
                return f"Updated item {item_id}"

            def _render_index(self, query: dict[str, list[str]]) -> None:
                """Render one paginated review page."""

                page = max(int(query.get("page", ["1"])[0]), 1)
                process = self._parse_state(
                    query.get("process", [""])[0],
                    ProcessStatus,
                )
                review = self._parse_state(
                    query.get("review", [""])[0],
                    ReviewStatus,
                )
                route = self._parse_state(
                    query.get("route", [""])[0],
                    RouteKind,
                )
                items, total = context.repo.list_items(
                    page,
                    context.page_size,
                    process,
                    review,
                    route,
                )
                return_to = self._return_path(query, page)
                cards = []
                for item in items:
                    if item.id is None:
                        continue
                    cards.append(self._item_card(item, return_to))
                pages = max((total + context.page_size - 1) // context.page_size, 1)
                message = html.escape(query.get("message", [""])[0])
                pipeline_state = context.pipeline.run_state()
                run_label, run_state, run_disabled = run_button(pipeline_state)
                raw_export = pipeline_state.get("export", {})
                export_state = raw_export if isinstance(raw_export, dict) else {}
                (
                    export_label,
                    export_status,
                    export_disabled,
                    export_summary,
                ) = export_button(export_state)
                content = _PAGE.format(
                    config=html.escape(str(context.config_path)),
                    run_label=run_label,
                    run_state=run_state,
                    run_disabled=run_disabled,
                    export_label=html.escape(export_label),
                    export_state=html.escape(export_status, quote=True),
                    export_disabled=export_disabled,
                    export_summary=(
                        f'<div class="sub">{html.escape(export_summary)}</div>'
                        if export_summary
                        else ""
                    ),
                    bulk_warning=html.escape(
                        self._bulk_warning(),
                        quote=True,
                    ),
                    remove_warning=html.escape(
                        self._remove_warning(),
                        quote=True,
                    ),
                    remove_disabled=(" disabled" if export_status == "running" else ""),
                    message=f'<div class="message">{message}</div>' if message else "",
                    filters=self._filter_form(process, review, route),
                    cards="".join(cards)
                    or '<div class="empty">No matching samples.</div>',
                    page=page,
                    pages=pages,
                    total=total,
                    previous=self._page_link(query, max(page - 1, 1)),
                    following=self._page_link(query, min(page + 1, pages)),
                )
                self._send_html(content)

            @staticmethod
            def _bulk_warning() -> str:
                """Describe the effect of bulk approval."""

                base = (
                    "Approve every reviewable positive sample? "
                    "No-detection samples remain for individual review."
                )
                if context.dry_run:
                    return f"{base} Routing stays in dry-run mode."
                return (
                    f"{base} Active {context.routing_mode} routing will also "
                    "write files to approved destinations."
                )

            @staticmethod
            def _remove_warning() -> str:
                """Describe the effect of removing all approvals."""

                return (
                    "Clear every approved or exported selection and return it to "
                    "needs_review? Active ground truth will be removed. Predictions, "
                    "suggestions, source files, routed copies, and existing export "
                    "folders stay unchanged."
                )

            def _item_card(self, item: DataItem, return_to: str) -> str:
                """Render one sample card."""

                if item.id is None:
                    raise ValueError("UI item must have a persistent identifier")
                item_id = int(item.id)
                route = item.route
                error = item.error_message
                meta = (
                    f"{item.width}×{item.height} · "
                    f"{item.prediction_count} predictions · "
                    f"max {item.max_confidence:.3f}"
                )
                return _CARD.format(
                    item_id=item_id,
                    source=html.escape(str(item.relative_path)),
                    process=html.escape(item.process_status.value),
                    review=html.escape(item.review_status.value),
                    route=html.escape(route.value if route else "unrouted"),
                    reason=html.escape(item.route_reason or ""),
                    meta=html.escape(meta),
                    thumb_version=int(item.updated_at.timestamp() * 1_000_000),
                    error=(
                        f'<p class="error">{html.escape(error)}</p>' if error else ""
                    ),
                    actions=self._item_actions(item, return_to),
                )

            def _item_actions(self, item: DataItem, return_to: str) -> str:
                """Render only valid review actions."""

                if item.id is None:
                    return ""
                approve_states = {
                    ReviewStatus.PRE_APPROVED,
                    ReviewStatus.NEEDS_REVIEW,
                    ReviewStatus.REVIEWED,
                }
                correct_states = {
                    ReviewStatus.PRE_APPROVED,
                    ReviewStatus.NEEDS_REVIEW,
                    ReviewStatus.IN_ANNOTATION,
                    ReviewStatus.REVIEWED,
                    ReviewStatus.APPROVED,
                    ReviewStatus.REJECTED,
                }
                reject_states = {
                    ReviewStatus.PRE_APPROVED,
                    ReviewStatus.NEEDS_REVIEW,
                    ReviewStatus.IN_ANNOTATION,
                    ReviewStatus.REVIEWED,
                    ReviewStatus.APPROVED,
                }
                actions = [
                    self._action_form(
                        "/actions/approve",
                        item.id,
                        "Approve",
                        item.review_status in approve_states,
                        return_to,
                    ),
                    self._action_form(
                        "/actions/annotate",
                        item.id,
                        (
                            "Continue editing"
                            if item.review_status is ReviewStatus.IN_ANNOTATION
                            else "Correct"
                        ),
                        item.review_status in correct_states,
                        return_to,
                    ),
                    self._action_form(
                        "/actions/reject",
                        item.id,
                        "Reject",
                        item.review_status in reject_states,
                        return_to,
                        "danger",
                    ),
                ]
                return "".join(actions)

            @staticmethod
            def _action_form(
                path: str,
                item_id: int,
                label: str,
                enabled: bool,
                return_to: str,
                style: str = "",
            ) -> str:
                """Render one action form or disabled button."""

                escaped_label = html.escape(label)
                css = f' class="{style}"' if style else ""
                if not enabled:
                    return (
                        f"<span><button{css} disabled "
                        f'title="Action unavailable for this status">'
                        f"{escaped_label}</button></span>"
                    )
                return (
                    f'<form method="post" action="{path}">'
                    f'<input type="hidden" name="item_id" value="{item_id}">'
                    f'<input type="hidden" name="return_to" '
                    f'value="{html.escape(return_to, quote=True)}">'
                    '<input type="hidden" name="scroll_y" value="">'
                    f"<button{css}>{escaped_label}</button></form>"
                )

            def _render_editor(self, path: str, query: str) -> None:
                """Render the correction editor for one item."""

                item_id = self._path_id(path)
                item = context.repo.get_item(item_id)
                if item is None:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                if item.review_status is not ReviewStatus.IN_ANNOTATION:
                    self.send_error(
                        HTTPStatus.CONFLICT,
                        "Use Correct to start an annotation session",
                    )
                    return
                if context.repo.has_labels(item_id, context.ground_truth_field):
                    labels = context.repo.get_labels(
                        item_id,
                        context.ground_truth_field,
                    )
                else:
                    labels = context.repo.get_labels(item_id, context.suggestion_field)
                class_names = dict(context.class_names)
                for label in labels:
                    class_names.setdefault(label.class_id, label.class_name)
                return_to = parse_qs(query).get("return_to", ["/"])[0]
                return_to = safe_return(return_to)
                self._send_html(render_editor(item, labels, class_names, return_to))

            def _send_media(self, path: str) -> None:
                """Stream one full-resolution source image."""

                item_id = self._path_id(path)
                item = context.repo.get_item(item_id)
                if item is None:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                try:
                    media_path = context.media.get_media(item)
                    size = media_path.stat().st_size
                    stream = media_path.open("rb")
                except OSError:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header(
                    "Content-Type",
                    mimetypes.guess_type(media_path.name)[0]
                    or "application/octet-stream",
                )
                self.send_header("Content-Length", str(size))
                self.send_header("Cache-Control", "private, max-age=3600")
                self.send_header("X-Content-Type-Options", "nosniff")
                self.end_headers()
                with stream:
                    for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                        self.wfile.write(chunk)

            def _save_labels(self, path: str) -> None:
                """Validate and save browser-corrected labels."""

                item_id = self._path_id(path.removesuffix("/labels"))
                item = context.repo.get_item(item_id)
                if item is None:
                    raise ValueError(f"Unknown item: {item_id}")
                payload = self._read_json()
                raw_labels = payload.get("labels")
                if not isinstance(raw_labels, list):
                    raise ValueError("labels must be a list")
                if len(raw_labels) > 1000:
                    raise ValueError("labels cannot contain more than 1000 boxes")
                labels = tuple(
                    self._parse_label(raw)
                    for raw in raw_labels
                    if isinstance(raw, dict)
                )
                if len(labels) != len(raw_labels):
                    raise ValueError("every label must be an object")
                approve = payload.get("approve", False)
                if not isinstance(approve, bool):
                    raise ValueError("approve must be a boolean")
                context.review.save_correction(item_id, labels)
                if approve:
                    context.review.approve_item(item_id)
                message = (
                    f"Saved and approved {len(labels)} corrected labels"
                    if approve
                    else f"Saved {len(labels)} corrected labels for review"
                )
                self._send_json({"message": message})

            @staticmethod
            def _parse_label(raw: dict[str, object]) -> Detection:
                """Convert one correction payload into a detection."""

                try:
                    raw_class = raw["class_id"]
                    raw_coordinates = [raw[key] for key in ("x1", "y1", "x2", "y2")]
                    raw_name = raw["class_name"]
                except KeyError as exc:
                    raise ValueError("A corrected label is invalid") from exc
                if not isinstance(raw_name, str):
                    raise ValueError("Corrected class name must be text")
                class_name = raw_name.strip()
                numeric = (str, int, float)
                if isinstance(raw_class, bool) or not isinstance(raw_class, numeric):
                    raise ValueError("Corrected class ID must be numeric")
                if any(
                    isinstance(value, bool) or not isinstance(value, numeric)
                    for value in raw_coordinates
                ):
                    raise ValueError("Corrected coordinates must be numeric")
                try:
                    class_id = int(raw_class)
                    coordinates = [
                        float(cast(str | int | float, value))
                        for value in raw_coordinates
                    ]
                except ValueError as exc:
                    raise ValueError("A corrected label is invalid") from exc
                if not all(math.isfinite(value) for value in coordinates):
                    raise ValueError("Corrected coordinates must be finite")
                if not class_name:
                    class_name = f"class_{class_id}"
                return Detection(
                    class_id=class_id,
                    class_name=class_name,
                    confidence=1.0,
                    x1=coordinates[0],
                    y1=coordinates[1],
                    x2=coordinates[2],
                    y2=coordinates[3],
                )

            def _send_thumb(self, path: str) -> None:
                """Serve one cached thumbnail."""

                try:
                    item_id = int(path.rsplit("/", 1)[-1])
                except ValueError:
                    self.send_error(HTTPStatus.BAD_REQUEST)
                    return
                item = context.repo.get_item(item_id)
                if item is None:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                labels = self._display_labels(item_id)
                thumb = context.thumbnails.get_thumb(item, labels)
                try:
                    payload = thumb.read_bytes()
                except OSError:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                self.send_response(HTTPStatus.OK)
                self.send_header(
                    "Content-Type",
                    mimetypes.guess_type(thumb.name)[0] or "image/jpeg",
                )
                self.send_header("Content-Length", str(len(payload)))
                self.send_header("Cache-Control", "private, max-age=86400")
                self.end_headers()
                self.wfile.write(payload)

            @staticmethod
            def _display_labels(item_id: int) -> tuple[Detection, ...]:
                """Prefer corrected ground truth for card previews."""

                if context.repo.has_labels(item_id, context.ground_truth_field):
                    return context.repo.get_labels(
                        item_id,
                        context.ground_truth_field,
                    )
                return context.repo.get_labels(item_id, context.suggestion_field)

            def _filter_form(
                self,
                process: ProcessStatus | None,
                review: ReviewStatus | None,
                route: RouteKind | None,
            ) -> str:
                """Render status filter controls."""

                return _FILTERS.format(
                    process=self._options(ProcessStatus, process),
                    review=self._options(ReviewStatus, review),
                    route=self._options(RouteKind, route),
                )

            @staticmethod
            def _options(enum: type[StateType], selected: StateType | None) -> str:
                """Render enum options."""

                options = ['<option value="">All</option>']
                for state in enum:
                    marker = " selected" if state == selected else ""
                    options.append(
                        f'<option value="{state.value}"{marker}>{state.value}</option>'
                    )
                return "".join(options)

            @staticmethod
            def _parse_state(
                value: str,
                enum: type[StateType],
            ) -> StateType | None:
                """Parse an optional enum query value."""

                return enum(value) if value else None

            @staticmethod
            def _page_link(query: dict[str, list[str]], page: int) -> str:
                """Preserve filters in a pagination link."""

                values = {
                    key: entries[0]
                    for key, entries in query.items()
                    if key != "message" and entries
                }
                values["page"] = str(page)
                return f"/?{urlencode(values)}"

            @staticmethod
            def _return_path(query: dict[str, list[str]], page: int) -> str:
                """Build a safe return path for card actions."""

                values = {
                    key: entries[0]
                    for key, entries in query.items()
                    if key in {"process", "review", "route"} and entries
                }
                values["page"] = str(page)
                return f"/?{urlencode(values)}"

            def _read_form(self) -> dict[str, list[str]]:
                """Read a bounded URL-encoded request body."""

                length = min(int(self.headers.get("Content-Length", "0")), 16_384)
                payload = self.rfile.read(length).decode("utf-8")
                return parse_qs(payload)

            def _read_json(self) -> dict[str, object]:
                """Read a bounded JSON request body."""

                declared = int(self.headers.get("Content-Length", "0"))
                if declared <= 0 or declared > 1_048_576:
                    raise ValueError("JSON request size is invalid")
                try:
                    payload = json.loads(self.rfile.read(declared))
                except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                    raise ValueError("Request body must be valid JSON") from exc
                if not isinstance(payload, dict):
                    raise ValueError("JSON request must be an object")
                return payload

            @staticmethod
            def _path_id(path: str) -> int:
                """Parse an item identifier from a URL path."""

                try:
                    item_id = int(path.rstrip("/").rsplit("/", 1)[-1])
                except ValueError as exc:
                    raise ValueError("URL contains an invalid item identifier") from exc
                if item_id <= 0:
                    raise ValueError("Item identifier must be positive")
                return item_id

            def _redirect(self, message: str) -> None:
                """Redirect to the list with a result message."""

                self._redirect_result(message, "/", None, None)

            def _redirect_result(
                self,
                message: str,
                return_to: str,
                item_id: int | None,
                scroll_y: str | None,
            ) -> None:
                """Redirect to a filtered page and optional card anchor."""

                parsed = urlparse(safe_return(return_to))
                values = {
                    key: entries
                    for key, entries in parse_qs(parsed.query).items()
                    if key in {"page", "process", "review", "route"}
                }
                values["message"] = [message]
                if scroll_y is not None:
                    try:
                        position = max(int(float(scroll_y)), 0)
                    except ValueError:
                        position = 0
                    values["scroll"] = [str(position)]
                query = urlencode(values, doseq=True)
                anchor = f"#item-{item_id}" if item_id is not None else ""
                self._redirect_path(f"/?{query}{anchor}")

            def _redirect_path(self, path: str) -> None:
                """Redirect to a local application path."""

                self.send_response(HTTPStatus.SEE_OTHER)
                self.send_header("Location", path)
                self.end_headers()

            def _send_html(self, content: str) -> None:
                """Send an HTML response."""

                payload = content.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def _send_json(
                self,
                data: object,
                status_code: HTTPStatus = HTTPStatus.OK,
            ) -> None:
                """Send a JSON response."""

                payload = json.dumps(data).encode("utf-8")
                self.send_response(status_code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        return RequestHandler


_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>CV Data Pipeline</title>
<style>
:root {{ color-scheme: dark; --bg:#0b1020; --panel:#151c30; --line:#27314d;
--text:#e8edf7; --muted:#96a2bb; --accent:#1adea3; --danger:#ff6b79; }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--text);
font:14px/1.45 system-ui,sans-serif; }}
header {{ position:sticky; top:0; z-index:2; padding:18px 24px; background:#0b1020ee;
border-bottom:1px solid var(--line); backdrop-filter:blur(12px); }}
h1 {{ margin:0 0 4px; font-size:22px; }}
.sub,.meta {{ color:var(--muted); }}
main {{ max-width:1440px; margin:auto; padding:24px; }}
.toolbar,.filters,.pagination {{ display:flex; flex-wrap:wrap; gap:10px; align-items:center; }}
.toolbar {{ margin-top:14px; }}
button,.button,select {{ border:1px solid var(--line); border-radius:8px; padding:9px 12px;
background:#1c2640; color:var(--text); cursor:pointer; text-decoration:none; }}
button.primary {{ background:var(--accent); color:#05251c; border-color:var(--accent); font-weight:700; }}
button.danger {{ color:var(--danger); }}
button:disabled {{ opacity:.55; cursor:not-allowed; }}
.filters {{ padding:14px; margin-bottom:18px; background:var(--panel); border-radius:12px; }}
.message {{ padding:12px; margin-bottom:14px; border:1px solid #187c64; border-radius:8px; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(270px,1fr)); gap:16px; }}
.card {{ overflow:hidden; background:var(--panel); border:1px solid var(--line); border-radius:12px; }}
.card {{ scroll-margin-top:155px; }}
.card img {{ display:block; width:100%; height:220px; object-fit:contain; background:#070b14; }}
.body {{ padding:14px; }}
.path {{ overflow:hidden; text-overflow:ellipsis; white-space:nowrap; font-weight:650; }}
.badges {{ display:flex; flex-wrap:wrap; gap:6px; margin:10px 0; }}
.badge {{ border:1px solid var(--line); border-radius:999px; padding:3px 8px; font-size:12px; }}
.actions {{ display:flex; gap:7px; margin-top:12px; }}
.actions form,.actions span {{ flex:1; }}
.actions button {{ width:100%; padding:7px; }}
.actions button:disabled {{ opacity:.38; cursor:not-allowed; }}
.error {{ color:var(--danger); }}
.pagination {{ justify-content:center; margin:24px; }}
.empty {{ padding:60px; text-align:center; color:var(--muted); }}
label {{ color:var(--muted); }}
</style>
</head>
<body>
<header>
  <h1>CV Data Pipeline</h1>
  <div class="sub">Active configuration: {config}</div>
  <div class="toolbar">
    <form id="discover-form" method="post" action="/actions/discover">
      <button id="discover-button" class="primary">Discover</button>
    </form>
    <form method="post" action="/actions/start">
      <button id="start-processing" data-run-state="{run_state}"{run_disabled}>{run_label}</button>
    </form>
    <form method="post" action="/actions/stop"><button>Stop safely</button></form>
    <form id="approve-all-form" method="post" action="/actions/approve-all"
      onsubmit="if (!confirm('{bulk_warning}')) return false; this.querySelector('button').textContent='Approving…'; this.querySelector('button').disabled=true; return true">
      <button id="approve-all-button">Approve all positives</button>
    </form>
    <form id="remove-approved-form" method="post" action="/actions/remove-approved"
      onsubmit="if (!confirm('{remove_warning}')) return false; this.querySelector('button').textContent='Removing…'; this.querySelector('button').disabled=true; return true">
      <button id="remove-approved-button" class="danger"{remove_disabled}>Remove all approved</button>
    </form>
    <form method="post" action="/actions/export">
      <button id="export-button" data-export-state="{export_state}"{export_disabled}>{export_label}</button>
    </form>
  </div>
  {export_summary}
</header>
<main>
  {message}
  {filters}
  <div class="sub" style="margin-bottom:12px">{total} matching samples</div>
  <div class="grid">{cards}</div>
  <nav class="pagination">
    <a class="button" href="{previous}">Previous</a>
    <span>Page {page} of {pages}</span>
    <a class="button" href="{following}">Next</a>
  </nav>
</main>
<script>
const viewKey = "cv-pipeline-review-view";
const currentParams = new URLSearchParams(window.location.search);
const viewFields = ["page", "process", "review", "route", "scroll"];
const hasViewState = viewFields.some(field => currentParams.has(field));
let storedView = null;
try {{
  storedView = window.localStorage.getItem(viewKey);
}} catch (error) {{
  console.debug("Review view storage unavailable", error);
}}
const restoringView = !hasViewState && !currentParams.has("message") &&
  storedView !== null && storedView !== "/";
if (restoringView) window.location.replace(storedView);

function rememberView() {{
  if (restoringView) return;
  const target = new URL(window.location.href);
  target.searchParams.delete("message");
  target.searchParams.set("scroll", String(Math.max(Math.round(window.scrollY), 0)));
  target.hash = "";
  try {{
    window.localStorage.setItem(viewKey, `${{target.pathname}}${{target.search}}`);
  }} catch (error) {{
    console.debug("Review view storage unavailable", error);
  }}
}}
window.addEventListener("pagehide", rememberView);

document.querySelectorAll(".actions form").forEach(form => {{
  form.addEventListener("submit", () => {{
    const field = form.querySelector('input[name="scroll_y"]');
    if (field) field.value = String(window.scrollY);
  }});
}});
document.getElementById("discover-form").addEventListener("submit", () => {{
  const button = document.getElementById("discover-button");
  button.textContent = "Discovering…";
  button.disabled = true;
}});
const savedScroll = new URLSearchParams(window.location.search).get("scroll");
if (savedScroll !== null) {{
  window.requestAnimationFrame(() => window.scrollTo(0, Number(savedScroll)));
}}
const startButton = document.getElementById("start-processing");
const exportButton = document.getElementById("export-button");
const removeButton = document.getElementById("remove-approved-button");
let observedRun = startButton.dataset.runState === "running";
let observedExport = exportButton.dataset.exportState === "running";
function showRun(state) {{
  startButton.dataset.runState = state;
  if (state === "running") {{
    startButton.textContent = "Processing…";
    startButton.disabled = true;
    return;
  }}
  if (state === "finished") {{
    startButton.textContent = "Finished";
    startButton.disabled = true;
    return;
  }}
  startButton.textContent = state === "failed" ? "Retry processing" : "Start processing";
  startButton.disabled = false;
}}
function showExport(state) {{
  const status = state.status || "idle";
  exportButton.dataset.exportState = status;
  if (status === "running") {{
    const progress = state.total ? ` ${{state.completed}}/${{state.total}}` : "";
    exportButton.textContent = `Exporting…${{progress}}`;
    exportButton.disabled = true;
    removeButton.disabled = true;
    return;
  }}
  exportButton.textContent = status === "failed" ? "Retry export" :
    status === "finished" ? "Export again" : "Export approved";
  exportButton.disabled = false;
  removeButton.disabled = false;
}}
async function refreshState() {{
  try {{
    const response = await fetch("/api/status", {{cache:"no-store"}});
    const state = await response.json();
    if (state.status === "running") {{
      observedRun = true;
      showRun("running");
    }} else showRun(state.status);
    const exportState = state.export || {{status:"idle"}};
    if (exportState.status === "running") observedExport = true;
    showExport(exportState);
    const runFinished = observedRun && state.status !== "running";
    const exportFinished = observedExport && exportState.status !== "running";
    if (runFinished || exportFinished) {{
      window.location.reload();
      return;
    }}
    if (state.status === "running" || exportState.status === "running")
      window.setTimeout(refreshState, 1200);
  }} catch (error) {{
    console.debug("Status refresh unavailable", error);
    window.setTimeout(refreshState, 3000);
  }}
}}
window.setTimeout(refreshState, 1200);
</script>
</body>
</html>"""

_FILTERS = """<form class="filters" method="get" action="/">
<label>Processing <select name="process">{process}</select></label>
<label>Review <select name="review">{review}</select></label>
<label>Route <select name="route">{route}</select></label>
<button type="submit">Apply filters</button>
</form>"""

_CARD = """<article class="card" id="item-{item_id}">
<img loading="lazy" src="/thumbnails/{item_id}?v={thumb_version}" alt="">
<div class="body">
  <div class="path" title="{source}">{source}</div>
  <div class="badges">
    <span class="badge">{process}</span><span class="badge">{review}</span>
    <span class="badge">{route}</span>
  </div>
  <div class="meta">{meta}</div><div class="meta">{reason}</div>{error}
  <div class="actions">{actions}</div>
</div>
</article>"""
