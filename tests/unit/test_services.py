"""Application background-service tests."""

import threading
import time
from pathlib import Path

from src.application.services import PipelineService
from src.application.settings import AutoLabelSettings, RuntimeSettings
from src.domain.models import ExportProgress


class ExportRepo:
    """Provide the repository behavior needed by export tests."""

    def __init__(self) -> None:
        self.assignments: dict[int, str] = {}

    @staticmethod
    def approved_items() -> list[object]:
        """Return a placeholder approved-item collection."""

        return []

    def finalize_export(self, assignments: dict[int, str]) -> None:
        """Capture finalized assignments."""

        self.assignments = assignments


class BlockingExporter:
    """Hold an export open until the test releases it."""

    def __init__(self) -> None:
        self.started = threading.Event()
        self.release = threading.Event()

    def export_data(
        self,
        items: object,
        class_names: dict[int, str],
        progress: object,
    ) -> tuple[Path, list[int], dict[int, str]]:
        """Report progress and wait for release."""

        del items, class_names
        callback = progress
        assert callable(callback)
        callback(ExportProgress(0, 1, 0, 0.0, 0.0, 0.0, 0.0))
        self.started.set()
        assert self.release.wait(1)
        callback(ExportProgress(1, 1, 100, 0.1, 10.0, 1000.0, 0.0))
        return Path("exports/test_v001"), [1], {1: "train"}


def test_background_export() -> None:
    """Run export asynchronously and expose bounded progress."""

    repo = ExportRepo()
    exporter = BlockingExporter()
    service = PipelineService(
        repo=repo,  # type: ignore[arg-type]
        model=object(),  # type: ignore[arg-type]
        router=object(),  # type: ignore[arg-type]
        exporter=exporter,  # type: ignore[arg-type]
        discovery=lambda: [],
        auto_label=AutoLabelSettings(True, 0.9, 0.4, 0.4, {}),
        runtime=RuntimeSettings(8, False),
        class_names={},
    )
    assert service.start_export() is True
    assert exporter.started.wait(1)
    assert service.export_state()["status"] == "running"
    exporter.release.set()
    deadline = time.monotonic() + 1
    while service.export_state()["status"] == "running":
        assert time.monotonic() < deadline
        time.sleep(0.01)
    state = service.export_state()
    assert state["status"] == "finished"
    assert state["completed"] == 1
    assert state["path"] == "exports/test_v001"
    assert repo.assignments == {1: "train"}
