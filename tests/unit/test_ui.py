"""Review dashboard state tests."""

from src.presentation.ui.server import export_button, run_button


def test_run_buttons() -> None:
    """Show clear processing lifecycle labels."""

    assert run_button({"status": "idle"}) == ("Start processing", "idle", "")
    assert run_button({"status": "running"}) == (
        "Processing…",
        "running",
        " disabled",
    )
    assert run_button({"status": "finished"}) == (
        "Finished",
        "finished",
        " disabled",
    )
    assert run_button({"status": "failed"}) == ("Retry processing", "failed", "")


def test_export_buttons() -> None:
    """Show background export lifecycle and progress."""

    assert export_button({"status": "idle"}) == (
        "Export approved",
        "idle",
        "",
        "",
    )
    assert export_button({"status": "running", "completed": 250, "total": 1000}) == (
        "Exporting… 250/1000",
        "running",
        " disabled",
        "",
    )
    assert export_button({"status": "finished", "path": "exports/v1"}) == (
        "Export again",
        "finished",
        "",
        "Export finished: exports/v1",
    )
    assert export_button({"status": "failed", "error": "disk full"}) == (
        "Retry export",
        "failed",
        "",
        "Export failed: disk full",
    )
