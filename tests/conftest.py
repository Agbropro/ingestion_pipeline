"""Shared deterministic test helpers."""

from pathlib import Path

import yaml  # type: ignore[import-untyped]
from PIL import Image

from src.infrastructure.config.models import AppConfig


def make_config(tmp_path: Path) -> AppConfig:
    """Build a complete test configuration."""

    raw = yaml.safe_load(Path("config.yaml").read_text(encoding="utf-8"))
    raw["source"]["root_path"] = str(tmp_path / "source")
    raw["source"]["child_paths"] = ["images"]
    raw["model"]["weights_path"] = str(tmp_path / "best.pt")
    raw["operation"]["dry_run"] = True
    for name in raw["routing"]:
        raw["routing"][name]["destination_path"] = str(tmp_path / "routes" / name)
    raw["export"]["root_path"] = str(tmp_path / "exports")
    raw["export"]["name_prefix"] = "test_dataset"
    raw["storage"]["database_path"] = str(tmp_path / "pipeline.db")
    raw["storage"]["cache_path"] = str(tmp_path / "cache")
    raw["storage"]["thumbnail_path"] = str(tmp_path / "cache" / "thumbnails")
    return AppConfig.model_validate(raw)


def make_image(path: Path, color: str = "red") -> None:
    """Create a small valid test image."""

    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (100, 80), color).save(path)
