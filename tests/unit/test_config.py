"""Configuration validation tests."""

from pathlib import Path

import pytest
import yaml  # type: ignore[import-untyped]
from pydantic import ValidationError

from src.domain.errors import ConfigError
from src.infrastructure.config import load_config
from src.infrastructure.config.models import AppConfig
from tests.conftest import make_config


def test_valid_config(tmp_path: Path) -> None:
    """Load the complete configured shape."""

    config = make_config(tmp_path)
    assert config.model.batch_size == 8
    assert config.operation.dry_run is True
    assert config.runtime.discovery_workers == 4
    assert config.runtime.discovery_log_interval == 500
    assert config.runtime.approval_batch_size == 500
    assert 1 <= config.export.copy_workers <= 16
    assert config.export.progress_interval == 250
    assert config.ui.host == "127.0.0.1"


def test_invalid_bands(tmp_path: Path) -> None:
    """Reject confidence bands in the wrong order."""

    config = make_config(tmp_path).model_dump(mode="python")
    config["auto_label"]["review_minimum"] = 0.95
    with pytest.raises(ValidationError, match="review_minimum"):
        AppConfig.model_validate(config)


def test_path_escape(tmp_path: Path) -> None:
    """Reject source child path traversal."""

    config = make_config(tmp_path).model_dump(mode="python")
    config["source"]["child_paths"] = ["../outside"]
    with pytest.raises(ValidationError, match="child_paths"):
        AppConfig.model_validate(config)


def test_export_prefix(tmp_path: Path) -> None:
    """Reject export prefixes that could escape the export root."""

    config = make_config(tmp_path).model_dump(mode="python")
    config["export"]["name_prefix"] = "../unsafe"
    with pytest.raises(ValidationError, match="name_prefix"):
        AppConfig.model_validate(config)


def test_route_overlap(tmp_path: Path) -> None:
    """Reject a routing destination inside the source root."""

    config = make_config(tmp_path).model_dump(mode="python")
    source = Path(config["source"]["root_path"])
    config["routing"]["failed"]["destination_path"] = source / "failed"
    with pytest.raises(ValidationError, match="cannot overlap"):
        AppConfig.model_validate(config)


def test_yaml_error(tmp_path: Path) -> None:
    """Wrap invalid YAML in a readable configuration error."""

    path = tmp_path / "bad.yaml"
    path.write_text("project: [", encoding="utf-8")
    with pytest.raises(ConfigError, match="Invalid YAML"):
        load_config(path)


def test_unknown_key(tmp_path: Path) -> None:
    """Reject unrecognized operational settings."""

    raw = make_config(tmp_path).model_dump(mode="json")
    raw["runtime"]["mystery"] = True
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(ConfigError, match="Extra inputs"):
        load_config(path)
