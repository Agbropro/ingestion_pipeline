"""YAML configuration loading."""

from pathlib import Path

import yaml  # type: ignore[import-untyped]
from pydantic import ValidationError

from ...domain.errors import ConfigError
from .models import AppConfig


def load_config(path: Path) -> AppConfig:
    """Load and validate application configuration."""

    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    except OSError as exc:
        raise ConfigError(f"Unable to read configuration: {path}") from exc
    except yaml.YAMLError as exc:
        raise ConfigError(f"Invalid YAML in configuration: {exc}") from exc
    if not isinstance(raw, dict):
        raise ConfigError("Configuration root must be a mapping")
    try:
        return AppConfig.model_validate(raw)
    except ValidationError as exc:
        raise ConfigError(f"Invalid configuration:\n{exc}") from exc
