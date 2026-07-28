"""Start the computer vision data pipeline."""

import logging
from pathlib import Path

from src.bootstrap import build_app
from src.domain.errors import PipelineError
from src.infrastructure.config import load_config
from src.logging_setup import configure_logs

CONFIG_PATH = Path("config.yaml")


def main() -> int:
    """Load configuration and serve the application."""

    try:
        config = load_config(CONFIG_PATH)
        configure_logs(config.runtime.log_level)
        logging.getLogger("APP").info("Using configuration %s", CONFIG_PATH.resolve())
        build_app(config, CONFIG_PATH.resolve()).serve()
    except KeyboardInterrupt:
        logging.getLogger("APP").info("Shutdown requested")
    except (PipelineError, OSError, ValueError) as exc:
        logging.getLogger("APP").critical("Startup failed: %s", exc, exc_info=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
