"""Application dependency composition."""

from pathlib import Path

from .application.services import PipelineService, ReviewService
from .application.settings import AutoLabelSettings, RuntimeSettings
from .infrastructure.cache import ThumbnailCache
from .infrastructure.config import AppConfig
from .infrastructure.datasets import YoloExporter
from .infrastructure.filesystem import FileRouter, ImageDiscovery, LocalMedia
from .infrastructure.inference import YoloAdapter
from .infrastructure.persistence import SqliteRepo
from .presentation.ui.server import UiContext, UiServer


def build_app(config: AppConfig, config_path: Path) -> UiServer:
    """Build concrete dependencies and return the UI server."""

    repo = SqliteRepo(config.storage.database_path)
    repo.initialize()
    discovery = ImageDiscovery(
        config.source,
        config.project.task,
        config.runtime.discovery_workers,
        config.runtime.discovery_log_interval,
        repo.source_paths,
    )
    model = YoloAdapter(config.model, config.prediction, config.project.task)
    router = FileRouter(config.source.root_path, config.routing, config.operation)
    exporter = YoloExporter(config.export, config.split)
    pipeline = PipelineService(
        repo=repo,
        model=model,
        router=router,
        exporter=exporter,
        discovery=discovery.scan_files,
        auto_label=AutoLabelSettings(
            enabled=config.auto_label.enabled,
            auto_accept=config.auto_label.auto_accept,
            review_minimum=config.auto_label.review_minimum,
            reject_below=config.auto_label.reject_below,
            class_thresholds=config.auto_label.class_thresholds,
        ),
        runtime=RuntimeSettings(
            batch_size=min(config.model.batch_size, config.runtime.queue_size),
            fail_fast=config.runtime.fail_fast,
        ),
        class_names=config.project.class_names,
    )
    review = ReviewService(
        repo,
        router,
        config.auto_label.suggestion_field,
        config.auto_label.ground_truth_field,
        config.runtime.approval_batch_size,
    )
    thumbnails = ThumbnailCache(
        config.storage.thumbnail_path,
        config.ui.thumbnail_size,
    )
    media = LocalMedia()
    context = UiContext(
        pipeline=pipeline,
        review=review,
        repo=repo,
        thumbnails=thumbnails,
        media=media,
        config_path=config_path,
        page_size=config.ui.page_size,
        suggestion_field=config.auto_label.suggestion_field,
        ground_truth_field=config.auto_label.ground_truth_field,
        class_names=config.project.class_names,
        dry_run=config.operation.dry_run,
        routing_mode=config.operation.mode,
    )
    return UiServer(config.ui.host, config.ui.port, context)
