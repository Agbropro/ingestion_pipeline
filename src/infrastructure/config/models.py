"""Typed configuration models."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ...domain.states import TaskType


class ConfigModel(BaseModel):
    """Reject unknown configuration fields."""

    model_config = ConfigDict(extra="forbid")


class ProjectConfig(ConfigModel):
    """Configure project identity and task."""

    name: str = Field(min_length=1)
    task: TaskType
    class_names: dict[int, str] = Field(default_factory=dict)


class SourceConfig(ConfigModel):
    """Configure source image discovery."""

    root_path: Path
    child_paths: list[Path] = Field(min_length=1)
    exclude_paths: list[Path] = Field(default_factory=list)
    recursive: bool = True
    extensions: list[str] = Field(min_length=1)
    follow_symlinks: bool = False

    @model_validator(mode="after")
    def validate_paths(self) -> SourceConfig:
        """Validate relative child and exclusion paths."""

        paths = [*self.child_paths, *self.exclude_paths]
        if any(path.is_absolute() or ".." in path.parts for path in paths):
            raise ValueError("child_paths and exclude_paths must stay below root_path")
        normalized = []
        for extension in self.extensions:
            if not extension.startswith("."):
                raise ValueError("source extensions must start with a dot")
            normalized.append(extension.lower())
        self.extensions = sorted(set(normalized))
        return self


class ModelConfig(ConfigModel):
    """Configure model inference."""

    backend: Literal["ultralytics"]
    weights_path: Path
    device: str = Field(min_length=1)
    image_size: int = Field(gt=0)
    batch_size: int = Field(gt=0)
    half_precision: bool
    cpu_fallback: bool


class PredictionConfig(ConfigModel):
    """Configure prediction filtering."""

    confidence: float = Field(ge=0.0, le=1.0)
    nms_iou: float = Field(ge=0.0, le=1.0)
    class_agnostic_nms: bool
    maximum_detections: int = Field(gt=0)


class AutoLabelConfig(ConfigModel):
    """Configure suggested-label thresholds."""

    enabled: bool
    auto_accept: float = Field(ge=0.0, le=1.0)
    review_minimum: float = Field(ge=0.0, le=1.0)
    reject_below: float = Field(ge=0.0, le=1.0)
    preserve_predictions: bool
    prediction_field: str = Field(min_length=1)
    suggestion_field: str = Field(min_length=1)
    ground_truth_field: str = Field(min_length=1)
    class_thresholds: dict[int, float] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_bands(self) -> AutoLabelConfig:
        """Validate ordered confidence bands."""

        if self.reject_below > self.review_minimum:
            raise ValueError("reject_below cannot exceed review_minimum")
        if self.review_minimum > self.auto_accept:
            raise ValueError("review_minimum cannot exceed auto_accept")
        if any(not 0.0 <= value <= 1.0 for value in self.class_thresholds.values()):
            raise ValueError("class thresholds must be between 0 and 1")
        fields = {
            self.prediction_field,
            self.suggestion_field,
            self.ground_truth_field,
        }
        if len(fields) != 3:
            raise ValueError("label field names must be distinct")
        return self


class RouteConfig(ConfigModel):
    """Configure one routing destination."""

    destination_path: Path
    review_required: bool = False


class RoutingConfig(ConfigModel):
    """Configure routing destinations."""

    pre_approved: RouteConfig
    needs_review: RouteConfig
    no_detection: RouteConfig
    confirmed_negative: RouteConfig
    rejected: RouteConfig
    failed: RouteConfig
    approved: RouteConfig


class OperationConfig(ConfigModel):
    """Configure filesystem routing behavior."""

    mode: Literal["copy", "move"]
    dry_run: bool
    overwrite: bool
    preserve_structure: bool


class AnnotationConfig(ConfigModel):
    """Configure the external correction backend."""

    backend: Literal["cvat"]
    url: str = Field(pattern=r"^https?://")
    username_env: str = Field(min_length=1)
    password_env: str = Field(min_length=1)


class SplitConfig(ConfigModel):
    """Configure persistent dataset splitting."""

    strategy: Literal["grouped", "hash"]
    group_field: str = Field(min_length=1)
    train: float = Field(gt=0.0, lt=1.0)
    val: float = Field(ge=0.0, lt=1.0)
    test: float = Field(ge=0.0, lt=1.0)
    seed: int
    preserve_existing: bool

    @model_validator(mode="after")
    def validate_ratios(self) -> SplitConfig:
        """Require split ratios to total one."""

        if abs(self.train + self.val + self.test - 1.0) > 1e-9:
            raise ValueError("split ratios must total 1.0")
        return self


class ExportConfig(ConfigModel):
    """Configure immutable dataset exports."""

    root_path: Path
    name_prefix: str = Field(
        default="dataset",
        min_length=1,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9_-]*$",
    )
    format: Literal["yolo"]
    approved_only: bool
    copy_media: bool
    versioned: bool
    copy_workers: int = Field(default=1, gt=0, le=16)
    progress_interval: int = Field(default=250, gt=0)


class StorageConfig(ConfigModel):
    """Configure persistent and cached storage."""

    database_path: Path
    cache_path: Path
    thumbnail_path: Path


class RuntimeConfig(ConfigModel):
    """Configure bounded runtime behavior."""

    worker_count: int = Field(gt=0, le=1)
    queue_size: int = Field(gt=0)
    discovery_workers: int = Field(default=4, gt=0, le=16)
    discovery_log_interval: int = Field(default=500, gt=0)
    approval_batch_size: int = Field(default=500, gt=0, le=2000)
    resume: bool
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
    fail_fast: bool = False


class UiConfig(ConfigModel):
    """Configure the browser review UI."""

    host: str = Field(min_length=1)
    port: int = Field(ge=1, le=65535)
    page_size: int = Field(gt=0, le=200)
    preload_pages: int = Field(ge=0, le=5)
    thumbnail_size: int = Field(gt=0, le=2048)


class AppConfig(ConfigModel):
    """Store the complete validated application configuration."""

    project: ProjectConfig
    source: SourceConfig
    model: ModelConfig
    prediction: PredictionConfig
    auto_label: AutoLabelConfig
    routing: RoutingConfig
    operation: OperationConfig
    annotation: AnnotationConfig
    split: SplitConfig
    export: ExportConfig
    storage: StorageConfig
    runtime: RuntimeConfig
    ui: UiConfig

    @model_validator(mode="after")
    def validate_routes(self) -> AppConfig:
        """Reject source and destination path overlap."""

        source = self.source.root_path.resolve()
        destinations = [
            route.destination_path.resolve()
            for route in (
                self.routing.pre_approved,
                self.routing.needs_review,
                self.routing.no_detection,
                self.routing.confirmed_negative,
                self.routing.rejected,
                self.routing.failed,
                self.routing.approved,
            )
        ]
        for destination in destinations:
            if source.is_relative_to(destination) or destination.is_relative_to(source):
                raise ValueError("routing destinations cannot overlap the source root")
        if self.operation.mode == "move" and self.operation.dry_run:
            return self
        return self
