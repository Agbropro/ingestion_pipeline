"""Ultralytics YOLO model adapter."""

from __future__ import annotations

import logging
from collections.abc import Callable
from importlib.metadata import PackageNotFoundError, version
from typing import Any

from ...domain.models import DataItem, Detection, Prediction
from ...domain.states import TaskType
from ..config.models import ModelConfig, PredictionConfig

LOGGER = logging.getLogger("INFERENCE")


class YoloAdapter:
    """Run reusable Ultralytics inference and convert results."""

    def __init__(
        self,
        model: ModelConfig,
        prediction: PredictionConfig,
        task: TaskType,
        model_factory: Callable[[str], Any] | None = None,
    ) -> None:
        self._config = model
        self._prediction = prediction
        self._task = task
        self._factory = model_factory
        self._model: Any | None = None

    def predict(self, items: list[DataItem], run_id: str) -> list[Prediction]:
        """Predict one bounded item batch."""

        if not items:
            return []
        model = self._get_model()
        arguments = self._arguments(items, self._config.device)
        try:
            results = model.predict(**arguments)
        except RuntimeError:
            if not self._config.cpu_fallback or self._config.device == "cpu":
                raise
            LOGGER.warning("CUDA inference failed; retrying configured CPU fallback")
            results = model.predict(**self._arguments(items, "cpu"))
        return [
            self._convert(item, result, run_id)
            for item, result in zip(items, results, strict=True)
        ]

    def _get_model(self) -> Any:
        """Load the configured model once."""

        if self._model is not None:
            return self._model
        factory = self._factory
        if factory is None:
            from ultralytics import YOLO  # type: ignore[attr-defined]

            factory = YOLO
        self._model = factory(str(self._config.weights_path))
        LOGGER.info(
            "Loaded model %s on %s",
            self._config.weights_path,
            self._config.device,
        )
        return self._model

    def _arguments(self, items: list[DataItem], device: str) -> dict[str, Any]:
        """Build explicitly forwarded Ultralytics arguments."""

        return {
            "source": [str(item.source_path) for item in items],
            "conf": self._prediction.confidence,
            "iou": self._prediction.nms_iou,
            "agnostic_nms": self._prediction.class_agnostic_nms,
            "max_det": self._prediction.maximum_detections,
            "imgsz": self._config.image_size,
            "device": device,
            "half": self._config.half_precision and device != "cpu",
            "verbose": False,
            "stream": False,
        }

    def _convert(self, item: DataItem, result: Any, run_id: str) -> Prediction:
        """Convert one backend result into a domain prediction."""

        if self._task is TaskType.CLASSIFICATION:
            detections = self._convert_class(item, result)
        else:
            detections = self._convert_boxes(result)
        try:
            model_version = version("ultralytics")
        except PackageNotFoundError:
            model_version = "unknown"
        return Prediction(
            item_id=item.id or 0,
            detections=detections,
            model_name="ultralytics",
            model_version=model_version,
            weights_path=str(self._config.weights_path),
            run_id=run_id,
            confidence=self._prediction.confidence,
            nms_iou=self._prediction.nms_iou,
        )

    @staticmethod
    def _convert_boxes(result: Any) -> tuple[Detection, ...]:
        """Convert detection or segmentation boxes."""

        boxes = getattr(result, "boxes", None)
        if boxes is None:
            return ()
        names = getattr(result, "names", {})
        polygons = getattr(getattr(result, "masks", None), "xy", None)
        converted: list[Detection] = []
        xyxy = boxes.xyxy.detach().cpu().tolist()
        classes = boxes.cls.detach().cpu().tolist()
        confidences = boxes.conf.detach().cpu().tolist()
        for index, (coordinates, class_id, confidence) in enumerate(
            zip(xyxy, classes, confidences, strict=True)
        ):
            polygon: tuple[tuple[float, float], ...] = ()
            if polygons is not None and index < len(polygons):
                polygon = tuple(
                    (float(point[0]), float(point[1])) for point in polygons[index]
                )
            numeric_id = int(class_id)
            converted.append(
                Detection(
                    class_id=numeric_id,
                    class_name=str(names.get(numeric_id, numeric_id)),
                    confidence=float(confidence),
                    x1=float(coordinates[0]),
                    y1=float(coordinates[1]),
                    x2=float(coordinates[2]),
                    y2=float(coordinates[3]),
                    polygon=polygon,
                )
            )
        return tuple(converted)

    @staticmethod
    def _convert_class(item: DataItem, result: Any) -> tuple[Detection, ...]:
        """Convert top-one classification output."""

        probabilities = getattr(result, "probs", None)
        if probabilities is None:
            return ()
        class_id = int(probabilities.top1)
        confidence = float(probabilities.top1conf.detach().cpu().item())
        names = getattr(result, "names", {})
        return (
            Detection(
                class_id=class_id,
                class_name=str(names.get(class_id, class_id)),
                confidence=confidence,
                x1=0.0,
                y1=0.0,
                x2=float(item.width),
                y2=float(item.height),
            ),
        )
