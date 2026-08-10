"""Ultralytics boundary tests without model weights."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from src.domain.models import DataItem
from src.domain.states import TaskType
from src.infrastructure.inference import YoloAdapter
from tests.conftest import make_config


class FakeTensor:
    """Provide the tensor methods consumed by the adapter."""

    def __init__(self, value: Any) -> None:
        self._value = value

    def detach(self) -> FakeTensor:
        """Return the fake tensor."""

        return self

    def cpu(self) -> FakeTensor:
        """Return the fake CPU tensor."""

        return self

    def tolist(self) -> Any:
        """Return stored values."""

        return self._value


class FakeBoxes:
    """Provide converted detection tensors."""

    xyxy = FakeTensor([[10.0, 20.0, 50.0, 60.0]])
    cls = FakeTensor([2.0])
    conf = FakeTensor([0.75])


class FakeResult:
    """Provide one fake Ultralytics result."""

    boxes = FakeBoxes()
    masks = None
    names = {2: "widget"}


class FakeModel:
    """Capture backend prediction arguments."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def predict(self, **kwargs: Any) -> list[FakeResult]:
        """Capture a model call and return one result."""

        self.calls.append(kwargs)
        return [FakeResult()]


def test_forwards_nms(tmp_path: Path) -> None:
    """Forward confidence and NMS settings without second-stage NMS."""

    config = make_config(tmp_path)
    fake = FakeModel()
    adapter = YoloAdapter(
        config.model,
        config.prediction,
        TaskType.DETECTION,
        model_factory=lambda _: fake,
    )
    item = DataItem(
        id=1,
        source_path=tmp_path / "image.jpg",
        relative_path=Path("image.jpg"),
        file_hash="abc",
        width=100,
        height=80,
        task=TaskType.DETECTION,
    )
    prediction = adapter.predict([item], "run-1")[0]
    assert fake.calls[0]["conf"] == config.prediction.confidence
    assert fake.calls[0]["iou"] == config.prediction.nms_iou
    assert fake.calls[0]["agnostic_nms"] is config.prediction.class_agnostic_nms
    assert prediction.detections[0].class_name == "widget"
    assert prediction.detections[0].confidence == 0.75
