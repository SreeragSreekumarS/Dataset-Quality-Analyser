from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from config.settings import settings
from utils.logger import get_logger


logger = get_logger(__name__)


@dataclass(frozen=True)
class ModelPrediction:
    image_path: str
    class_id: int
    confidence: float
    x_center: float
    y_center: float
    width: float
    height: float


class AIValidationEngine:
    """
    Runs benchmark predictions if a trained YOLO model is available.

    The repository does not create or fake models/best.pt. That file should be
    produced through a documented training process, stored with a model card,
    and copied into models/best.pt only when approved for benchmarking.
    """

    def __init__(self, model_path: Path | None = None) -> None:
        self.model_path = model_path or settings.model_path
        self._model = None

    @property
    def is_available(self) -> bool:
        return self.model_path.exists() and self.model_path.stat().st_size > 0

    def load(self) -> None:
        if not self.is_available:
            logger.warning("Benchmark model missing at %s; AI validation skipped", self.model_path)
            return
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("Install ultralytics to run best.pt benchmark validation") from exc
        self._model = YOLO(str(self.model_path))

    def predict(self, image_paths: Iterable[Path]) -> list[ModelPrediction]:
        if self._model is None:
            self.load()
        if self._model is None:
            return []

        predictions: list[ModelPrediction] = []
        for image_path in image_paths:
            results = self._model(str(image_path), verbose=False)
            for result in results:
                image_height, image_width = result.orig_shape
                for box in result.boxes:
                    x1, y1, x2, y2 = (float(value) for value in box.xyxy[0])
                    predictions.append(
                        ModelPrediction(
                            image_path=str(image_path),
                            class_id=int(box.cls[0]),
                            confidence=float(box.conf[0]),
                            x_center=((x1 + x2) / 2) / image_width,
                            y_center=((y1 + y2) / 2) / image_height,
                            width=(x2 - x1) / image_width,
                            height=(y2 - y1) / image_height,
                        )
                    )
        return predictions
