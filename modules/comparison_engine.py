from __future__ import annotations

from dataclasses import dataclass

from database.models import AnnotationRecord
from modules.ai_validation_engine import ModelPrediction
from utils.bbox_utils import iou, yolo_to_xyxy


@dataclass(frozen=True)
class ComparisonResult:
    annotation: AnnotationRecord
    matched_prediction: ModelPrediction | None
    iou_score: float
    status: str


class ComparisonEngine:
    """Compares human annotations with AI benchmark predictions by class and IoU."""

    def compare(
        self,
        annotations: list[AnnotationRecord],
        predictions: list[ModelPrediction],
        iou_threshold: float,
    ) -> list[ComparisonResult]:
        prediction_pool = predictions.copy()
        results: list[ComparisonResult] = []

        for annotation in annotations:
            best_prediction = None
            best_iou = 0.0
            annotation_box = yolo_to_xyxy(
                annotation.x_center,
                annotation.y_center,
                annotation.width,
                annotation.height,
            )

            for prediction in prediction_pool:
                if prediction.image_path != annotation.image_path or prediction.class_id != annotation.class_id:
                    continue
                prediction_box = yolo_to_xyxy(
                    prediction.x_center,
                    prediction.y_center,
                    prediction.width,
                    prediction.height,
                )
                score = iou(annotation_box, prediction_box)
                if score > best_iou:
                    best_iou = score
                    best_prediction = prediction

            status = "match" if best_iou >= iou_threshold else "review"
            if best_prediction in prediction_pool:
                prediction_pool.remove(best_prediction)
            results.append(ComparisonResult(annotation, best_prediction, best_iou, status))

        return results
