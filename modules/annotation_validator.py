from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from database.models import AnnotationRecord
from utils.bbox_utils import is_normalized_yolo


@dataclass(frozen=True)
class ValidationIssue:
    severity: str
    message: str
    annotation_path: str
    line_number: int


class AnnotationValidator:
    """Validates parsed annotation schema and YOLO bounding-box ranges."""

    def validate(self, annotations: Iterable[AnnotationRecord]) -> list[ValidationIssue]:
        issues: list[ValidationIssue] = []
        for annotation in annotations:
            if annotation.class_id < 0:
                issues.append(self._issue("error", "Class id must be zero or greater", annotation))
            values = (annotation.x_center, annotation.y_center, annotation.width, annotation.height)
            if not is_normalized_yolo(values):
                issues.append(self._issue("error", "YOLO bbox values must be normalized between 0 and 1", annotation))
            if not annotation.image_path:
                issues.append(self._issue("warning", "No matching image found for annotation file", annotation))
        return issues

    def _issue(self, severity: str, message: str, annotation: AnnotationRecord) -> ValidationIssue:
        return ValidationIssue(
            severity=severity,
            message=message,
            annotation_path=annotation.annotation_path,
            line_number=annotation.line_number,
        )
