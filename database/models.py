from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime


@dataclass(frozen=True)
class DatasetRecord:
    id: int
    name: str
    source_path: str
    extracted_path: str | None
    file_hash: str
    status: str
    created_at: datetime


@dataclass(frozen=True)
class AnnotationRecord:
    dataset_id: int
    image_path: str
    annotation_path: str
    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float
    line_number: int
