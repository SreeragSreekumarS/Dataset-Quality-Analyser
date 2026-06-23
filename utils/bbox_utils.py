from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class BoundingBox:
    """Bounding box stored as absolute x1, y1, x2, y2 coordinates."""

    x1: float
    y1: float
    x2: float
    y2: float

    @property
    def width(self) -> float:
        return max(0.0, self.x2 - self.x1)

    @property
    def height(self) -> float:
        return max(0.0, self.y2 - self.y1)

    @property
    def area(self) -> float:
        return self.width * self.height


def yolo_to_xyxy(x_center: float, y_center: float, width: float, height: float) -> BoundingBox:
    return BoundingBox(
        x1=x_center - width / 2,
        y1=y_center - height / 2,
        x2=x_center + width / 2,
        y2=y_center + height / 2,
    )


def is_normalized_yolo(values: tuple[float, float, float, float]) -> bool:
    x_center, y_center, width, height = values
    return (
        0 <= x_center <= 1
        and 0 <= y_center <= 1
        and 0 < width <= 1
        and 0 < height <= 1
    )


def clamp_box(box: BoundingBox, minimum: float = 0.0, maximum: float = 1.0) -> BoundingBox:
    return BoundingBox(
        x1=min(max(box.x1, minimum), maximum),
        y1=min(max(box.y1, minimum), maximum),
        x2=min(max(box.x2, minimum), maximum),
        y2=min(max(box.y2, minimum), maximum),
    )


def iou(box_a: BoundingBox, box_b: BoundingBox) -> float:
    inter_x1 = max(box_a.x1, box_b.x1)
    inter_y1 = max(box_a.y1, box_b.y1)
    inter_x2 = min(box_a.x2, box_b.x2)
    inter_y2 = min(box_a.y2, box_b.y2)
    intersection = BoundingBox(inter_x1, inter_y1, inter_x2, inter_y2).area
    union = box_a.area + box_b.area - intersection
    return 0.0 if union <= 0 else intersection / union
