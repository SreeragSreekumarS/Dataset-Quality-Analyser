from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from config.settings import settings
from database.models import AnnotationRecord
from database.repository import DatasetRepository
from utils.file_utils import iter_files


@dataclass(frozen=True)
class ParsedAnnotation:
    image_path: Path | None
    annotation_path: Path
    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float
    line_number: int


class DatasetParser:
    """Streams supported annotation files instead of loading a full dataset at once."""

    def __init__(self, repository: DatasetRepository | None = None) -> None:
        self.repository = repository or DatasetRepository()

    def parse_yolo_dataset(self, dataset_id: int, root_dir: Path) -> int:
        records = (
            AnnotationRecord(
                dataset_id=dataset_id,
                image_path=str(annotation.image_path) if annotation.image_path else "",
                annotation_path=str(annotation.annotation_path),
                class_id=annotation.class_id,
                x_center=annotation.x_center,
                y_center=annotation.y_center,
                width=annotation.width,
                height=annotation.height,
                line_number=annotation.line_number,
            )
            for annotation in self.iter_yolo_annotations(root_dir)
        )
        count = self.repository.add_annotations(records)
        self.repository.update_status(dataset_id, "parsed")
        return count

    def iter_yolo_annotations(self, root_dir: Path) -> Iterable[ParsedAnnotation]:
        image_index = self._index_images(root_dir)
        for label_path in self._iter_label_files(root_dir):
            image_path = self._matching_image_path(label_path, image_index)
            with label_path.open("r", encoding="utf-8") as handle:
                for line_number, raw_line in enumerate(handle, start=1):
                    line = raw_line.strip()
                    if not line:
                        continue
                    parts = line.split()
                    if len(parts) != 5:
                        raise ValueError(f"{label_path}:{line_number} must contain 5 YOLO values")
                    class_id = int(parts[0])
                    x_center, y_center, width, height = (float(value) for value in parts[1:])
                    yield ParsedAnnotation(
                        image_path=image_path,
                        annotation_path=label_path,
                        class_id=class_id,
                        x_center=x_center,
                        y_center=y_center,
                        width=width,
                        height=height,
                        line_number=line_number,
                    )

    def _iter_label_files(self, root_dir: Path) -> Iterable[Path]:
        ignored_names = {"classes.txt", "obj.names", "readme.txt"}
        for path in iter_files(root_dir):
            if path.name.lower() in ignored_names:
                continue
            if path.suffix.lower() == ".txt":
                yield path

    def _index_images(self, root_dir: Path) -> dict[str, Path]:
        return {
            path.stem: path
            for path in iter_files(root_dir)
            if path.suffix.lower() in settings.allowed_image_extensions
        }

    def _matching_image_path(self, label_path: Path, image_index: dict[str, Path]) -> Path | None:
        return image_index.get(label_path.stem)
