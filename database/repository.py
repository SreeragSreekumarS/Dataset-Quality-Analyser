from __future__ import annotations

from pathlib import Path
from typing import Iterable

from database.database import get_connection
from database.models import AnnotationRecord


class DatasetRepository:
    """Small SQLite repository used by the loader, parser, and report flow."""

    def __init__(self, db_path: Path | None = None) -> None:
        self.db_path = db_path

    def create_dataset(self, name: str, source_path: Path, file_hash: str) -> int:
        with get_connection(self.db_path) as connection:
            cursor = connection.execute(
                """
                INSERT INTO datasets (name, source_path, file_hash, status)
                VALUES (?, ?, ?, ?)
                """,
                (name, str(source_path), file_hash, "received"),
            )
            return int(cursor.lastrowid)

    def set_extracted_path(self, dataset_id: int, extracted_path: Path) -> None:
        self.update_status(dataset_id, "extracted")
        with get_connection(self.db_path) as connection:
            connection.execute(
                "UPDATE datasets SET extracted_path = ? WHERE id = ?",
                (str(extracted_path), dataset_id),
            )

    def update_status(self, dataset_id: int, status: str) -> None:
        with get_connection(self.db_path) as connection:
            connection.execute("UPDATE datasets SET status = ? WHERE id = ?", (status, dataset_id))

    def add_annotations(self, records: Iterable[AnnotationRecord]) -> int:
        total = 0
        with get_connection(self.db_path) as connection:
            batch: list[tuple] = []
            for record in records:
                batch.append(
                    (
                        record.dataset_id,
                        record.image_path,
                        record.annotation_path,
                        record.class_id,
                        record.x_center,
                        record.y_center,
                        record.width,
                        record.height,
                        record.line_number,
                    )
                )
                if len(batch) >= 1000:
                    self._insert_annotation_batch(connection, batch)
                    total += len(batch)
                    batch.clear()
            if batch:
                self._insert_annotation_batch(connection, batch)
                total += len(batch)
        return total

    def _insert_annotation_batch(self, connection, batch: list[tuple]) -> None:
        connection.executemany(
            """
            INSERT INTO annotations (
                dataset_id, image_path, annotation_path, class_id,
                x_center, y_center, width, height, line_number
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            batch,
        )

    def stream_annotations(self, dataset_id: int) -> Iterable[AnnotationRecord]:
        with get_connection(self.db_path) as connection:
            cursor = connection.execute(
                """
                SELECT dataset_id, image_path, annotation_path, class_id,
                       x_center, y_center, width, height, line_number
                FROM annotations
                WHERE dataset_id = ?
                ORDER BY image_path, line_number
                """,
                (dataset_id,),
            )
            for row in cursor:
                yield AnnotationRecord(**dict(row))
