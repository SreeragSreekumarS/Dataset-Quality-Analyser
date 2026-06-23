from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from config.settings import settings
from database.repository import DatasetRepository
from utils.file_utils import copy_file_limited, is_zip_file, safe_filename, sha256_file
from utils.logger import get_logger


logger = get_logger(__name__)


@dataclass(frozen=True)
class ReceivedDataset:
    dataset_id: int
    name: str
    archive_path: Path
    file_hash: str


class DatasetReceiver:
    """Receives dataset zip files and records only metadata in the database."""

    def __init__(self, repository: DatasetRepository | None = None) -> None:
        self.repository = repository or DatasetRepository()

    def receive_zip(self, source_path: Path) -> ReceivedDataset:
        if not source_path.exists():
            raise FileNotFoundError(f"Dataset archive not found: {source_path}")
        if source_path.stat().st_size > settings.max_upload_size_bytes:
            raise ValueError(f"Archive exceeds {settings.max_upload_size_mb} MB limit")
        if not is_zip_file(source_path):
            raise ValueError("Only valid .zip dataset uploads are supported")

        stored_name = f"{uuid4().hex}_{safe_filename(source_path.name)}"
        archive_path = settings.upload_dir / stored_name
        copy_file_limited(source_path, archive_path, settings.max_upload_size_bytes)
        file_hash = sha256_file(archive_path)
        dataset_id = self.repository.create_dataset(source_path.stem, archive_path, file_hash)
        logger.info("Received dataset %s at %s", dataset_id, archive_path)
        return ReceivedDataset(dataset_id, source_path.stem, archive_path, file_hash)
