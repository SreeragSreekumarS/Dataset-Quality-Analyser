from __future__ import annotations

import zipfile
from dataclasses import dataclass
from pathlib import Path

from config.settings import settings
from database.repository import DatasetRepository
from utils.file_utils import ensure_child_path, reset_directory
from utils.logger import get_logger


logger = get_logger(__name__)


@dataclass(frozen=True)
class ExtractedDataset:
    dataset_id: int
    root_dir: Path
    file_count: int


class DatasetExtractor:
    """Safely unpacks zip uploads without trusting archive paths or sizes."""

    def __init__(self, repository: DatasetRepository | None = None) -> None:
        self.repository = repository or DatasetRepository()

    def extract(self, dataset_id: int, archive_path: Path) -> ExtractedDataset:
        target_root = settings.extracted_dir / str(dataset_id)
        reset_directory(target_root)

        with zipfile.ZipFile(archive_path) as archive:
            members = [member for member in archive.infolist() if not member.is_dir()]
            if len(members) > settings.max_zip_files:
                raise ValueError(f"Archive contains more than {settings.max_zip_files} files")

            for member in members:
                if member.file_size > settings.max_single_file_size_bytes:
                    raise ValueError(f"{member.filename} exceeds per-file size limit")
                destination = ensure_child_path(target_root, target_root / member.filename)
                destination.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as source, destination.open("wb") as target:
                    while True:
                        chunk = source.read(1024 * 1024)
                        if not chunk:
                            break
                        target.write(chunk)

        self.repository.set_extracted_path(dataset_id, target_root)
        logger.info("Extracted dataset %s to %s", dataset_id, target_root)
        return ExtractedDataset(dataset_id, target_root, len(members))
