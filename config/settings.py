from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class Settings:
    """Central project settings for storage, upload limits, and model paths."""

    app_name: str = "AI Dataset Quality Validator"
    database_url: Path = BASE_DIR / "storage" / "cache" / "quality_validator.sqlite3"
    upload_dir: Path = BASE_DIR / "storage" / "uploads"
    extracted_dir: Path = BASE_DIR / "storage" / "extracted"
    cache_dir: Path = BASE_DIR / "storage" / "cache"
    reports_dir: Path = BASE_DIR / "reports"
    model_path: Path = BASE_DIR / "models" / "best.pt"
    max_upload_size_mb: int = 512
    max_zip_files: int = 25_000
    max_single_file_size_mb: int = 50
    allowed_image_extensions: tuple[str, ...] = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    allowed_annotation_extensions: tuple[str, ...] = (".txt", ".json", ".xml", ".csv")
    iou_threshold: float = 0.5

    @property
    def max_upload_size_bytes(self) -> int:
        return self.max_upload_size_mb * 1024 * 1024

    @property
    def max_single_file_size_bytes(self) -> int:
        return self.max_single_file_size_mb * 1024 * 1024


settings = Settings()


def ensure_directories() -> None:
    for path in (
        settings.upload_dir,
        settings.extracted_dir,
        settings.cache_dir,
        settings.reports_dir,
        settings.model_path.parent,
    ):
        path.mkdir(parents=True, exist_ok=True)
