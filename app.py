from __future__ import annotations

import argparse
from pathlib import Path

from config.settings import ensure_directories, settings
from database.database import init_db
from database.repository import DatasetRepository
from modules.ai_validation_engine import AIValidationEngine
from modules.analytics import AnalyticsEngine
from modules.annotation_validator import AnnotationValidator
from modules.comparison_engine import ComparisonEngine
from modules.dataset_extractor import DatasetExtractor
from modules.dataset_parser import DatasetParser
from modules.dataset_receiver import DatasetReceiver
from modules.recommendation import RecommendationEngine
from modules.report_generator import ReportGenerator
from utils.file_utils import iter_files


def run_pipeline(zip_path: Path) -> tuple[Path, Path]:
    """Run the full dataset quality validation flow for a zip upload."""

    ensure_directories()
    init_db()

    repository = DatasetRepository()
    received = DatasetReceiver(repository).receive_zip(zip_path)
    extracted = DatasetExtractor(repository).extract(received.dataset_id, received.archive_path)
    DatasetParser(repository).parse_yolo_dataset(received.dataset_id, extracted.root_dir)

    annotations = list(repository.stream_annotations(received.dataset_id))
    issues = AnnotationValidator().validate(annotations)

    ai_engine = AIValidationEngine()
    image_paths = [
        path
        for path in iter_files(extracted.root_dir)
        if path.suffix.lower() in settings.allowed_image_extensions
    ]
    predictions = ai_engine.predict(image_paths)
    comparisons = ComparisonEngine().compare(annotations, predictions, settings.iou_threshold)
    metrics = AnalyticsEngine().build_metrics(comparisons, issues)
    recommendations = RecommendationEngine().recommend(metrics, issues, ai_engine.is_available)
    return ReportGenerator().generate(
        received.dataset_id,
        metrics,
        issues,
        comparisons,
        recommendations,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=settings.app_name)
    parser.add_argument("zip_path", type=Path, help="Path to a dataset zip in YOLO format")
    args = parser.parse_args()
    json_report, markdown_report = run_pipeline(args.zip_path)
    print(f"JSON report: {json_report}")
    print(f"Markdown report: {markdown_report}")


if __name__ == "__main__":
    main()
