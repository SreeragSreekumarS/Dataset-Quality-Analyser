from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from modules.annotation_validator import ValidationIssue
from modules.comparison_engine import ComparisonResult


@dataclass(frozen=True)
class QualityMetrics:
    total_annotations: int
    validation_errors: int
    validation_warnings: int
    benchmark_matches: int
    benchmark_reviews: int
    average_iou: float
    class_distribution: dict[int, int]


class AnalyticsEngine:
    """Aggregates validation and benchmark output into report-ready metrics."""

    def build_metrics(
        self,
        comparison_results: list[ComparisonResult],
        validation_issues: list[ValidationIssue],
    ) -> QualityMetrics:
        class_distribution = Counter(result.annotation.class_id for result in comparison_results)
        iou_scores = [result.iou_score for result in comparison_results if result.iou_score > 0]
        return QualityMetrics(
            total_annotations=len(comparison_results),
            validation_errors=sum(1 for issue in validation_issues if issue.severity == "error"),
            validation_warnings=sum(1 for issue in validation_issues if issue.severity == "warning"),
            benchmark_matches=sum(1 for result in comparison_results if result.status == "match"),
            benchmark_reviews=sum(1 for result in comparison_results if result.status == "review"),
            average_iou=sum(iou_scores) / len(iou_scores) if iou_scores else 0.0,
            class_distribution=dict(class_distribution),
        )
