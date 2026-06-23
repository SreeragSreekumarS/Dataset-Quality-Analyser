from __future__ import annotations

from modules.analytics import QualityMetrics
from modules.annotation_validator import ValidationIssue


class RecommendationEngine:
    """Creates practical next-step recommendations from quality metrics."""

    def recommend(self, metrics: QualityMetrics, issues: list[ValidationIssue], model_available: bool) -> list[str]:
        recommendations: list[str] = []
        if metrics.validation_errors:
            recommendations.append("Fix invalid annotation rows before training or benchmarking.")
        if metrics.validation_warnings:
            recommendations.append("Review labels that do not have a matching image file.")
        if not model_available:
            recommendations.append("Add a documented benchmark model at models/best.pt before using AI comparison scores.")
        if metrics.benchmark_reviews:
            recommendations.append("Manually inspect annotations marked for review because their IoU is below threshold.")
        if not issues and metrics.benchmark_reviews == 0:
            recommendations.append("Dataset passed structural checks; continue with sampling review before production use.")
        return recommendations
