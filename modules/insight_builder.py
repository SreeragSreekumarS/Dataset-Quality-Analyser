from __future__ import annotations

from collections import Counter
from pathlib import Path


def build_report_insights(payload: dict) -> dict:
    metrics = payload["metrics"]
    comparisons = payload.get("comparisons", [])
    issues = payload.get("issues", [])
    total = max(1, int(metrics.get("total_annotations", 0)))
    matches = int(metrics.get("benchmark_matches", 0))
    reviews = int(metrics.get("benchmark_reviews", 0))
    errors = int(metrics.get("validation_errors", 0))
    warnings = int(metrics.get("validation_warnings", 0))
    average_iou = float(metrics.get("average_iou", 0.0))
    match_rate = matches / total
    review_rate = reviews / total
    issue_rate = (errors + warnings) / total
    quality_score = _quality_score(match_rate, review_rate, issue_rate, average_iou)
    review_reasons = _review_reasons(comparisons, issues)

    return {
        "quality_score": quality_score,
        "quality_label": _quality_label(quality_score),
        "match_rate": match_rate,
        "review_rate": review_rate,
        "issue_rate": issue_rate,
        "summary": _summary(quality_score, match_rate, reviews, errors, warnings, average_iou),
        "action_plan": _action_plan(errors, warnings, reviews, average_iou),
        "metric_explanations": _metric_explanations(),
        "review_reasons": review_reasons,
        "top_classes": _top_classes(metrics.get("class_distribution", {})),
        "priority_reviews": _priority_reviews(comparisons),
        "issue_groups": _issue_groups(issues),
    }


def review_reason(row: dict) -> str:
    if not row.get("image_path"):
        return "Image file is missing"
    score = float(row.get("iou_score", 0.0))
    if score == 0:
        return "Model did not find a matching object"
    if score < 0.3:
        return "Box overlap is very low"
    if score < 0.5:
        return "Box needs position or size review"
    return "Near threshold, inspect visually"


def _quality_score(match_rate: float, review_rate: float, issue_rate: float, average_iou: float) -> int:
    score = int((match_rate * 35) + (average_iou * 35) + ((1 - issue_rate) * 30))
    score -= min(15, int(review_rate * 15))
    if review_rate > 0.25:
        score = min(score, 84)
    if issue_rate > 0:
        score = min(score, 89)
    if issue_rate > 0.1:
        score = min(score, 74)
    return max(0, min(100, score))


def _quality_label(score: int) -> str:
    if score >= 85:
        return "Strong"
    if score >= 70:
        return "Good with minor review"
    if score >= 50:
        return "Needs focused review"
    return "Needs major review"


def _summary(score: int, match_rate: float, reviews: int, errors: int, warnings: int, average_iou: float) -> str:
    if errors:
        return (
            f"The dataset has blocking annotation format problems. Fix {errors} error rows before using this dataset "
            "for training or model evaluation."
        )
    if reviews:
        return (
            f"The dataset is structurally valid, but {reviews} annotations need human review. "
            f"The model-agreement rate is {match_rate:.1%} and the average IoU is {average_iou:.3f}."
        )
    if warnings:
        return (
            f"The dataset has no blocking errors, but {warnings} warning rows should be checked before final approval."
        )
    return f"The dataset looks healthy. Quality score is {score}/100 and no blocking issues were found."


def _action_plan(errors: int, warnings: int, reviews: int, average_iou: float) -> list[str]:
    actions: list[str] = []
    if errors:
        actions.append("Fix annotation rows with invalid YOLO format or out-of-range box values first.")
    if warnings:
        actions.append("Check warning rows, especially missing image matches or unmatched label files.")
    if reviews:
        actions.append("Open the listed image and label file, then compare the object box with the visible object.")
        actions.append("Start with rows that have IoU 0.0000 because the model found no matching object.")
    if average_iou and average_iou < 0.5:
        actions.append("Review annotation box placement because the average overlap with model predictions is low.")
    if not actions:
        actions.append("Approve the dataset for the next stage after a small manual sampling check.")
    return actions


def _metric_explanations() -> list[tuple[str, str]]:
    return [
        ("Validation errors", "Rows that are technically invalid. These should be fixed before training."),
        ("Validation warnings", "Rows that may be usable but need checking, such as labels without matching images."),
        ("Benchmark matches", "Annotations that agree with the trained model at the configured IoU threshold."),
        ("Benchmark reviews", "Annotations that did not agree enough with the model and need human inspection."),
        ("Average IoU", "Average overlap between human boxes and model boxes. Higher is better; 1.0 means perfect overlap."),
    ]


def _review_reasons(comparisons: list[dict], issues: list[dict]) -> dict[str, int]:
    reasons = Counter()
    for issue in issues:
        if "No matching image" in issue.get("message", ""):
            reasons["Missing image match"] += 1
    for row in comparisons:
        if row.get("status") != "review":
            continue
        reasons[review_reason(row)] += 1
    return dict(reasons)


def _top_classes(class_distribution: dict) -> list[dict]:
    rows = [{"class_id": str(class_id), "count": count} for class_id, count in class_distribution.items()]
    return sorted(rows, key=lambda row: int(row["count"]), reverse=True)[:10]


def _priority_reviews(comparisons: list[dict]) -> list[dict]:
    review_rows = [row for row in comparisons if row.get("status") == "review"]
    review_rows = sorted(review_rows, key=lambda row: float(row.get("iou_score", 0.0)))
    result = []
    for row in review_rows[:25]:
        result.append(
            {
                "image": Path(row["image_path"]).name if row.get("image_path") else "Missing image",
                "label": Path(row["annotation_path"]).name,
                "line": row["line_number"],
                "class_id": row["class_id"],
                "iou": float(row.get("iou_score", 0.0)),
                "reason": review_reason(row),
            }
        )
    return result


def _issue_groups(issues: list[dict]) -> dict[str, int]:
    groups = Counter()
    for issue in issues:
        message = issue.get("message", "Unknown issue")
        groups[message] += 1
    return dict(groups)
