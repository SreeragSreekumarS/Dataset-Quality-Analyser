from __future__ import annotations

import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from config.settings import settings
from modules.analytics import QualityMetrics
from modules.annotation_validator import ValidationIssue
from modules.comparison_engine import ComparisonResult
from modules.insight_builder import build_report_insights, review_reason


class ReportGenerator:
    """Writes JSON and Markdown reports for reviewers and developers."""

    def generate(
        self,
        dataset_id: int,
        metrics: QualityMetrics,
        issues: list[ValidationIssue],
        comparisons: list[ComparisonResult],
        recommendations: list[str],
    ) -> tuple[Path, Path]:
        settings.reports_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        json_path = settings.reports_dir / f"dataset_{dataset_id}_{timestamp}.json"
        markdown_path = settings.reports_dir / f"dataset_{dataset_id}_{timestamp}.md"

        payload = {
            "dataset_id": dataset_id,
            "generated_at": timestamp,
            "metrics": asdict(metrics),
            "issues": [asdict(issue) for issue in issues],
            "comparisons": [
                {
                    "annotation_path": result.annotation.annotation_path,
                    "line_number": result.annotation.line_number,
                    "image_path": result.annotation.image_path,
                    "class_id": result.annotation.class_id,
                    "iou_score": result.iou_score,
                    "status": result.status,
                }
                for result in comparisons
            ],
            "recommendations": recommendations,
        }
        json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        markdown_path.write_text(self._markdown(payload), encoding="utf-8")
        return json_path, markdown_path

    def generate_pdf_from_payload(self, payload: dict, output_path: Path | None = None) -> Path:
        try:
            from reportlab.lib import colors
            from reportlab.lib.pagesizes import letter
            from reportlab.lib.styles import getSampleStyleSheet
            from reportlab.lib.units import inch
            from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle
        except ImportError as exc:
            raise RuntimeError("Install reportlab to download PDF reports: pip install reportlab") from exc

        settings.reports_dir.mkdir(parents=True, exist_ok=True)
        pdf_path = output_path or settings.reports_dir / f"dataset_{payload['dataset_id']}_{payload['generated_at']}.pdf"
        styles = getSampleStyleSheet()
        insights = build_report_insights(payload)
        story = [
            Paragraph("Dataset Quality Report", styles["Title"]),
            Paragraph(f"Dataset ID: {payload['dataset_id']}", styles["Normal"]),
            Paragraph(f"Generated at: {payload['generated_at']} UTC", styles["Normal"]),
            Spacer(1, 0.2 * inch),
        ]

        metrics = payload["metrics"]
        story.extend(
            [
                Paragraph("Executive Summary", styles["Heading2"]),
                Paragraph(f"Quality score: {insights['quality_score']}/100 - {insights['quality_label']}", styles["Heading3"]),
                Paragraph(insights["summary"], styles["Normal"]),
                Spacer(1, 0.15 * inch),
                Paragraph("Recommended Actions", styles["Heading3"]),
            ]
        )
        for index, action in enumerate(insights["action_plan"], start=1):
            story.append(Paragraph(f"{index}. {action}", styles["Normal"]))
        story.append(Spacer(1, 0.2 * inch))

        metrics_table = Table(
            [
                ["Metric", "Value"],
                ["Quality score", f"{insights['quality_score']}/100 - {insights['quality_label']}"],
                ["Total annotations", metrics["total_annotations"]],
                ["Validation errors", metrics["validation_errors"]],
                ["Validation warnings", metrics["validation_warnings"]],
                ["Benchmark matches", metrics["benchmark_matches"]],
                ["Benchmark reviews", metrics["benchmark_reviews"]],
                ["Average IoU", f"{metrics['average_iou']:.4f}"],
                ["Match rate", f"{insights['match_rate']:.1%}"],
                ["Review rate", f"{insights['review_rate']:.1%}"],
            ],
            colWidths=[2.6 * inch, 2.0 * inch],
        )
        metrics_table.setStyle(self._table_style())
        story.extend([Paragraph("Metrics", styles["Heading2"]), metrics_table, Spacer(1, 0.2 * inch)])

        story.append(Paragraph("How To Read These Metrics", styles["Heading2"]))
        for name, explanation in insights["metric_explanations"]:
            story.append(Paragraph(f"<b>{name}:</b> {explanation}", styles["Normal"]))
        story.append(Spacer(1, 0.2 * inch))

        story.append(Paragraph("Visual Analysis", styles["Heading2"]))
        chart_rows = [
            [
                self._benchmark_status_chart(metrics),
                self._issue_severity_chart(payload["issues"]),
            ],
            [
                self._class_distribution_chart(metrics["class_distribution"]),
                self._iou_distribution_chart(payload["comparisons"]),
            ],
        ]
        chart_table = Table(chart_rows, colWidths=[3.2 * inch, 3.2 * inch])
        chart_table.setStyle(
            TableStyle(
                [
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("LEFTPADDING", (0, 0), (-1, -1), 4),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                    ("TOPPADDING", (0, 0), (-1, -1), 6),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ]
            )
        )
        story.extend([chart_table, Spacer(1, 0.2 * inch)])

        story.append(Paragraph("Why Items Need Review", styles["Heading2"]))
        reason_rows = [["Reason", "Count"]]
        reason_rows.extend([reason, count] for reason, count in insights["review_reasons"].items())
        if len(reason_rows) == 1:
            reason_rows.append(["No review reasons found", "0"])
        reason_table = Table(reason_rows, colWidths=[4.2 * inch, 1.0 * inch])
        reason_table.setStyle(self._table_style())
        story.extend([reason_table, Spacer(1, 0.2 * inch)])

        story.append(Paragraph("Class Distribution", styles["Heading2"]))
        class_rows = [["Class ID", "Count"]]
        class_rows.extend(
            [str(class_id), count]
            for class_id, count in sorted(metrics["class_distribution"].items(), key=lambda item: int(item[0]))
        )
        if len(class_rows) == 1:
            class_rows.append(["No classes found", "0"])
        class_table = Table(class_rows, colWidths=[2.0 * inch, 2.0 * inch])
        class_table.setStyle(self._table_style())
        story.extend([class_table, Spacer(1, 0.2 * inch)])

        story.append(Paragraph("Detailed Recommendations", styles["Heading2"]))
        for recommendation in payload["recommendations"]:
            story.append(Paragraph(f"- {recommendation}", styles["Normal"]))
        story.append(Spacer(1, 0.2 * inch))

        story.append(Paragraph("Issues", styles["Heading2"]))
        issues = payload["issues"][:25]
        if issues:
            issue_rows = [["Severity", "Location", "Message"]]
            issue_rows.extend(
                [
                    issue["severity"],
                    f"{Path(issue['annotation_path']).name}:{issue['line_number']}",
                    issue["message"],
                ]
                for issue in issues
            )
            issue_table = Table(issue_rows, colWidths=[1.0 * inch, 1.8 * inch, 3.0 * inch])
            issue_table.setStyle(self._table_style())
            story.append(issue_table)
            if len(payload["issues"]) > len(issues):
                story.append(Paragraph(f"Showing first {len(issues)} of {len(payload['issues'])} issues.", styles["Normal"]))
        else:
            story.append(Paragraph("No structural issues found.", styles["Normal"]))

        story.extend([Spacer(1, 0.2 * inch), Paragraph("Annotations Marked For Review", styles["Heading2"])])
        review_rows = [row for row in payload["comparisons"] if row["status"] == "review"]
        if review_rows:
            story.append(
                Paragraph(
                    "Start with rows that have the lowest IoU. IoU means overlap between the human annotation and the benchmark model prediction.",
                    styles["Normal"],
                )
            )
            review_rows = sorted(review_rows, key=lambda row: float(row.get("iou_score", 0.0)))
            review_table_rows = [["Image", "Label", "Line", "Class", "IoU", "Reason"]]
            review_table_rows.extend(
                [
                    Path(row["image_path"]).name if row["image_path"] else "Missing image",
                    Path(row["annotation_path"]).name,
                    row["line_number"],
                    row["class_id"],
                    f"{row['iou_score']:.4f}",
                    review_reason(row),
                ]
                for row in review_rows[:50]
            )
            review_table = Table(
                review_table_rows,
                colWidths=[1.1 * inch, 1.2 * inch, 0.45 * inch, 0.45 * inch, 0.55 * inch, 2.0 * inch],
                repeatRows=1,
            )
            review_table.setStyle(self._table_style())
            story.append(review_table)
            if len(review_rows) > 50:
                story.append(Paragraph(f"Showing first 50 of {len(review_rows)} review annotations.", styles["Normal"]))
        else:
            story.append(Paragraph("No annotations were marked for review.", styles["Normal"]))

        SimpleDocTemplate(
            str(pdf_path),
            pagesize=letter,
            rightMargin=0.6 * inch,
            leftMargin=0.6 * inch,
            topMargin=0.6 * inch,
            bottomMargin=0.6 * inch,
        ).build(story)
        return pdf_path

    def _table_style(self):
        from reportlab.lib import colors
        from reportlab.platypus import TableStyle

        return TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F2937")),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("GRID", (0, 0), (-1, -1), 0.25, colors.HexColor("#D1D5DB")),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F9FAFB")]),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
            ]
        )

    def _benchmark_status_chart(self, metrics: dict):
        from reportlab.graphics.charts.piecharts import Pie
        from reportlab.graphics.shapes import Drawing, String
        from reportlab.lib import colors

        drawing = Drawing(230, 170)
        drawing.add(String(10, 152, "Benchmark Status", fontName="Helvetica-Bold", fontSize=11))
        data = [metrics["benchmark_matches"], metrics["benchmark_reviews"]]
        if sum(data) == 0:
            data = [1]
            labels = ["No benchmark data"]
        else:
            labels = [f"Matches ({metrics['benchmark_matches']})", f"Review ({metrics['benchmark_reviews']})"]
        pie = Pie()
        pie.x = 45
        pie.y = 25
        pie.width = 105
        pie.height = 105
        pie.data = data
        pie.labels = labels
        pie.slices.strokeWidth = 0.5
        pie.slices[0].fillColor = colors.HexColor("#2563EB")
        if len(data) > 1:
            pie.slices[1].fillColor = colors.HexColor("#F97316")
        drawing.add(pie)
        return drawing

    def _class_distribution_chart(self, class_distribution: dict):
        from reportlab.graphics.charts.barcharts import VerticalBarChart
        from reportlab.graphics.shapes import Drawing, String
        from reportlab.lib import colors

        drawing = Drawing(230, 170)
        drawing.add(String(10, 152, "Top Classes", fontName="Helvetica-Bold", fontSize=11))
        top_classes = sorted(class_distribution.items(), key=lambda item: item[1], reverse=True)[:8]
        values = [count for _, count in top_classes] or [0]
        labels = [str(class_id) for class_id, _ in top_classes] or ["None"]
        chart = VerticalBarChart()
        chart.x = 30
        chart.y = 28
        chart.width = 180
        chart.height = 105
        chart.data = [values]
        chart.categoryAxis.categoryNames = labels
        chart.valueAxis.valueMin = 0
        chart.valueAxis.valueMax = max(values) + max(1, int(max(values) * 0.2))
        chart.bars[0].fillColor = colors.HexColor("#10B981")
        chart.categoryAxis.labels.fontSize = 7
        chart.valueAxis.labels.fontSize = 7
        drawing.add(chart)
        return drawing

    def _issue_severity_chart(self, issues: list[dict]):
        from collections import Counter

        from reportlab.graphics.charts.barcharts import VerticalBarChart
        from reportlab.graphics.shapes import Drawing, String
        from reportlab.lib import colors

        drawing = Drawing(230, 170)
        drawing.add(String(10, 152, "Issue Severity", fontName="Helvetica-Bold", fontSize=11))
        counts = Counter(issue["severity"] for issue in issues)
        labels = ["error", "warning"]
        values = [counts.get(label, 0) for label in labels]
        if max(values) == 0:
            labels = ["none"]
            values = [0]
        chart = VerticalBarChart()
        chart.x = 35
        chart.y = 28
        chart.width = 170
        chart.height = 105
        chart.data = [values]
        chart.categoryAxis.categoryNames = labels
        chart.valueAxis.valueMin = 0
        chart.valueAxis.valueMax = max(values) + max(1, int(max(values) * 0.2))
        chart.bars[0].fillColor = colors.HexColor("#DC2626") if labels != ["none"] else colors.HexColor("#6B7280")
        chart.categoryAxis.labels.fontSize = 7
        chart.valueAxis.labels.fontSize = 7
        drawing.add(chart)
        return drawing

    def _iou_distribution_chart(self, comparisons: list[dict]):
        from reportlab.graphics.charts.barcharts import VerticalBarChart
        from reportlab.graphics.shapes import Drawing, String
        from reportlab.lib import colors

        drawing = Drawing(230, 170)
        drawing.add(String(10, 152, "IoU Distribution", fontName="Helvetica-Bold", fontSize=11))
        scores = [float(row["iou_score"]) for row in comparisons]
        bins = [0, 0, 0, 0, 0]
        for score in scores:
            if score < 0.2:
                bins[0] += 1
            elif score < 0.4:
                bins[1] += 1
            elif score < 0.6:
                bins[2] += 1
            elif score < 0.8:
                bins[3] += 1
            else:
                bins[4] += 1
        if not scores:
            bins = [0]
            labels = ["none"]
        else:
            labels = ["0-.2", ".2-.4", ".4-.6", ".6-.8", ".8-1"]
        chart = VerticalBarChart()
        chart.x = 28
        chart.y = 28
        chart.width = 185
        chart.height = 105
        chart.data = [bins]
        chart.categoryAxis.categoryNames = labels
        chart.valueAxis.valueMin = 0
        chart.valueAxis.valueMax = max(bins) + max(1, int(max(bins) * 0.2))
        chart.bars[0].fillColor = colors.HexColor("#7C3AED")
        chart.categoryAxis.labels.fontSize = 7
        chart.valueAxis.labels.fontSize = 7
        drawing.add(chart)
        return drawing

    def _markdown(self, payload: dict) -> str:
        metrics = payload["metrics"]
        recommendations = "\n".join(f"- {item}" for item in payload["recommendations"])
        issues = "\n".join(
            f"- {issue['severity']}: {issue['annotation_path']}:{issue['line_number']} - {issue['message']}"
            for issue in payload["issues"]
        ) or "- No structural issues found."
        return f"""# Dataset Quality Report

Dataset ID: {payload["dataset_id"]}

Generated at: {payload["generated_at"]} UTC

## Metrics

- Quality score: {build_report_insights(payload)["quality_score"]}/100 - {build_report_insights(payload)["quality_label"]}
- Total annotations: {metrics["total_annotations"]}
- Validation errors: {metrics["validation_errors"]}
- Validation warnings: {metrics["validation_warnings"]}
- Benchmark matches: {metrics["benchmark_matches"]}
- Benchmark reviews: {metrics["benchmark_reviews"]}
- Average IoU: {metrics["average_iou"]:.4f}

## Recommendations

{recommendations}

## Issues

{issues}
"""
