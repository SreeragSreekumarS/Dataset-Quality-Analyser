from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from app import run_pipeline
from config.settings import ensure_directories, settings
from database.database import init_db
from modules.dataset_extractor import DatasetExtractor
from modules.dataset_receiver import DatasetReceiver
from modules.insight_builder import build_report_insights
from modules.model_trainer import ModelTrainer
from modules.report_generator import ReportGenerator
from utils.file_utils import safe_filename


st.set_page_config(page_title="Dataset Quality Validator", layout="wide")

st.markdown(
    """
    <style>
    .help-box {
        border: 1px solid #d9e2ec;
        border-radius: 8px;
        padding: 14px 16px;
        background: #f8fafc;
        margin-bottom: 12px;
    }
    .action-box {
        border-left: 4px solid #2563eb;
        padding: 10px 14px;
        background: #eff6ff;
        margin-bottom: 8px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def save_uploaded_zip(uploaded_file) -> Path:
    ensure_directories()
    destination = settings.cache_dir / f"web_{safe_filename(uploaded_file.name)}"
    total = 0
    with destination.open("wb") as target:
        while True:
            chunk = uploaded_file.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > settings.max_upload_size_bytes:
                destination.unlink(missing_ok=True)
                raise ValueError(f"Upload exceeds {settings.max_upload_size_mb} MB limit")
            target.write(chunk)
    return destination


def load_report(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def show_metrics(report: dict) -> None:
    metrics = report["metrics"]
    insights = build_report_insights(report)
    cols = st.columns(6)
    cols[0].metric("Quality score", f"{insights['quality_score']}/100", insights["quality_label"])
    cols[1].metric("Annotations", metrics["total_annotations"])
    cols[2].metric("Errors", metrics["validation_errors"])
    cols[3].metric("Warnings", metrics["validation_warnings"])
    cols[4].metric("Need review", metrics["benchmark_reviews"])
    cols[5].metric("Avg IoU", f"{metrics['average_iou']:.3f}")


def show_guided_summary(report: dict) -> None:
    insights = build_report_insights(report)
    st.subheader("What This Report Means")
    st.markdown(f"<div class='help-box' style='color: black;'>{insights['summary']}</div>", unsafe_allow_html=True)

    left, right = st.columns([1, 1])
    with left:
        st.write("**Recommended next actions**")
        for index, action in enumerate(insights["action_plan"], start=1):
            st.markdown(f"<div class='action-box' style='color: black;'>{index}. {action}</div>", unsafe_allow_html=True)
    with right:
        st.write("**How to read the main numbers**")
        for name, explanation in insights["metric_explanations"]:
            st.write(f"**{name}:** {explanation}")

    if insights["review_reasons"]:
        reason_df = pd.DataFrame(
            [{"reason": reason, "count": count} for reason, count in insights["review_reasons"].items()]
        )
        st.write("**Why annotations were marked for review**")
        st.dataframe(reason_df, use_container_width=True, hide_index=True)


def show_charts(report: dict) -> None:
    metrics = report["metrics"]
    comparisons = pd.DataFrame(report["comparisons"])
    issues = pd.DataFrame(report["issues"])

    left, right = st.columns(2)
    status_df = pd.DataFrame(
        [
            {"status": "match", "count": metrics["benchmark_matches"]},
            {"status": "review", "count": metrics["benchmark_reviews"]},
        ]
    )
    with left:
        st.plotly_chart(
            px.pie(status_df, names="status", values="count", title="Benchmark Status"),
            use_container_width=True,
        )

    class_distribution = pd.DataFrame(
        [{"class_id": str(key), "count": value} for key, value in metrics["class_distribution"].items()]
    )
    with right:
        if not class_distribution.empty:
            st.plotly_chart(
                px.bar(class_distribution, x="class_id", y="count", title="Class Distribution"),
                use_container_width=True,
            )
        else:
            st.info("No class distribution available.")

    lower_left, lower_right = st.columns(2)
    with lower_left:
        if not comparisons.empty:
            st.plotly_chart(
                px.histogram(comparisons, x="iou_score", nbins=20, title="IoU Score Distribution"),
                use_container_width=True,
            )
        else:
            st.info("No comparison rows available.")

    with lower_right:
        if not issues.empty:
            issue_counts = issues.groupby("severity").size().reset_index(name="count")
            st.plotly_chart(
                px.bar(issue_counts, x="severity", y="count", title="Issue Severity"),
                use_container_width=True,
            )
        else:
            st.success("No structural annotation issues found.")


def show_tables(report: dict) -> None:
    insights = build_report_insights(report)
    issues = pd.DataFrame(report["issues"])
    comparisons = pd.DataFrame(report["comparisons"])
    priority_reviews = pd.DataFrame(insights["priority_reviews"])

    st.subheader("Review Worklist")
    st.caption("Start with these rows first. Low IoU means the model box and label box do not overlap well.")
    if not priority_reviews.empty:
        st.dataframe(priority_reviews, use_container_width=True, hide_index=True)
    else:
        st.success("No priority review rows found.")

    if not issues.empty:
        st.subheader("Structural Issues")
        st.caption("These are file or label-format problems found before model comparison.")
        st.dataframe(issues, use_container_width=True, hide_index=True)
    if not comparisons.empty:
        st.subheader("All Annotations Marked For Review")
        review_rows = comparisons[comparisons["status"] == "review"]
        st.dataframe(review_rows.head(200), use_container_width=True, hide_index=True)


def show_download_buttons(report: dict, json_path: Path, markdown_path: Path | None = None) -> None:
    pdf_path = ReportGenerator().generate_pdf_from_payload(report)
    col1, col2, col3 = st.columns(3)
    with col1:
        st.download_button(
            "Download PDF Report",
            pdf_path.read_bytes(),
            file_name=pdf_path.name,
            mime="application/pdf",
        )
    with col2:
        if markdown_path and markdown_path.exists():
            st.download_button(
                "Download Markdown Report",
                markdown_path.read_text(encoding="utf-8"),
                file_name=markdown_path.name,
                mime="text/markdown",
            )
    with col3:
        st.download_button(
            "Download JSON Report",
            json_path.read_text(encoding="utf-8"),
            file_name=json_path.name,
            mime="application/json",
        )


def validation_page() -> None:
    st.header("Validate Dataset")
    st.write("Upload a YOLO-format dataset zip. The app checks label structure, compares labels with the benchmark model, and creates a reviewer-friendly report.")
    uploaded = st.file_uploader("Upload YOLO dataset zip", type=["zip"])

    if uploaded and st.button("Run Validation", type="primary"):
        try:
            zip_path = save_uploaded_zip(uploaded)
            with st.spinner("Validating dataset and generating report..."):
                json_report, markdown_report = run_pipeline(zip_path)
            st.session_state["last_json_report"] = str(json_report)
            st.session_state["last_markdown_report"] = str(markdown_report)
            st.success("Validation complete.")
        except Exception as exc:
            st.error(str(exc))

    report_path = st.session_state.get("last_json_report")
    if report_path and Path(report_path).exists():
        report = load_report(Path(report_path))
        show_metrics(report)
        show_guided_summary(report)
        show_charts(report)
        show_tables(report)

        markdown_path = Path(st.session_state["last_markdown_report"])
        show_download_buttons(report, Path(report_path), markdown_path)


def training_page() -> None:
    st.header("Train Benchmark Model")
    st.caption("Use this when you need to create or refresh the model that checks annotation correctness.")
    st.info("Upload a YOLO training dataset. After training, the best model is saved as models/best.pt and validation will use it automatically.")

    uploaded = st.file_uploader("Upload training dataset zip", type=["zip"], key="training_zip")
    col1, col2, col3, col4 = st.columns(4)
    base_model = col1.selectbox("Base model", ["yolov8n.pt", "yolov8s.pt", "yolov8m.pt"], index=0)
    epochs = col2.number_input("Epochs", min_value=1, max_value=300, value=25, step=1)
    image_size = col3.number_input("Image size", min_value=320, max_value=1280, value=640, step=32)
    batch_size = col4.number_input("Batch size", min_value=1, max_value=64, value=8, step=1)

    if uploaded and st.button("Train Model", type="primary"):
        try:
            init_db()
            zip_path = save_uploaded_zip(uploaded)
            received = DatasetReceiver().receive_zip(zip_path)
            extracted = DatasetExtractor().extract(received.dataset_id, received.archive_path)
            with st.spinner("Training YOLO model. This can take a while..."):
                result = ModelTrainer().train(
                    dataset_root=extracted.root_dir,
                    base_model=base_model,
                    epochs=int(epochs),
                    image_size=int(image_size),
                    batch_size=int(batch_size),
                )
            st.success(f"Model trained and saved to {result.copied_model_path}")
            st.write(f"Training run: {result.run_dir}")
        except Exception as exc:
            st.error(str(exc))
            try:
                result = ModelTrainer().promote_latest_model()
                st.warning("Training ended with an error, but a trained best.pt was found and copied.")
                st.success(f"Benchmark model saved to {result.copied_model_path}")
            except Exception:
                pass

    if st.button("Use Latest Trained best.pt"):
        try:
            result = ModelTrainer().promote_latest_model()
            st.success(f"Copied {result.best_model_path} to {result.copied_model_path}")
        except Exception as exc:
            st.error(str(exc))

    if settings.model_path.exists():
        st.success(f"Current benchmark model: {settings.model_path}")
    else:
        st.warning("No benchmark model found yet. Validation will skip AI comparison until models/best.pt exists.")


def reports_page() -> None:
    st.header("Saved Reports")
    reports = sorted(settings.reports_dir.glob("*.json"), reverse=True)
    if not reports:
        st.info("No saved JSON reports yet.")
        return

    selected = st.selectbox("Choose report", reports, format_func=lambda path: path.name)
    report = load_report(selected)
    show_metrics(report)
    show_guided_summary(report)
    show_charts(report)
    show_tables(report)
    show_download_buttons(report, selected, selected.with_suffix(".md"))


def main() -> None:
    ensure_directories()
    st.title("AI Dataset Quality Validator")
    page = st.sidebar.radio("Navigation", ["Validate Dataset", "Train Model", "Saved Reports"])
    if page == "Validate Dataset":
        validation_page()
    elif page == "Train Model":
        training_page()
    else:
        reports_page()


if __name__ == "__main__":
    main()
