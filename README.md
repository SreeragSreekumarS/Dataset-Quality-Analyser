# AI Dataset Quality Validator

AI Dataset Quality Validator checks uploaded object-detection datasets before they are used for model training or review.

## What Each Area Does

- `app.py`: command-line entry point that runs upload receiving, extraction, parsing, validation, benchmarking, analytics, recommendations, and report generation.
- `modules/dataset_receiver.py`: accepts a zip file, checks upload size/type, stores it safely, hashes it, and creates a dataset record.
- `modules/dataset_extractor.py`: safely unpacks the zip while enforcing maximum file count, per-file size, and path traversal protections.
- `modules/dataset_parser.py`: streams YOLO label files one line at a time and writes parsed annotations to SQLite instead of holding the full dataset in memory.
- `modules/annotation_validator.py`: validates class IDs, normalized YOLO boxes, and missing image matches.
- `modules/ai_validation_engine.py`: optionally loads `models/best.pt` and creates benchmark predictions. The project does not invent this model; it must come from a documented training and approval process.
- `modules/comparison_engine.py`: compares parsed annotations against benchmark predictions using class ID and IoU.
- `modules/analytics.py`: aggregates counts, warning/error totals, class distribution, matches, review counts, and average IoU.
- `modules/recommendation.py`: turns metrics into practical review recommendations.
- `modules/report_generator.py`: writes JSON and Markdown reports to `reports/`.
- `database/`: SQLite schema, dataclasses, and repository functions for dataset metadata and annotations.
- `utils/`: reusable helpers for files, logging, and bounding-box math.

## Run

```bash
python app.py path/to/dataset.zip
```

## Run The Web App

```bash
streamlit run streamlit_app.py
```

The web app lets you upload a YOLO dataset zip, run validation, view summary metrics, inspect issues, analyze the dataset with pie, bar, and histogram charts, and download the report as PDF, Markdown, or JSON.

On Windows, PyTorch can trigger noisy Streamlit file-watcher messages. The project includes `.streamlit/config.toml` to disable that watcher. If Streamlit is already running, stop it with `Ctrl+C` and start it again.

The dataset should use YOLO label files where each annotation row is:

```text
class_id x_center y_center width height
```

All box coordinates must be normalized from `0` to `1`.

## Upload And Memory Safety

The loader avoids reading an entire dataset into memory. Zip files are copied in chunks, extracted in chunks, and label rows are parsed as a stream. The default limits are configured in `config/settings.py`:

- Maximum upload size: 512 MB
- Maximum files per zip: 25,000
- Maximum single extracted file size: 50 MB

## Benchmark Model

`models/best.pt` is expected to be a trained YOLO model. It should be created through a repeatable training process, documented with dataset source, class list, evaluation metrics, date, owner, and approval notes. If `models/best.pt` is missing, the validator still runs structural checks and skips AI comparison.

## Train The Benchmark Model

From the web app, open `Train Model`, upload a YOLO-format training dataset zip, choose training settings, and start training. The trained `best.pt` is copied to:

```text
models/best.pt
```

You can also train from Python:

```python
from pathlib import Path
from modules.model_trainer import ModelTrainer

ModelTrainer().train(Path("storage/extracted/1"), epochs=25, image_size=640, batch_size=8)
```

After `models/best.pt` exists, the validator uses it to predict boxes, compare them with uploaded annotations, calculate IoU, and mark annotations as `match` or `review`.
