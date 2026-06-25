from __future__ import annotations

import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from config.settings import settings
from utils.file_utils import iter_files
from utils.logger import get_logger


logger = get_logger(__name__)
logger = get_logger(__name__)


@dataclass(frozen=True)
class TrainingResult:
    best_model_path: Path
    copied_model_path: Path
    run_dir: Path


class ModelTrainer:
    """Trains a YOLO benchmark model from a YOLO-format dataset."""

    def train(
        self,
        dataset_root: Path,
        base_model: str = "yolov8n.pt",
        epochs: int = 25,
        image_size: int = 640,
        batch_size: int = 8,
        project_dir: Path | None = None,
        run_name: str | None = None,
    ) -> TrainingResult:
        data_yaml = self.prepare_data_yaml(dataset_root)
        project = project_dir or settings.cache_dir / "training_runs"
        project.mkdir(parents=True, exist_ok=True)
        safe_run_name = run_name or f"benchmark_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("Install ultralytics before training a benchmark model") from exc

        model = YOLO(base_model)
        try:
            results = model.train(
                data=data_yaml.as_posix(),
                epochs=epochs,
                imgsz=image_size,
                batch=batch_size,
                project=project.as_posix(),
                name=safe_run_name,
                exist_ok=True,
                workers=0,
            )
            run_dir = Path(results.save_dir)
            best_model_path = run_dir / "weights" / "best.pt"
        except OSError as exc:
            best_model_path = self._latest_best_model(project)
            if best_model_path is None:
                raise
            logger.warning("Training raised %s, but best.pt was found and will be used", exc)
            run_dir = best_model_path.parents[1]

        if not best_model_path.exists():
            raise FileNotFoundError(f"Training completed, but best.pt was not found at {best_model_path}")

        settings.model_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_model_path, settings.model_path)
        logger.info("Copied trained benchmark model to %s", settings.model_path)
        return TrainingResult(best_model_path, settings.model_path, run_dir)

    def promote_latest_model(self, project_dir: Path | None = None) -> TrainingResult:
        project = project_dir or settings.cache_dir / "training_runs"
        best_model_path = self._latest_best_model(project)
        if best_model_path is None:
            raise FileNotFoundError(f"No trained best.pt found under {project}")
        settings.model_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(best_model_path, settings.model_path)
        return TrainingResult(best_model_path, settings.model_path, best_model_path.parents[1])

    def _latest_best_model(self, project: Path) -> Path | None:
        candidates = [path for path in project.rglob("weights/best.pt") if path.is_file()]
        if not candidates:
            return None
        return max(candidates, key=lambda path: path.stat().st_mtime)

    def prepare_data_yaml(self, dataset_root: Path) -> Path:
        existing_yaml = self._find_existing_yaml(dataset_root)
        if existing_yaml:
            return existing_yaml

        train_images = self._find_split_images(dataset_root, "train")
        val_images = self._find_split_images(dataset_root, "val") or train_images
        if not train_images:
            raise ValueError("Could not find training images. Expected images/train, images/train2017, or similar.")

        names = self._class_names(dataset_root)
        data_yaml = settings.cache_dir / f"data_{dataset_root.name}.yaml"
        yaml_text = [
            f"path: {dataset_root.as_posix()}",
            f"train: {train_images.relative_to(dataset_root).as_posix()}",
            f"val: {val_images.relative_to(dataset_root).as_posix()}",
            "names:",
        ]
        yaml_text.extend(f"  {index}: {name}" for index, name in enumerate(names))
        data_yaml.write_text("\n".join(yaml_text) + "\n", encoding="utf-8")
        return data_yaml

    def _find_existing_yaml(self, dataset_root: Path) -> Path | None:
        for path in dataset_root.rglob("*.yaml"):
            text = path.read_text(encoding="utf-8", errors="ignore")
            if "train:" in text and "val:" in text and "names:" in text:
                return path
        for path in dataset_root.rglob("*.yml"):
            text = path.read_text(encoding="utf-8", errors="ignore")
            if "train:" in text and "val:" in text and "names:" in text:
                return path
        return None

    def _find_split_images(self, dataset_root: Path, split: str) -> Path | None:
        candidates = []
        for path in dataset_root.rglob("*"):
            if not path.is_dir():
                continue
            parts = {part.lower() for part in path.parts}
            name = path.name.lower()
            if "images" in parts and (name == split or name.startswith(split)):
                candidates.append(path)
        if candidates:
            return sorted(candidates, key=lambda item: len(item.parts))[0]

        image_files = [
            path
            for path in iter_files(dataset_root)
            if path.suffix.lower() in settings.allowed_image_extensions
        ]
        return image_files[0].parent if image_files else None

    def _class_names(self, dataset_root: Path) -> list[str]:
        for filename in ("classes.txt", "obj.names"):
            for path in dataset_root.rglob(filename):
                names = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
                if names:
                    return names

        max_class_id = -1
        for label_path in dataset_root.rglob("*.txt"):
            if label_path.name.lower() in {"classes.txt", "obj.names", "readme.txt"}:
                continue
            with label_path.open("r", encoding="utf-8", errors="ignore") as handle:
                for raw_line in handle:
                    parts = raw_line.strip().split()
                    if len(parts) == 5 and parts[0].isdigit():
                        max_class_id = max(max_class_id, int(parts[0]))

        if max_class_id < 0:
            raise ValueError("Could not infer class names from labels. Add classes.txt or a YOLO data.yaml file.")
        return [f"class_{index}" for index in range(max_class_id + 1)]
