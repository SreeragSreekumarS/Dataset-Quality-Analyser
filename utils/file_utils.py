from __future__ import annotations

import hashlib
import re
import shutil
import zipfile
from pathlib import Path
from typing import BinaryIO, Iterable


SAFE_NAME_PATTERN = re.compile(r"[^A-Za-z0-9_.-]+")


def safe_filename(filename: str) -> str:
    cleaned = SAFE_NAME_PATTERN.sub("_", Path(filename).name).strip("._")
    return cleaned or "dataset.zip"


def file_size(path: Path) -> int:
    return path.stat().st_size


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def copy_stream_to_file(source: BinaryIO, destination: Path, max_bytes: int) -> int:
    destination.parent.mkdir(parents=True, exist_ok=True)
    total = 0
    with destination.open("wb") as target:
        while True:
            chunk = source.read(1024 * 1024)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                target.close()
                destination.unlink(missing_ok=True)
                raise ValueError(f"Upload exceeds maximum size of {max_bytes} bytes")
            target.write(chunk)
    return total


def copy_file_limited(source: Path, destination: Path, max_bytes: int) -> int:
    with source.open("rb") as handle:
        return copy_stream_to_file(handle, destination, max_bytes)


def is_zip_file(path: Path) -> bool:
    return path.suffix.lower() == ".zip" and zipfile.is_zipfile(path)


def ensure_child_path(parent: Path, child: Path) -> Path:
    parent_resolved = parent.resolve()
    child_resolved = child.resolve()
    if parent_resolved != child_resolved and parent_resolved not in child_resolved.parents:
        raise ValueError(f"Unsafe archive path detected: {child}")
    return child_resolved


def iter_files(root: Path) -> Iterable[Path]:
    for path in root.rglob("*"):
        if path.is_file():
            yield path


def reset_directory(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)
