"""Small, portable files shared by the training, evaluation and analysis tools."""
from hashlib import sha256
import json
import os
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / "weights" / "BiReAS-YOLOv8n-ACDC-s1001-C1-stage4.pt"
LABELS = ("person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle")
PORTS = (4, 6, 9, 15, 18, 21)
CLIENTS = ("C1", "C2", "C3", "C4")
DOMAINS = {"ACDC": ("fog", "night", "rain", "snow"),
           "ControlledFog": ("clear", "0.005", "0.01", "0.02")}
BASELINES = ("DPFL", "DCFCL", "DeModCL", "pFedDIL")


def file_hash(path):
    with Path(path).open("rb") as stream:
        h = sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
        return h.hexdigest()


def digest(obj):
    data = json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(data.encode("utf-8")).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def save(path, obj, *, compact=False):
    write_text(path, json.dumps(obj, allow_nan=False, ensure_ascii=False,
                                indent=None if compact else 2) + "\n")


def write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", newline="", delete=False,
                                     dir=path.parent, suffix=".tmp") as handle:
        handle.write(text)
    os.replace(handle.name, path)


def new_directory(path):
    path = Path(path).resolve()
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise FileExistsError(f"Choose a new or empty output directory: {path}")
    path.mkdir(exist_ok=True, parents=True)
    return path


def child_path(root, value):
    result = (Path(root) / value).resolve()
    if not result.is_relative_to(Path(root).resolve()):
        raise ValueError("Artifact path leaves its directory")
    return result
