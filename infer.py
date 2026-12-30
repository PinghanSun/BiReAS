"""Load a BiReAS deployment or a source detector and detect objects in one image."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import torch
from PIL import Image

from bireas.data import detection_record_batch
from bireas.checkpoints import bundled_path, load_predictor
from bireas.detector_baselines import ARCHITECTURES
from bireas.experiment_io import PORTS, WEIGHTS as WEIGHT
from bireas.postprocess import decode


def load(path=WEIGHT):
    return load_predictor(path)


def prepare(path, image_size=1280):
    with Image.open(path) as source:
        image = source.convert("RGB")
    scale = image_size / max(image.size)
    size = tuple(round(d * scale) for d in image.size)
    offset = tuple((image_size - d) // 2 for d in size)
    path = Path(path).resolve()
    record = dict(image=str(path), image_sha256=sha256(path.read_bytes()).hexdigest(), boxes=[])
    tensor = detection_record_batch(record, path.parent, image_size)["img"]
    return tensor, (size[0]/image.width, size[1]/image.height), offset, image.size


@torch.no_grad()
def predict(path, confidence=0.25, *, weights=WEIGHT):
    if not 0.0 < confidence <= 1.0:
        raise ValueError("Confidence must be in (0, 1].")
    model, labels = load(weights)
    x, scale, offset, size = prepare(path, model.input_size)
    boxes = decode(model(x), len(labels), end2end=model.end2end, confidence=confidence)[0]
    results = []
    for row in boxes.tolist():
        xyxy = [min(size[i % 2], max(0, (v - offset[i % 2]) / scale[i % 2]))
                for i, v in enumerate(row[:4])]
        if model.end2end and (xyxy[2] <= xyxy[0] or xyxy[3] <= xyxy[1]):
            continue
        results.append(dict(label=labels[int(row[5])], score=row[4], xyxy=xyxy))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="Path to an input image")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--weights", type=Path, help="Deployment or source bundle")
    choice.add_argument("--detector", choices=ARCHITECTURES, default="YOLOv8n",
                        help="Default YOLOv8n deployment. Use --weights for locally trained detectors")
    parser.add_argument("--confidence", type=float, default=0.25)
    args = parser.parse_args()
    args.weights = args.weights or bundled_path(args.detector)
    if not args.image.is_file():
        parser.error(f"Image does not exist: {args.image}")
    if not args.weights.is_file():
        if args.detector != "YOLOv8n":
            parser.error("Run train_source.py and use --weights <output>/best.pt for inference.")
        parser.error(f"Missing detector weights: {args.weights}")
    if not 0.0 < args.confidence <= 1.0:
        parser.error("--confidence must be in (0, 1]")
    print(json.dumps(predict(args.image, args.confidence, weights=args.weights),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
