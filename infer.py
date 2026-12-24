"""Load the ACDC deployment and detect objects in one image."""
import json
import sys
from pathlib import Path

from hashlib import sha256
from softcas.data import detection_record_batch
import torch
from PIL import Image
from ultralytics.nn.tasks import DetectionModel

from softcas.model import Assembly
from softcas.postprocess import decode
from softcas.state import Package, PortSpec, State

WEIGHT = Path(__file__).with_name("acdc-01-c1-stage4.pt")
PORTS = (4, 6, 9, 15, 18, 21)


def load(path=WEIGHT):
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    state = State.read(bundle["state"], bundle["deployed"])
    peers = {k: Package.read(v) for k, v in bundle["packages"].items()}
    if set(peers) != set(state.C) or any(v.hash != k for k, v in peers.items()):
        raise ValueError("Peer dependency mismatch")
    # Preserve the source detector's 80-channel classification branches.
    base = DetectionModel("yolov8n.yaml", nc=80, verbose=False)
    base.model[9].cv1.act = torch.nn.SiLU(inplace=True)
    head = base.model[-1]
    labels = bundle["labels"]
    head.nc = len(labels)
    head.no = head.reg_max * 4 + head.nc
    for branch in head.cv3:
        branch[-1] = torch.nn.Conv2d(branch[-1].in_channels, head.nc, 1)
    base.names = dict(enumerate(labels))
    base.yaml["nc"] = head.nc
    base.load_state_dict(bundle["detector"], strict=True)
    specs = [PortSpec(**spec) for spec in bundle["specs"]]
    model = Assembly(base.eval(), [f"model.{i}" for i in PORTS],
                     specs, state, peers, 0, "import")
    return model.eval(), labels


def prepare(path):
    with Image.open(path) as source:
        image = source.convert("RGB")
    scale = 1280 / max(image.size)
    size = tuple(round(d * scale) for d in image.size)
    offset = tuple((1280 - d) // 2 for d in size)
    path = Path(path).resolve()
    record = dict(image=str(path), image_sha256=sha256(path.read_bytes()).hexdigest(), boxes=[])
    tensor = detection_record_batch(record, path.parent, 1280)["img"]
    return tensor, (size[0]/image.width, size[1]/image.height), offset, image.size


@torch.no_grad()
def predict(path, confidence=0.25):
    model, labels = load()
    x, scale, offset, size = prepare(path)
    boxes = decode(model(x), len(labels), confidence=confidence)[0]
    results = []
    for row in boxes.tolist():
        xyxy = [min(size[i % 2], max(0, (v - offset[i % 2]) / scale[i % 2]))
                for i, v in enumerate(row[:4])]
        results.append(dict(label=labels[int(row[5])], score=row[4], xyxy=xyxy))
    return results


if __name__ == "__main__":
    print(json.dumps(predict(sys.argv[1]), indent=2))

