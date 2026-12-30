"""Restore a specific eight-class source detector or an adapted BiReAS deployment."""
from contextlib import redirect_stdout
from dataclasses import asdict
import hashlib
from pathlib import Path
import sys

import torch

from .detector_baselines import ARCHITECTURES, new_detector
from .experiment_io import LABELS, ROOT, WEIGHTS, file_hash, read
from .model import Assembly
from .state import Package, PortSpec, State, canonical

PREPROCESS = "rgb_letterbox114_bilinear_float32_div255"
SOURCE_SCHEMA = "bireas.source-weights.v1"


def profile(name):
    if name not in ARCHITECTURES:
        raise ValueError(f"Unknown detector {name!r}")
    data = read(ROOT / "configs" / "detectors" / f"{name}.json")
    if (data["schema"] != "bireas.detector-profile.v1" or data["detector"] != name
            or len(set(data["modules"])) != 6 or len(data["modules"]) != 6
            or len(data["channels"]) != 6 or data["strides"] != [8, 16, 32, 8, 16, 32]
            or data["end2end"] is not (name == "YOLO26n")):
        raise ValueError(f"Incorrect detector profile for {name}")
    return data


def bundled_path(name):
    return ROOT / "weights" / profile(name)["weights"]


def architecture(bundle):
    # The bundled ACDC deployment uses YOLOv8n.
    return bundle.get("architecture", "YOLOv8n")


def ports(bundle):
    return tuple(profile(architecture(bundle))["modules"])


def specs_for(name, identity):
    data = profile(name)
    return tuple(PortSpec(identity, LABELS, PREPROCESS, i, channels, stride)
                 for i, (channels, stride) in enumerate(zip(data["channels"], data["strides"], strict=True)))


def tensor_digest(state):
    """Bind a trained base to its tensor content independently of torch.save metadata."""
    hasher = hashlib.sha256()
    for key in sorted(state):
        tensor = state[key].detach().cpu().contiguous()
        hasher.update(f"{key}:{tensor.dtype}:{tuple(tensor.shape)}\n".encode())
        hasher.update(tensor.numpy().tobytes())
    return hasher.hexdigest()


def source_bundle(name, state, training, *, original_sha=None):
    tensors = {k: v.detach().cpu().clone() for k, v in state.items()}
    fingerprint = tensor_digest(tensors)
    identity = original_sha or fingerprint
    return dict(schema=SOURCE_SCHEMA, architecture=name, detector=tensors, labels=list(LABELS),
                specs=[asdict(s) for s in specs_for(name, identity)], tensor_sha256=fingerprint,
                initialization=training)


def read_bundle(path=WEIGHTS, expected=None):
    path = Path(path)
    if not path.is_file() and expected in ("YOLO11n", "YOLO26n") and path == bundled_path(expected):
        raise FileNotFoundError(
            f"Prepare {expected} with train_source.py and pass --initial <output>/best.pt to train.py. "
            "See docs/INITIALIZATION.md.")
    if path.resolve().parent == WEIGHTS.parent.resolve():
        manifest = read(path.with_suffix(".json"))
        if file_hash(path) != manifest["sha256"] or manifest["file"] != path.name:
            raise ValueError("The bundled BiReAS weights differ from the manifest")
    bundle = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(bundle, dict) or not {"detector", "labels", "specs"} <= bundle.keys():
        raise ValueError("Expected a BiReAS eight-class source or deployment bundle")
    name = architecture(bundle)
    if expected is not None and name != expected:
        raise ValueError(f"Detector mismatch: requested {expected}, received {name}")
    if tuple(bundle["labels"]) != LABELS:
        raise ValueError("The eight-class detector vocabulary or order differs")
    specs = tuple(PortSpec(**spec) for spec in bundle["specs"])
    if len(specs) != 6 or specs != specs_for(name, specs[0].base):
        raise ValueError("Invalid detector port interfaces")
    if "context" in bundle:
        ctx = bundle["context"]
        if ctx["detector"] != name or ctx["base"] != specs[0].base:
            raise ValueError("Deployment context differs from the declared detector")
    if bundle.get("schema") == SOURCE_SCHEMA:
        if "state" in bundle or type(bundle["initialization"].get("example")) is not bool:
            raise ValueError("Expected source-only weights with explicit provenance")
        fingerprint = tensor_digest(bundle["detector"])
        if fingerprint != bundle["tensor_sha256"]:
            raise ValueError("Detector tensor digest mismatch")
        if specs[0].base != fingerprint:
            selected = profile(name)["selection"]["checkpoint_sha256"]
            manifest = read(bundled_path(name).with_suffix(".json"))
            if specs[0].base != selected or manifest.get("tensor_sha256") != fingerprint:
                raise ValueError("Unexpected archived detector identity")
    elif not {"state", "deployed", "packages"} <= bundle.keys():
        raise ValueError("Incomplete BiReAS deployment")
    return bundle


def transfer80_template():
    """The selected YOLOv8n detector retains COCO's 80-channel classifier width."""
    with redirect_stdout(sys.stderr):
        import ultralytics
        from ultralytics.cfg import get_cfg
        from ultralytics.nn.tasks import DetectionModel
    if ultralytics.__version__ != "8.4.0":
        raise RuntimeError("Detector ports require validated ultralytics==8.4.0")
    base = DetectionModel("yolov8n.yaml", nc=80, verbose=False)
    base.model[9].cv1.act = torch.nn.SiLU(inplace=True)
    head = base.model[-1]
    head.nc = len(LABELS)
    head.no = head.reg_max * 4 + head.nc
    for branch in head.cv3:
        branch[-1] = torch.nn.Conv2d(branch[-1].in_channels, head.nc, 1)
    base.names = dict(enumerate(LABELS))
    base.yaml["nc"] = len(LABELS)
    base.args = get_cfg()
    base.criterion = None
    return base.float().eval()


def detector(bundle):
    """Restore only the base. Never load learned adapters into a fresh online run."""
    name = architecture(bundle)
    if name == "YOLOv8n":
        base = transfer80_template()
    else:
        with redirect_stdout(sys.stderr):
            base = new_detector(name, "cpu")
    base.load_state_dict(bundle["detector"], strict=True)
    if bool(getattr(base, "end2end", False)) != profile(name)["end2end"]:
        raise ValueError("Wrong detector output contract")
    return base.float().eval()


def load_deployment(path=WEIGHTS):
    return _deployment(read_bundle(path))


def _deployment(bundle):
    if bundle.get("schema") == SOURCE_SCHEMA:
        raise ValueError("A source detector is not a deployment. Use infer.py or train.py --initial.")
    state = State.read(bundle["state"], bundle["deployed"])
    peers = {k: Package.read(v) for k, v in bundle["packages"].items()}
    if set(peers) != set(state.C) or any(v.hash != k for k, v in peers.items()):
        raise ValueError("Peer dependency mismatch")
    specs = [PortSpec(**spec) for spec in bundle["specs"]]
    model = Assembly(detector(bundle), [f"model.{i}" for i in ports(bundle)],
                     specs, state, peers, 0, "import")
    size = bundle.get("context", {}).get("image_size", 1280)
    if size not in (96, 640, 1280):
        raise ValueError("Unexpected deployment input resolution")
    model.input_size = size
    model.end2end = profile(architecture(bundle))["end2end"]
    return model.eval(), bundle["labels"]


def load_predictor(path=WEIGHTS):
    bundle = read_bundle(path)
    if bundle.get("schema") != SOURCE_SCHEMA:
        return _deployment(bundle)
    model = detector(bundle)
    model.input_size = 96 if bundle["initialization"]["example"] else 1280
    return model, bundle["labels"]


def export_deployment(path, backend, state, cache, context):
    """A standalone inference bundle containing only required peer packages."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "architecture": context["detector"],
        "detector": {k: v.detach().cpu() for k, v in backend.base.state_dict().items()},
        "specs": [asdict(spec) for spec in backend.specs],
        "labels": list(LABELS),
        "deployed": state.hash,
        "state": canonical({"hash": state.hash, "state": asdict(state)}),
        "packages": {key: cache.get(key).wire for key in state.C},
        "context": context,
    }
    torch.save(data, path)
