from __future__ import annotations

from pathlib import Path

import torch

LABELS = ("person", "rider", "car", "truck", "bus", "train", "motorcycle", "bicycle")

ARCHITECTURES = {
    "YOLOv8n": "yolov8n.yaml",
    "YOLO11n": "yolo11n.yaml",
    "YOLO26n": "yolo26n.yaml",
}


def detector_loss(model, batch):
    """Ultralytics 8.4.0 native detection loss, normalized per image."""
    if model.training:
        losses, _ = model.loss(batch)
    else:
        predictions = model(batch["img"])
        if not isinstance(predictions, tuple) or len(predictions) < 2:
            raise RuntimeError("Pinned detector raw evaluation contract changed")
        losses, _ = model.loss(batch, preds=predictions[1])
    return losses.sum() / batch["img"].shape[0]


def new_detector(architecture, device, *, checkpoint=None, seed=0):
    import ultralytics
    from ultralytics.cfg import get_cfg
    from ultralytics.nn.tasks import DetectionModel

    if ultralytics.__version__ != "8.4.0":
        raise RuntimeError("Detector ports require validated ultralytics==8.4.0")
    if architecture not in ARCHITECTURES:
        raise ValueError("Unknown registered detector architecture")
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        if checkpoint is None:
            model = DetectionModel(
                ARCHITECTURES[architecture], nc=len(LABELS), verbose=False
            )
        else:
            from ultralytics import YOLO

            path = Path(checkpoint)
            if not path.is_file():
                raise FileNotFoundError(path)
            model = YOLO(str(path)).model
            if tuple(model.names.values()) != LABELS:
                raise ValueError(
                    "Native checkpoint must have the fixed eight-class vocabulary"
                )

            expected = DetectionModel(
                ARCHITECTURES[architecture], nc=len(LABELS), verbose=False
            )
            shapes = lambda m: {n: tuple(t.shape) for n, t in m.state_dict().items()}
            if shapes(model) != shapes(expected):
                raise ValueError(
                    "Checkpoint architecture differs from the declared detector"
                )
            del expected
    model.names = dict(enumerate(LABELS))
    model.criterion = None
    model.args = get_cfg()
    model = model.float().to(device)
    model.requires_grad_(True)

    for name, parameter in model.named_parameters():
        if ".dfl." in name:
            parameter.requires_grad_(False)
    return model
