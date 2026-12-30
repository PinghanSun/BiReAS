"""Supervised, labelled clear-and-fog initialization. Model selection uses clear SOURCE_VAL only."""
import copy
import math
import os
from pathlib import Path
import random
import tempfile

import numpy as np
import torch
from torch import nn

from .checkpoints import (bundled_path, detector, profile, read_bundle, source_bundle,
                          transfer80_template)
from .coco_evaluation import batch_targets, coco_bbox_report
from .data import DetectionBatches
from .detector_baselines import new_detector
from .experiment_io import LABELS, ROOT, digest, file_hash, new_directory, read, save
from .postprocess import decode
from .source_data import load_source

RIDER = LABELS.index("rider")


def seed_runtime(seed, threads, device):
    if type(threads) is not int or threads < 1:
        raise ValueError("Expected a positive thread count")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    device = torch.device(device)
    if device.type not in ("cuda", "cpu") or (device.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError("Choose CPU or an available CUDA device")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    return device


def _transfer80(model, donor, seed):
    """Retain the original SPPF and COCO-width classifiers; seed the missing rider row."""
    head, original = model.model[-1], donor.model[-1]
    transfer = {LABELS.index(name): i for i, name in donor.names.items() if name in LABELS}
    if set(transfer) != set(range(len(LABELS))) - {RIDER} or original.nc != 80:
        raise ValueError("Expected seven shared COCO labels and one new rider class")
    initial = donor.state_dict()
    compatible = {k: initial[k] for k, v in model.state_dict().items()
                  if k in initial and initial[k].shape == v.shape}
    missing = model.load_state_dict(compatible, strict=False).missing_keys
    if len(missing) != 36 or any(not k.startswith("model.22.cv3.") for k in missing):
        raise ValueError("Unexpected YOLOv8n COCO projection")
    model.model[9] = copy.deepcopy(donor.model[9])
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.manual_seed(seed)
        for i, branch in enumerate(original.cv3):
            old = branch[-1]
            if old.in_channels != 80 or old.kernel_size != (1, 1):
                raise ValueError("Wrong donor head width")
            layer = nn.Conv2d(old.in_channels, len(LABELS), 1, bias=True)
            layer.bias.copy_(head.cv3[i][-1].bias)
            for dst, src in transfer.items():
                layer.weight[dst].copy_(old.weight[src])
                layer.bias[dst].copy_(old.bias[src])
            head.cv3[i] = copy.deepcopy(branch)
            head.cv3[i][-1] = layer
    return model


def initialize(info, coco, *, example):
    """Only the three pinned upstream COCO files can enter the Ultralytics loader."""
    cfg, name = info["source"], info["detector"]
    if coco is None:
        if not example:
            raise ValueError(f"Supply --coco {info['coco']['file']} for a research run")
        if cfg["recipe"] == "transfer80":
            return transfer80_template()
        return new_detector(name, "cpu", seed=cfg["seed"]).eval()
    if file_hash(coco) != info["coco"]["sha256"]:
        raise ValueError(f"Incorrect COCO checkpoint for {name}. See the detector profile.")
    from ultralytics import YOLO
    donor = YOLO(str(Path(coco).resolve())).model.float().cpu().eval()
    model = new_detector(name, "cpu", seed=cfg["seed"]).eval()
    if cfg["recipe"] == "transfer80":
        return _transfer80(model, donor, cfg["seed"])
    if [type(m) for m in donor.model] != [type(m) for m in model.model]:
        raise ValueError("Wrong COCO architecture")
    wanted = model.state_dict()
    compatible = {k: v for k, v in donor.state_dict().items()
                  if k in wanted and wanted[k].shape == v.shape}
    if sum(v.numel() for v in compatible.values()) != cfg["expected_transfer"]:
        raise ValueError("Unexpected number of compatible COCO parameters")
    model.load_state_dict(compatible, strict=False)
    return model


@torch.no_grad()
def validate(model, batches, device):
    model.eval()
    predictions, targets = [], []
    for batch in batches:
        targets.extend(batch_targets(batch))
        raw = model(batch["img"].to(device))
        decoded = decode(raw, len(LABELS), end2end=bool(getattr(model, "end2end", False)))
        predictions.extend(t.detach().cpu() for t in decoded)
    result = coco_bbox_report(predictions, targets, LABELS)
    if (result["images"] != len(batches.records) or result["AP50_95"] is None
            or not math.isfinite(result["AP50_95"])):
        raise ValueError("Invalid clear SOURCE validation results")
    return {k: result[k] for k in ("images", "AP50", "AP50_95", "supported_classes", "per_class")}


def parameters(model, cfg):
    if cfg["recipe"] == "transfer80":
        model.requires_grad_(False)
        for branch in model.model[-1].cv3:
            branch[-1].requires_grad_(True)
    return [p for p in model.parameters() if p.requires_grad]


def step_rate(cfg, step, steps_per_epoch):
    if cfg["recipe"] != "transfer80":
        return cfg["lr"]
    progress = step / max(1, cfg["epochs"] * steps_per_epoch - 1)
    cosine = 0.1 + 0.9 * (1 + math.cos(math.pi * progress)) / 2
    return cfg["lr"] * cosine * min(1, (step + 1) / max(1, steps_per_epoch // 10))


def fit_epoch(net, train, device, cfg, epoch, optimizer, params, initial, folder):
    transfer = cfg["recipe"] == "transfer80"
    warm = transfer and epoch <= cfg["warm_epochs"]
    order = list(range(len(train.records)))
    random.Random(cfg["seed"] + epoch - (0 if transfer else 1)).shuffle(order)
    batches = train.shuffled(order)
    net.train(not transfer)
    losses, seen = [], 0
    for index, batch in enumerate(batches):
        if (folder / "PAUSE").exists():
            return None
        step = (epoch - 1) * len(batches) + index
        rate = step_rate(cfg, step, len(batches))
        optimizer.param_groups[0]["lr"] = rate
        optimizer.zero_grad(set_to_none=True)
        local = {k: batch[k].to(device) for k in ("img", "batch_idx", "bboxes", "cls")}
        output = net(local["img"])
        losses_raw, _ = net.loss(local, preds=output[1] if transfer else output)
        loss = losses_raw.sum() / len(local["img"])
        if not torch.isfinite(loss):
            raise ValueError("Nonfinite SOURCE loss")
        loss.backward()
        if transfer:
            with torch.no_grad():
                for p, start in zip(params, initial, strict=True):
                    if warm:
                        grad = p.grad[RIDER].clone()
                        p.grad.zero_()
                        p.grad[RIDER].copy_(grad)
                    else:
                        p.grad.add_(p - start, alpha=cfg["anchor"])
            nn.utils.clip_grad_norm_(params, cfg["gradient_clip"], error_if_nonfinite=True)
        optimizer.step()
        seen += len(local["img"])
        losses.append(float(loss.detach()))
        if index % 25 == 0 or index + 1 == len(batches):
            save(folder / "progress.json", dict(epoch=epoch, update=step + 1,
                 batches=len(batches), seen=seen, loss=losses[-1], lr=rate))
    if seen != len(order):
        raise ValueError("Incomplete SOURCE epoch")
    if warm:
        shared = [i for i in range(len(LABELS)) if i != RIDER]
        if any(not torch.equal(p[shared], w[shared]) for p, w in zip(params, initial, strict=True)):
            raise ValueError("Shared classes changed during rider-only warm-up")
    return dict(epoch=epoch, updates=epoch * len(batches), images=seen, lr_end=rate,
                first_loss=losses[0], mean_loss=sum(losses) / len(losses))


def _save_weights(path, obj):
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as f:
        temporary = Path(f.name)
    try:
        torch.save(obj, temporary)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _state(net):
    return {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}


def _code_signature():
    modules = ("initialization", "source_data", "detector_baselines", "checkpoints",
               "data", "postprocess", "coco_evaluation")
    return {name: file_hash(ROOT / "bireas" / f"{name}.py") for name in modules}


def _fit(net, cfg, train, valid, device, folder, resume, signature):
    params = parameters(net, cfg)
    transfer = cfg["recipe"] == "transfer80"
    initial = [p.detach().clone() for p in params] if transfer else []
    optimizer = torch.optim.AdamW(params, lr=cfg["lr"], betas=tuple(cfg["betas"]),
                                  weight_decay=cfg["weight_decay"], eps=cfg["epsilon"])
    history, best_state, best_row = [], None, None
    last = folder / "last.pt"

    def commit():
        state = dict(signature=digest(signature), current=_state(net),
                     optimizer=optimizer.state_dict(), history=history, best=best_state,
                     best_row=best_row, rng=torch.get_rng_state(),
                     cuda_rng=torch.cuda.get_rng_state(device) if device.type == "cuda" else None)
        _save_weights(last, state)
        save(folder / "history.json", history)

    if resume:
        state = torch.load(last, map_location="cpu", weights_only=True)
        if state["signature"] != digest(signature):
            raise ValueError("The last checkpoint belongs to another source run")
        net.load_state_dict(state["current"], strict=True)
        optimizer.load_state_dict(state["optimizer"])
        best_state, history, best_row = state["best"], state["history"], state["best_row"]
        torch.set_rng_state(state["rng"])
        if device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        del state
    else:
        if transfer:
            best_row = dict(epoch=0, updates=0, validation=validate(net, valid, device))
            best_state = _state(net)
            history.append(best_row)
        commit()

    first = history[-1]["epoch"] + 1 if history else 1
    for epoch in range(first, cfg["epochs"] + 1):
        if transfer and epoch - 1 - best_row["epoch"] >= cfg["patience"]:
            break
        row = fit_epoch(net, train, device, cfg, epoch, optimizer, params, initial, folder)
        if row is None:
            print(f"Paused. Remove the PAUSE file and use --resume to restart epoch {epoch}.")
            return None
        row["validation"] = validate(net, valid, device)
        history.append(row)
        score = row["validation"]["AP50_95"]
        if best_row is None or score > best_row["validation"]["AP50_95"]:
            best_state, best_row = _state(net), row
        commit()
        print(f"Epoch {epoch} | SOURCE_VAL AP50_95 {score:.6f} | selected epoch {best_row['epoch']}",
              flush=True)
    return best_state, best_row, history


def run(args):
    info = profile(args.detector)
    cfg = dict(info["source"])
    threads = args.threads if args.threads is not None else cfg["threads"]
    device = seed_runtime(cfg["seed"], threads, args.device)
    source = load_source(args.data)
    example = source["example"]
    if example:
        cfg.update(image_size=96, epochs=2)
    data_root = args.data.resolve().parent
    train = DetectionBatches(source["train"], data_root, cfg["image_size"], cfg["batch_size"])
    valid = DetectionBatches(source["validation"], data_root, cfg["image_size"],
                             cfg["validation_batch_size"])
    print(f"{args.detector} | {cfg['recipe']} | {cfg['image_size']}px | "
          f"{len(train.records)} train | {len(valid.records)} clear validation | example={example}",
          flush=True)
    if args.validate_bundled:
        if args.coco or args.resume:
            raise ValueError("Bundled validation uses the packaged detector only")
        bundle = read_bundle(bundled_path(args.detector), args.detector)
        result = validate(detector(bundle).to(device), valid, device)
        print(f"Bundled base | SOURCE_VAL AP50_95 {result['AP50_95']:.10f}")
        if args.output:
            target = new_directory(args.output)
            save(target / "source-validation.json", dict(scope="SOURCE_VAL", example=example,
                 detector=args.detector, base=bundle["specs"][0]["base"], device=str(device),
                 threads=threads, image_size=cfg["image_size"], batch_size=cfg["validation_batch_size"],
                 data_hash=source["hashes"]["validation"], metrics=result))
        return
    net = initialize(info, args.coco, example=example).to(device).eval()
    signature = dict(detector=args.detector, recipe=cfg, device=str(device), threads=threads,
                     scope="source_supervised", example=example, inputs=source["hashes"],
                     coco_sha256=file_hash(args.coco) if args.coco else None,
                     torch=str(torch.__version__), code=_code_signature(),
                     selection="max clear SOURCE_VAL AP50_95, earliest on ties")
    if args.check:
        with torch.no_grad():
            probe = net(valid[0]["img"].to(device))
            if len(decode(probe, len(LABELS), end2end=info["end2end"])) != 1:
                raise ValueError("Source output contract failed")
        print("Read-only check passed for source records, classifier transfer and validation forward pass.")
        return
    if not args.output:
        raise ValueError("Provide a new --output directory")
    if args.resume:
        folder = args.output.resolve()
        if (folder / "best.json").exists() or read(folder / "source_config.json") != signature:
            raise ValueError("Resume requires an unfinished run with unchanged source inputs and settings")
    else:
        folder = new_directory(args.output)
        save(folder / "source_config.json", signature)
    result = _fit(net, cfg, train, valid, device, folder, args.resume, signature)
    if result is None:
        return
    tensors, best, history = result
    selection = dict(split="SOURCE_VAL", metric="AP50_95", best_epoch=best["epoch"],
                     best_update=best["updates"], total_updates=history[-1]["updates"],
                     score=best["validation"]["AP50_95"])
    training = dict(example=example, scope="source_supervised", recipe=cfg["recipe"], seed=cfg["seed"],
                    selection=selection, coco_sha256=signature["coco_sha256"],
                    training_images=len(train.records), validation_images=len(valid.records),
                    config_sha256=file_hash(folder / "source_config.json"))
    bundle = source_bundle(args.detector, tensors, training)
    out = folder / "best.pt"
    _save_weights(out, bundle)
    restored = detector(read_bundle(out, args.detector)).to(device).eval()
    net.load_state_dict(tensors, strict=True)
    net.eval()
    with torch.no_grad():
        image = valid[0]["img"].to(device)
        original, reloaded = net(image)[0], restored(image)[0]
        torch.testing.assert_close(original, reloaded, atol=1e-5, rtol=1e-5)
    save(folder / "best.json", dict(detector=args.detector, file=out.name, sha256=file_hash(out),
         tensor_sha256=bundle["tensor_sha256"], initialization=training,
         reload_max_abs=float((original - reloaded).abs().max())))
    print(f"Verified {out} | epoch {selection['best_epoch']} | example={example}")
