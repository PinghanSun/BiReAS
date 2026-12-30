"""Evaluate saved deployments on the shared, held-out test split T."""
import torch

from .checkpoints import SOURCE_SCHEMA, bundled_path, load_deployment, read_bundle
from .coco_evaluation import batch_targets, coco_bbox_report
from .competitors import predict, restore_policy
from .data import ManifestSplit
from .datasets import ensure_disjoint, load_registry
from .experiment_io import (BASELINES, CLIENTS, DOMAINS, LABELS, WEIGHTS, child_path,
                            file_hash, read, save)
from .postprocess import decode
from .runtime import RuntimeSpec

REPORT = "bireas.evaluation.v1"
CONTEXT = ("method", "dataset", "seed", "detector", "base", "image_size", "train_hash",
           "partition", "example", "epochs", "batch", "views")


@torch.no_grad()
def evaluate_domain(split, runtime, prediction):
    predictions, targets = [], []
    for batch in split.batches:
        decoded = prediction(runtime.batch(batch["img"]))
        if len(decoded) != len(batch["img"]):
            raise ValueError("The prediction count does not match the evaluation batch")
        predictions.extend(t.detach().float().cpu() for t in decoded)
        targets.extend(batch_targets(batch))
    metrics = coco_bbox_report(predictions, targets, LABELS)
    if metrics["AP50_95"] is None:
        raise ValueError(f"No nonignored positive ground truth in {split.domain}")
    return metrics


def test_splits(test, path, size, batch_size):
    return {domain: ManifestSplit("T", "shared", 0, domain,
                                  [r for r in test["records"] if r["domain"] == domain],
                                  path.parent, LABELS, size, batch_size)
            for domain in DOMAINS[test["dataset"]]}


def checked_files(folder, record, count):
    items = record["files"]
    if len(items) != count or len(set(f["path"] for f in items)) != count:
        raise ValueError("Incomplete or duplicate stage files")
    paths = []
    for item in items:
        path = child_path(folder, item["path"])
        if file_hash(path) != item["sha256"]:
            raise ValueError(f"Corrupt stage file {item['path']}")
        paths.append(path)
    return paths


def validate_context(context, info, stage):
    if any(context.get(k) != info[k] for k in CONTEXT) or context["stage"] != stage:
        raise ValueError("A stage file belongs to a different run")


def evaluate_run(folder, test, path, runtime, batch_size, *, protocol="trajectory"):
    info = read(folder / "run.json")
    if protocol in ("transfer", "revisit"):
        from .bdd100k import DOMAINS as bdd_domains, validate, validate_order
        validate(test, "val")
        if protocol == "revisit":
            validate_order(info["client_order"])
            if (info["dataset"] != "BDD100K" or info["requested_stages"] != 8
                    or info["partition"] != test["partition"] or info["method"] not in ("BiReAS", "NoHandoff")):
                raise ValueError("Expected a complete BDD100K revisit run")
        elif info["dataset"] not in DOMAINS or info["requested_stages"] != 4:
            raise ValueError("Transfer requires a complete ACDC or ControlledFog run")
        if info["example"]:
            raise ValueError("Use research deployments for BDD100K")
    elif protocol != "trajectory":
        raise ValueError("Unknown evaluation protocol")
    if (info["schema"] != "bireas.run.v1" or info["status"] != "complete"
            or [s["stage"] for s in info["stages"]] != list(range(1, info["requested_stages"] + 1))
            or not 1 <= info["requested_stages"] <= (8 if protocol == "revisit" else 4)):
        raise ValueError("The run does not contain a complete requested stage sequence")
    if protocol == "trajectory" and (info["dataset"] != test["dataset"] or info["example"] != test["example"]):
        raise ValueError("Evaluation dataset or example status differs from training")
    if protocol == "trajectory" and (info["partition"] == "frozen") != (test["partition"] == "frozen"):
        raise ValueError("Frozen runs and custom test sets cannot be mixed")
    exclusions = folder / "excluded.json"
    if info["excluded_sha256"] != file_hash(exclusions):
        raise ValueError("The exclusion list has changed since training")
    ensure_disjoint(read(exclusions), test["records"])
    if protocol == "trajectory":
        splits = test_splits(test, path, info["image_size"], batch_size)
    else:
        levels = ("all",) if protocol == "transfer" else bdd_domains
        splits = {d: ManifestSplit("T", "shared", 0, d,
                                   [r for r in test["records"] if d == "all" or r["domain"] == d],
                                   path.parent, LABELS, info["image_size"], batch_size) for d in levels}
    rows = []
    baseline = info["method"] in BASELINES
    if baseline:
        initial = info.get("initial_file")
        if initial not in (None, "initial.pt"):
            raise ValueError("Unexpected shared starting detector path")
        weights = child_path(folder, initial) if initial else bundled_path(info["detector"])
        if info["weights_sha256"] != file_hash(weights):
            raise ValueError("The shared starting detector has changed")
        bundle = read_bundle(weights, expected=info["detector"])
        if bundle["specs"][0]["base"] != info["base"]:
            raise ValueError("Incorrect starting detector identity")
    for record in info["stages"]:
        stage = record["stage"]
        files = checked_files(folder, record, 1 if baseline else len(CLIENTS))
        if baseline:
            checkpoint = torch.load(files[0], map_location="cpu", weights_only=True)
            validate_context(checkpoint["context"], info, stage)
            policy = restore_policy(bundle, checkpoint, runtime.device)
            del checkpoint
        for i, owner in enumerate(CLIENTS):
            domains = info["client_order"][owner][:stage]
            if baseline:
                def prediction(images):
                    return predict(policy, info["method"], i, images)
            else:
                context = read_bundle(files[i], expected=info["detector"])["context"]
                validate_context(context, info, stage)
                if context["client"] != owner or context["domain"] != domains[-1]:
                    raise ValueError("Incorrect client or current domain in saved deployment")
                model, _ = load_deployment(files[i])
                model = model.to(runtime.device).eval()

                def prediction(images):
                    return decode(model(images), len(LABELS), end2end=model.end2end)
            targets = ("all",) if protocol == "transfer" else dict.fromkeys(domains)
            for domain in targets:
                scores = evaluate_domain(splits[domain], runtime, prediction)
                rows.append(dict(client=owner, stage=stage, current=domains[-1],
                                 domain=domain, metrics=scores))
            if not baseline:
                del model
        if baseline:
            del policy
        print(f"Stage {stage} complete | {len(rows)} client-domain scores", flush=True)
    return dict(scope=protocol, protocol_id=info.get("protocol_id", "standard"), **{key: info[key] for key in CONTEXT},
                source_hash=info["source_hash"], order=info["client_order"],
                stages=info["requested_stages"], run_sha256=file_hash(folder / "run.json"),
                rows=rows)


def evaluate_one(weights, test, path, runtime, batch_size):
    bundle = read_bundle(weights)
    if bundle.get("schema") == SOURCE_SCHEMA:
        raise ValueError("Use a stage deployment for T evaluation, not a source-only detector")
    context = bundle.get("context")
    if context is None:
        if file_hash(weights) != file_hash(WEIGHTS):
            raise ValueError("Use an exported deployment with context or the bundled ACDC weights")
        meta = read(WEIGHTS.with_suffix(".json"))
        context = {k: meta[k] for k in ("method", "dataset", "seed", "detector", "client", "stage")}
        context["image_size"] = meta["input_size"]
    if context["dataset"] != test["dataset"]:
        raise ValueError("The single model must match the dataset of the T registry")
    if context.get("example", False) and not test["example"]:
        raise ValueError("An example deployment cannot be used for research reporting")
    model, _ = load_deployment(weights)
    model.to(runtime.device).eval()
    size = 96 if test["example"] else context["image_size"]
    splits = test_splits(test, path, size, batch_size)
    rows = []
    for domain, split in splits.items():
        scores = evaluate_domain(split, runtime, lambda images: decode(model(images), len(LABELS), end2end=model.end2end))
        rows.append(dict(client=context["client"], stage=context["stage"], domain=domain, metrics=scores))
    return dict(scope="single_deployment", method=context["method"], dataset=context["dataset"],
                seed=context["seed"], detector=context["detector"], weights_sha256=file_hash(weights),
                image_size=size, rows=rows)


def run(args):
    if args.output.exists():
        raise FileExistsError("Refusing to replace an existing report")
    if args.output.suffix.lower() != ".json":
        raise ValueError("Supply a new .json report path")
    torch.set_num_threads(args.threads)
    runtime = RuntimeSpec(device=args.device, family="cpu" if args.device == "cpu" else "desktop")
    runtime.activate()
    test = load_registry(args.test, "test")
    if args.run:
        report = evaluate_run(args.run, test, args.test.resolve(), runtime, args.batch_size)
    else:
        report = evaluate_one(args.weights or WEIGHTS, test, args.test.resolve(), runtime, args.batch_size)
    report.update(schema=REPORT, role="T", example=test["example"], test_hash=test["records_hash"],
                  score_units="fraction", evaluation_device=str(runtime.device),
                  evaluation_batch_size=args.batch_size, evaluation_threads=args.threads)
    save(args.output, report)
    print(f"Saved {report['scope']} with {len(report['rows'])} T scores to {args.output}")
