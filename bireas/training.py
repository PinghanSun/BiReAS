"""Run four-client training with D, V and A. Independent evaluation reads T."""
from dataclasses import asdict
import time
import shutil

import torch

from . import engine, run_stage
from .ablations import DIRECTIONS
from .backend import YoloBackend
from .cache import ContactExchange, PackageCache
from .checkpoints import (PREPROCESS, SOURCE_SCHEMA, bundled_path, detector, export_deployment,
                          ports, read_bundle)
from .detector_baselines import ARCHITECTURES
from .config import load_config, validate_config
from .data import ManifestSplit, StageData
from .datasets import ensure_disjoint, exclusion_keys, load_registry
from .evaluation import EvaluationCache
from .experiment_io import (BASELINES, CLIENTS, LABELS, ROOT,
                            file_hash, new_directory, read, save)
from .protocols import attach, check_schedule, code_hash, load_costs
from .releases import available_releases, release_window
from .resources import Cost, Ledger, TransferJournal
from .runtime import RuntimeSpec
from .state import FitSettings, Structure
from .training_views import POLICY


def methods():
    entries = {"BiReAS": ("main", None)}
    for kind in ("baselines", "ablations", "controls"):
        for path in sorted((ROOT / "configs" / kind).glob("*.json")):
            if path.stem in entries:
                raise ValueError("Duplicate method ID")
            entries[path.stem] = (kind, path)
    return entries


def configuration(doc, method, device, full_budget=False, architecture="YOLOv8n"):
    dataset, seed = doc["dataset"], doc["seed"]
    if dataset == "BDD100K" and (method not in ("BiReAS", "NoHandoff") or architecture != "YOLOv8n"):
        raise ValueError("BDD100K revisits use YOLOv8n with BiReAS or NoHandoff")
    if architecture not in ARCHITECTURES:
        raise ValueError(f"Unsupported detector {architecture!r}")
    cfg = load_config(ROOT / "configs" / f"BiReAS-{architecture}-{dataset}.json")
    if cfg["randomization"] != {"dataset": dataset, "detector": architecture}:
        raise ValueError("Configuration does not describe this dataset and detector")
    kind, path = methods()[method]
    selected = read(path) if path else {"name": "BiReAS"}
    if selected["name"] != method or (kind == "baselines") != (method in BASELINES):
        raise ValueError("Method ID differs from its configuration")
    if kind in ("ablations", "controls"):
        cfg.update(method=selected["method"], ablation=selected["ablation"])
    direction = DIRECTIONS.get(cfg["ablation"])
    if direction or method in {d.name for d in DIRECTIONS.values()} or "handoff" in selected:
        if (not direction or method != direction.name or selected.get("handoff") != direction.transition()
                or cfg["method"] != "bireas" or "attempts" in selected):
            raise ValueError("Method, handoff direction and ablation must agree")
        cfg["handoff"] = direction.transition()
    if "attempts" in selected:
        cfg["attempts"] = selected["attempts"]
        cfg["budgets"]["search"]["E"] = cfg["attempts"] + 1
        cfg["features"]["scales"]["remaining_E"] = cfg["attempts"] + 1
    if device == "cpu":
        # CPU qualification measures host RSS and tensor memory only.
        cfg["device_limits"].pop("cuda_peak_allocated_bytes", None)
    cfg["seed"] = seed
    cfg["runtime"].update(seed=seed, device=device,
                          family="cpu" if device == "cpu" else "desktop")
    # Attempt-limit comparisons need the same fitting budget, even on example data.
    short_schedule = doc["example"] and not full_budget and "attempts" not in selected
    if doc["example"]:
        cfg["purpose"] = "EXAMPLE"
        cfg["qualification_repeats"] = 2
    if short_schedule:
        cfg.update(example_profile=True, attempts=4)
        cfg["fitting"].update(stage_epochs=4, local_epochs=1, receiving_epochs=1)
        cfg["budgets"]["search"]["E"] = 5
        cfg["features"]["scales"]["remaining_E"] = 5
    validate_config(cfg)
    return cfg, selected, (96 if doc["example"] else cfg["protocol"]["image_size"])


def batches(doc, root, client, stage, size, cfg, baseline=False):
    domain = doc["client_order"][client][stage - 1]
    splits = {}
    for role in ("D", "V", "A"):
        rows = [r for r in doc["records"] if (r["client"], r["stage"], r["role"])
                == (client, stage, role)]
        if doc["partition"] == "frozen":
            rank = "baseline_rank" if baseline else "native_rank"
            rows.sort(key=lambda row: row[rank])
        splits[role] = ManifestSplit(
            role, client, stage, domain, rows, root, LABELS, size,
            cfg["fit_batch_size"] if role == "D" else cfg["evaluation_batch_size"],
            view_policy=POLICY if role == "D" else None,
            view_seed=doc["seed"])
    return StageData(**splits)


def new_ledger(cfg, serving=False):
    search = cfg["serving_budget"] if serving else cfg["budgets"]["search"]
    ledger = Ledger(Cost(**search), Cost(**cfg["budgets"]["release"]), enforce=("F", "E", "B", "W"))
    if not serving:
        ledger.begin()
    return ledger


class ClientLoop:
    """Visit C1 through C4 in order. Only published packages enter a peer catalogue."""

    def __init__(self, bundle, size, cfg, weights=None, *, profile=None, owners=CLIENTS):
        self.cfg = cfg
        weights = weights or bundled_path(cfg["randomization"]["detector"])
        self.backend = YoloBackend(weights, ports(bundle), LABELS, PREPROCESS, image_size=size,
                                   runtime=cfg["runtime"], prepared=bundle,
                                   formal=cfg["meter"]["strict"])
        attach(self.backend, cfg, profile)
        self.owners = owners
        self.caches, self.states = {}, {}
        self.windows = {c: [] for c in CLIENTS}
        self.public = {c: {} for c in CLIENTS}
        self.servers = {c: new_ledger(cfg, serving=True) for c in CLIENTS}
        self.evaluators = {c: EvaluationCache() for c in CLIENTS}
        self.journal = TransferJournal()
        fixed = cfg["fixed"]
        for owner in owners:
            cache = PackageCache(cfg["cache_bytes"], self.backend.specs)
            self.caches[owner] = cache
            self.states[owner] = engine.initial_state(
                self.backend, cache, Structure(tuple(fixed["mask"]), fixed["ratio"]),
                FitSettings(fixed["lr"], fixed["residual"]), cfg["seed"])
            cache.pin("deployed", self.states[owner].C)

    def run(self, stage, datasets, folder, info, *, live=None, publish=None):
        cfg = self.cfg
        outputs = []
        for owner, data in zip(self.owners, datasets, strict=True):
            cache, ledger = self.caches[owner], new_ledger(cfg)
            ledger.runtime, ledger.meter_policy = self.backend.runtime, cfg["meter"]
            exchange = ContactExchange(owner, cache, ledger, self.journal, catalogue_limit=64)
            if live:
                exchange = live(owner, cache, ledger, stage)
            elif cfg["method"] not in ("local", "local_nas_hpo"):
                for other in CLIENTS:
                    if owner != other and self.public[other]:
                        exchange.observe(other, self.public[other], time.time(),
                                         cfg["contact_quota"], self.servers[other])
            events = []
            stage_fn = run_stage if cfg["method"] == "bireas" else engine.run_stage
            params = {"report": events.append} if stage_fn is run_stage else {}
            result = stage_fn(self.backend, self.states[owner], data, cache, exchange,
                              ledger, cfg, retained=available_releases(self.windows[owner], cache),
                              evaluator=self.evaluators[owner], owner=owner, **params)
            context = dict(**info, client=owner, stage=stage, domain=data.D.domain)
            details = dict(context=context, stop=result.stop, actions=result.actions,
                           audit=result.audit, events=events, exchanges=exchange.records,
                           used={key: asdict(v) for key, v in ledger.used.items()},
                           published=[pkg.hash for pkg in result.published])
            save(folder / f"{owner}.json", details)
            errors = [row.get("error") for row in result.actions if row["status"] != "complete"]
            if live and any(r.get("kind") == "contact_failure" for r in exchange.records):
                raise RuntimeError("Incomplete four-device exchange. Check the peer logs.")
            if errors or result.audit.get("error") or "candidate_score" not in result.audit or any(ledger.violations().values()):
                reason = errors or result.audit.get("error") or result.stop
                raise RuntimeError(f"{owner} stage {stage} did not finish cleanly: {reason}")
            self.states[owner] = result.deployed
            self.windows[owner] = release_window(self.windows[owner], result.audit, result.deployed,
                                                  limit=cfg["retained_checkpoints"])
            for package in result.published:
                if publish:
                    publish(package)
                else:
                    self.public[owner][package.hash] = package.wire
            outfile = folder / f"{owner}.pt"
            export_deployment(outfile, self.backend, result.deployed, cache, context)
            outputs.append(outfile)
            print(f"{owner} stage {stage} | {len(result.actions)} trials | {result.stop}", flush=True)
        return outputs


def run(args, *, revisit=False):
    torch.set_num_threads(args.threads)
    if revisit:
        from .bdd100k import validate
        doc = read(args.train)
        validate(doc, "train")
        if args.stages != 8 or args.method not in ("BiReAS", "NoHandoff"):
            raise ValueError("Expected eight stages of BiReAS or NoHandoff")
    else:
        doc = load_registry(args.train, "train")
    name = getattr(args, "detector", "YOLOv8n")
    initial = getattr(args, "initial", None)
    weights = initial or bundled_path(name)
    cfg, selected, size = configuration(doc, args.method, args.device, args.full_budget, name)
    check_schedule(cfg, doc, args.stages)
    bundle = read_bundle(weights, expected=name)
    if initial and bundle.get("schema") != SOURCE_SCHEMA:
        raise ValueError("--initial requires a source detector from train_source.py")
    if bundle.get("initialization", {}).get("example") and not doc["example"]:
        raise ValueError("Example source weights cannot initialize a research run")
    train_keys = exclusion_keys(doc["records"])
    negatives = None
    if args.method == "pFedDIL":
        if not args.source:
            raise ValueError("pFedDIL requires --source with clear SOURCE_TRAIN negatives")
        neg = load_registry(args.source, "source")
        if neg["example"] != doc["example"]:
            raise ValueError("Example and research data cannot be mixed")
        if doc["partition"] == "frozen" and neg["partition"] != "frozen":
            raise ValueError("Frozen runs require the matching frozen clear source pool")
        ensure_disjoint(train_keys, neg["records"])
        negatives = (neg["records"], args.source.resolve().parent)
        train_keys = sorted(set(train_keys).union(exclusion_keys(neg["records"])))
    elif args.source:
        raise ValueError("--source is specific to pFedDIL")
    profile = load_costs(getattr(args, "cost_profile", None), cfg, bundle, args.method)
    protocol_id = "standard" if profile is None else f"measured-{cfg['cost_profile']}"
    profiles = {"image_size": size, "batch": cfg["fit_batch_size"],
                "epochs": cfg["fitting"]["stage_epochs"], "views": POLICY,
                "detector": name, "base": bundle["specs"][0]["base"]}
    info = dict(dataset=doc["dataset"], seed=doc["seed"], method=args.method,
                train_hash=doc["records_hash"], partition=doc["partition"], example=doc["example"],
                protocol_id=protocol_id, **profiles)
    print(f"{name} | {args.method} | {info['dataset']} | {args.stages} stages | {size}px | "
          f"{info['epochs']} epochs per stage | seed {info['seed']} | example={doc['example']}", flush=True)
    if args.check:
        RuntimeSpec(**cfg["runtime"]).validate()
        if profile is not None:
            ClientLoop(bundle, size, cfg, weights, profile=profile, owners=())
        else:
            detector(bundle)
        sources = [(doc["records"], args.train.resolve().parent)]
        if negatives:
            sources.append(negatives)
        for rows, root in sources:
            for row in rows:
                image = root / row["image"]
                if not image.is_file():
                    raise FileNotFoundError(image)
                if file_hash(image) != row["image_sha256"]:
                    raise ValueError(f"Content changed: {image}")
        print("Preflight complete. Verified input hashes, detector, runtime and configuration in check-only mode.")
        return
    if args.output is None:
        raise ValueError("Supply --output with a new directory for a training run")
    target = new_directory(args.output)
    save(target / "excluded.json", train_keys, compact=True)
    initial_file = None
    if initial and args.method in BASELINES:
        initial_file = "initial.pt"
        shutil.copyfile(weights, target / initial_file)
    manifest = dict(schema="bireas.run.v1", **info, config=cfg, recipe=selected,
                    code_sha256=code_hash(), registry_sha256=file_hash(args.train),
                    client_order=doc["client_order"], requested_stages=args.stages,
                    excluded_sha256=file_hash(target / "excluded.json"), weights_sha256=file_hash(weights),
                    initial_file=initial_file,
                    source_hash=neg["records_hash"] if negatives else None, stages=[], status="running",
                    torch_version=str(torch.__version__), threads=args.threads)
    save(target / "run.json", manifest)
    try:
        RuntimeSpec(**cfg["runtime"]).activate()
        if args.method in BASELINES:
            from .competitors import BaselineLoop
            loop = BaselineLoop(bundle, selected, cfg, negatives, target)
        else:
            loop = ClientLoop(bundle, size, cfg, weights, profile=profile)
        for stage in range(1, args.stages + 1):
            folder = target / f"stage-{stage:02d}"
            folder.mkdir()
            sets = [batches(doc, args.train.resolve().parent, owner, stage, size, cfg, args.method in BASELINES)
                    for owner in CLIENTS]
            paths = loop.run(stage, sets, folder, info)
            table = [{"path": path.relative_to(target).as_posix(), "sha256": file_hash(path)}
                     for path in paths]
            manifest["stages"].append(dict(stage=stage, files=table))
            save(target / "run.json", manifest)
        manifest["status"] = "complete"
    except BaseException:
        manifest["status"] = "incomplete"
        raise
    finally:
        save(target / "run.json", manifest)
    entry = "bdd100k.py revisit" if revisit else "evaluate.py"
    print(f"Training complete. Evaluate the saved stages separately with {entry}.")
