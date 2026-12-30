"""Matched detector baselines under the same client schedule and initial detector."""
import copy
import io
import math
import socket
import statistics
from threading import Thread
import time
from types import SimpleNamespace

import torch

from .baselines import create
from .baselines.common import Batches, DetectorTask, snapshot, trainable
from .baselines.demodcl import AnchorMapping, DeModCL
from .checkpoints import detector
from .data import detection_record_batch
from .experiment_io import CLIENTS, save
from .runtime import RuntimeSpec


class Stream:
    """Advance the view cycle on optimizer reads, including the final partial batch."""

    def __init__(self, split, runtime, source=None):
        self.batches = split.batches
        self.runtime = runtime
        self.source = source
        self.updates = self.seen = 0

    def __len__(self):
        return len(self.batches)

    def __getitem__(self, index):
        if isinstance(index, slice):
            return tuple(self[i] for i in range(*index.indices(len(self))))
        return self.runtime.batch(self.batches[index])

    def validate_auxiliary_records(self):
        if not self.source or not self.source[0]:
            raise ValueError("No verified auxiliary negatives for pFedDIL")

    def training_item(self, _index):
        epoch, index = divmod(self.updates, len(self))
        batch = self.batches.with_epoch(epoch, self.batches.view_seed)[index]
        count = len(batch["img"])
        if self.source:
            rows, root = self.source
            negative = [detection_record_batch(rows[(self.seen + j) % len(rows)], root,
                                               self.batches.image_size)["img"]
                        for j in range(count)]
            batch["auxiliary_target"] = torch.ones(count)
            batch["aux_background"] = torch.cat(negative)
        self.updates += 1
        self.seen += count
        return self.runtime.batch(batch)


def build_models(bundle, device):
    template = detector(bundle)
    trainable(template)
    return [copy.deepcopy(template).to(device) for _ in CLIENTS]


def transfer_seconds(payload):
    """Time an in-machine transfer for the single-host cost model."""
    sender, receiver = socket.socketpair()
    with sender, receiver:
        sender.settimeout(30)
        receiver.settimeout(30)
        thread = Thread(target=sender.sendall, args=(payload,), daemon=True)
        start = time.perf_counter()
        thread.start()
        remaining = len(payload)
        while remaining:
            data = receiver.recv(min(1024 * 1024, remaining))
            if not data:
                raise RuntimeError("Incomplete local calibration transfer")
            remaining -= len(data)
        thread.join(timeout=30)
        if thread.is_alive():
            raise RuntimeError("Calibration transfer timed out")
        return max(time.perf_counter() - start, 1e-9)


def calibrate(models, datasets, runtime, opt):
    """Estimate costs on separate model copies using first-stage D batches."""
    task = DetectorTask()
    costs, sizes, losses = [], [], []
    for index, stage in enumerate(datasets):
        stream = Stream(stage.D, runtime)
        batches = Batches("D", stream)
        with torch.no_grad():
            features = task.features(models[index], stream[0]["img"]).cpu()
        mapping = AnchorMapping(features.shape[1], opt["anchor_dimension"], 16, opt["seed"])
        query = mapping(features)
        probe = SimpleNamespace(models=models, prototypes=models, task=task,
                                caches=[{} for _ in models], feature_dimension=features.shape[1],
                                anchor_dimension=opt["anchor_dimension"], next_id=index,
                                prototype_capacity=opt["prototype_capacity"], prototype_distance=0.25,
                                lr=opt["learning_rate"], weight_decay=1e-4, anchor_weight=opt["anchor_weight"])
        module = DeModCL._new(probe, index)
        times = []
        for key in ("local_steps", "finetune_steps"):
            runtime.synchronize()
            start = time.perf_counter()
            loss, history = DeModCL._adapt(probe, module, batches, query, len(stream))
            runtime.synchronize()
            times.append((time.perf_counter() - start) * opt[key] / len(stream))
            if len(history) != len(stream) or not math.isfinite(loss):
                raise ValueError("Incomplete D-only calibration")
            losses.append(loss)
        module.trace.update(DeModCL._features(probe, module.model, batches))
        packet = module.packet()
        sizes.append(len(packet))
        DeModCL._publish(probe, index, module, None, time.time())
        buffer = io.BytesIO()
        torch.save(probe.caches[(index + 1) % len(models)][(index, module.module_id)], buffer)
        metadata = buffer.getvalue()
        elapsed = statistics.median(transfer_seconds(packet) for _ in range(3))
        costs.append(dict(local_seconds=times[0], finetune_seconds=times[1],
                          metadata_seconds=statistics.median(transfer_seconds(metadata) for _ in range(3)),
                          bandwidth_bytes_per_second=len(packet) / elapsed))
    return dict(costs=costs, maximum_task_seconds=2 * max(c["local_seconds"] + c["metadata_seconds"]
                                                        for c in costs),
                storage_bytes=8 * max(sizes), maximum_loss=1.5 * max(losses))


def schedule(name, options, budget, stage, example=False):
    if name == "DeModCL":
        options.update(local_steps=budget, finetune_steps=budget)
        return 1
    if name == "DCFCL" and example:
        options["local_steps"] = min(options["local_steps"], budget)
    preparation = options["pretrain_steps"] if name == "DPFL" and stage == 1 else 0
    rounds, tail = divmod(budget - preparation, options["local_steps"])
    if rounds < 1 or tail:
        raise ValueError(f"Cannot divide the {name} epoch budget into complete rounds")
    return rounds


def evaluation_state(policy, name):
    if name in ("DPFL", "DCFCL"):
        return {"models": [snapshot(m) for m in policy.models]}
    state = policy.state_dict()
    if name == "DeModCL":
        state["caches"] = [{} for _ in CLIENTS]
    if name == "pFedDIL":
        for local in state["portfolios"]:
            local["references"] = []
    return state


def restore_policy(bundle, saved, device):
    name = saved["context"]["method"]
    models = build_models(bundle, device)
    policy = create(name, models, **saved["options"])
    if name in ("DPFL", "DCFCL"):
        for model, state in zip(models, saved["state"]["models"], strict=True):
            model.load_state_dict(state, strict=True)
    else:
        policy.load_state_dict(saved["state"])
    return policy


def predict(policy, method, index, images):
    if method in ("DeModCL", "pFedDIL"):
        return policy.predict(index, images)
    model = policy.models[index]
    return DetectorTask.predictions_from_dense(model, DetectorTask.dense(model, images))


class BaselineLoop:
    def __init__(self, bundle, recipe, cfg, source, target):
        self.name = recipe["name"]
        self.options = dict(recipe["options"])
        self.runtime = RuntimeSpec(**cfg["runtime"])
        self.cfg, self.source, self.target = cfg, source, target
        if self.name in ("DPFL", "DeModCL"):
            self.options["seed"] = cfg["seed"]
        self.models = build_models(bundle, self.runtime.device)
        self.policy = None

    def run(self, stage, datasets, folder, info):
        train = [Batches("D", Stream(data.D, self.runtime, self.source)) for data in datasets]
        selection = [Batches("V", Stream(data.V, self.runtime)) for data in datasets]
        lengths = {len(t.values) for t in train}
        if len(lengths) != 1:
            raise ValueError("Matched rounds require the same batch count across clients")
        steps = lengths.pop() * info["epochs"]
        rounds = schedule(self.name, self.options, steps, stage, info["example"])
        if self.policy is None:
            if self.name == "DeModCL":
                device = torch.device(self.runtime.device)
                with torch.random.fork_rng(devices=[device.index or 0] if device.type == "cuda" else []):
                    costs = calibrate(self.models, datasets, self.runtime, self.options)
                self.options.update(costs)
                save(self.target / "calibration.json", costs)
            self.policy = create(self.name, self.models, **self.options)
        policy = self.policy
        if self.name == "DPFL" and stage == 1:
            policy.prepare(train, selection)
        elif self.name == "DCFCL":
            policy.enter_stage(stage)
        elif self.name == "pFedDIL":
            policy.begin_stage(train)
        for iteration in range(rounds):
            result = policy.round(train, selection)
            if self.name == "DeModCL":
                outcomes = [row["status"] for row in result["clients"]]
                if len(outcomes) != len(CLIENTS) or any(r != "valid" for r in outcomes):
                    raise RuntimeError(f"DeModCL has incomplete client updates: {outcomes}")
            if (iteration + 1) % 100 == 0:
                print(f"{self.name} stage {stage} | round {iteration + 1}/{rounds}", flush=True)
        visits = [t.values.seen for t in train]
        if (any(t.values.updates != steps for t in train)
                or visits != [len(data.D.records) * info["epochs"] for data in datasets]):
            raise RuntimeError("The baseline did not cover the specified fitting budget")
        save(folder / "budget.json", dict(rounds=rounds, updates_per_client=steps, visits=visits,
                                          method=self.name, options=self.options))
        path = folder / "clients.pt"
        torch.save(dict(context=dict(**info, stage=stage), options=self.options,
                        state=evaluation_state(policy, self.name)), path)
        print(f"{self.name} stage {stage} | {rounds} rounds | {steps} updates per client", flush=True)
        return [path]
