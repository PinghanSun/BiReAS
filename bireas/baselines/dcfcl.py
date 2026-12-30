"""DCFCL for object detection, following Eqs. 4–12 and the MBA and DCE procedures."""

from __future__ import annotations
import copy
from itertools import combinations
import math

import torch
from torch.nn import functional as F

from ..baseline_algorithms import average_states
from .common import (
    DetectorTask,
    evaluating,
    fit,
    independent_models,
    native_loss,
    parameter_vector,
    restore_models,
    snapshot,
)


def coalitions(clients):
    clients = tuple(sorted(clients))
    return [
        tuple(group)
        for size in range(1, len(clients) + 1)
        for group in combinations(clients, size)
    ]


def canonical_partition(partition):
    return tuple(sorted(tuple(sorted(group)) for group in partition if group))


def benefit_table(gradients, parameters, sample_weights, similarity_weight):
    n = len(gradients)
    if (
        not n
        or n != len(parameters)
        or len(sample_weights) != n
        or similarity_weight < 0
    ):
        raise ValueError(
            "Matched client vectors and nonnegative model-similarity coefficient required"
        )
    if any(not math.isfinite(w) or w <= 0 for w in sample_weights):
        raise ValueError("Positive finite sample weights required")

    def cosine(a, b):
        return float(
            F.cosine_similarity(
                a.reshape(1, -1).double(), b.reshape(1, -1).double(), dim=1
            )
        )

    # Coalitions with the same ordered peers share a pair of FP64 vectors.
    # Free the pair after the last client that can reuse it.
    reuse = {}
    table = {}
    for group in coalitions(range(n)):
        utility = {}
        for owner in group:
            peers = [j for j in group if j != owner]
            if not peers:
                utility[owner] = 0.0
                continue
            key = tuple(peers)
            if key in reuse:
                g, p = reuse[key]
            else:
                total = sum(sample_weights[j] for j in peers)
                g = sum(
                    (gradients[j].double() * sample_weights[j] / total for j in peers),
                    torch.zeros_like(gradients[0], dtype=torch.float64),
                )
                p = sum(
                    (parameters[j].double() * sample_weights[j] / total for j in peers),
                    torch.zeros_like(parameters[0], dtype=torch.float64),
                )
                if n == 4 and len(key) < 3 and gradients[0].device.type == 'cpu':
                    reuse[key] = (g, p)
            if all(j in key for j in range(owner+1, n)):
                reuse.pop(key, None)
            utility[owner] = cosine(g, gradients[owner]) + similarity_weight * cosine(
                p, parameters[owner]
            )
        if any(not math.isfinite(value) for value in utility.values()):
            raise ValueError("Nonfinite coalition benefit")
        table[group] = utility
    return table


def current_utilities(partition, table):
    return {
        client: table[tuple(group)][client] for group in partition for client in group
    }


def blocks(group, partition, table, tolerance=1e-12):
    old = current_utilities(partition, table)
    gains = [table[tuple(group)][i] - old[i] for i in group]
    return all(gain >= -tolerance for gain in gains) and any(
        gain > tolerance for gain in gains
    )


def form_coalition(partition, group):
    members = set(group)
    return canonical_partition(
        [group] + [tuple(i for i in old if i not in members) for old in partition]
    )


def merge_blocking(initial, table):
    """MBA coalition traversal and stable-coalition count pruning (Algorithm 1)."""
    partition = canonical_partition(initial)
    clients = {i for group in partition for i in group}
    if sum(map(len, partition)) != len(clients):
        raise ValueError("Coalition partition contains duplicate clients")
    if set(table) != set(coalitions(clients)):
        raise ValueError("Complete coalition benefit table required")
    frozen, trace = [], []
    while partition:
        counts = {}
        active = {i for group in partition for i in group}
        candidates = coalitions(active)
        for group in candidates:
            if blocks(group, partition, table):
                partition = form_coalition(partition, group)
                trace.append({"blocking": list(group), "partition": partition})
                counts = {
                    key: count for key, count in counts.items() if key in partition
                }
                for item in partition:
                    counts[item] = counts.get(item, 0) + 1
        if not counts:
            frozen.extend(partition)
            partition = ()
        else:
            stable = min(counts, key=lambda key: (-counts[key], key))
            frozen.append(stable)
            partition = tuple(group for group in partition if group != stable)
    result = canonical_partition(frozen)
    unresolved = [
        group for group in coalitions(clients) if blocks(group, result, table)
    ]

    trace.append(
        {
            "equilibrium_verified": not unresolved,
            "remaining_blocking_coalitions": unresolved,
        }
    )
    return result, trace


def dynamic_evolution(previous, table):
    """DCE starts from the prior coalition partition, retaining its warm start."""
    return merge_blocking(previous, table)


class DCFCL:
    method = "DCFCL"

    def __init__(
        self,
        models,
        *,
        learning_rate,
        local_steps,
        distillation_weight,
        temperature,
        model_similarity_weight,
        sample_weights=None,
        loss_fn=native_loss,
        task=None,
    ):
        independent_models(models)
        if temperature <= 0 or distillation_weight < 0:
            raise ValueError(
                "Positive temperature and nonnegative distillation coefficient required"
            )
        self.models, self.loss_fn, self.task = models, loss_fn, task or DetectorTask()
        self.lr, self.steps = learning_rate, local_steps
        self.kd, self.temperature, self.epsilon = (
            distillation_weight,
            temperature,
            model_similarity_weight,
        )
        self.weights = (
            [1.0] * len(models) if sample_weights is None else list(sample_weights)
        )
        self.partition = canonical_partition([(i,) for i in range(len(models))])
        self.round_index = 0
        self.stage = 0
        self.teachers = []
        self.optimizers = []
        for model in self.models:
            params = [p for p in model.parameters() if p.requires_grad]
            self.optimizers.append(torch.optim.Adam(params, lr=self.lr, betas=(0.9, 0.999), weight_decay=1e-5))

    def enter_stage(self, stage):
        if stage != self.stage + 1:
            raise ValueError("DCFCL stage order")
        self.teachers = []
        if stage > 1 and self.kd:
            self.teachers = [copy.deepcopy(m).eval().requires_grad_(False) for m in self.models]
        self.stage = stage

    def _class_logits(self, model, images):
        output = model(images)
        raw = output[1] if not model.training else output
        raw = raw["one2many"] if "one2many" in raw else raw
        return raw["scores"]

    def round(self, fit_data, select_data=None, available=None):
        if not self.stage:
            raise ValueError("Missing DCFCL stage boundary")
        gradients = []
        reports = []
        for model, data, opt in zip(self.models, fit_data, self.optimizers, strict=True):
            teacher = self.teachers[len(reports)] if self.teachers else None

            def objective(student, batch):
                if self.loss_fn is native_loss:
                    output = student(batch["img"])
                    supervised = native_loss(student, batch, output)
                    raw = output["one2many"] if "one2many" in output else output
                    logits = raw["scores"] / self.temperature
                else:
                    supervised = self.loss_fn(student, batch)
                    logits = (
                        self._class_logits(student, batch["img"]) / self.temperature
                    )
                with torch.no_grad():
                    target = (
                        self._class_logits(teacher, batch["img"]) / self.temperature
                    ).softmax(dim=1)
                return (
                    supervised
                    + self.kd * -(target * logits.log_softmax(dim=1)).sum(1).mean()
                )

            result = fit(
                model,
                data,
                self.steps,
                self.lr,
                loss_fn=objective if teacher is not None else self.loss_fn, optimizer=opt,
                capture_final_delta=True,
            )
            reports.append(result["losses"])
            gradients.append(result["final_delta"])
        parameters = [parameter_vector(model) for model in self.models]

        # Each coalition compares the last optimizer update of each client.
        table = benefit_table(gradients, parameters, self.weights, self.epsilon)
        if available is not None:
            for group, utility in table.items():
                if any(
                    i != j and not (available[i][j] and available[j][i])
                    for i in group
                    for j in group
                ):
                    for i in group:
                        utility[i] = -1e100
        partition, trace = dynamic_evolution(self.partition, table)
        states = [snapshot(model) for model in self.models]
        updates = [None] * len(states)
        for group in partition:
            for owner in group:
                updates[owner] = average_states(
                    [states[i] for i in group],
                    [self.weights[i] for i in group],
                    group.index(owner),
                )
        restore_models(self.models, updates)
        self.partition = partition
        self.round_index += 1
        return {
            "round": self.round_index,
            "teacher_stage": self.stage-1 if self.teachers else None,
            "delta_scope": "last_local_update",
            "partition": partition,
            "transitions": trace,
            "blocking_equilibrium_verified": trace[-1]["equilibrium_verified"],
            "local_losses": reports,
            "selection_E": 0,
        }

    def state_dict(self):
        return {
            "method": self.method,
            "stage": self.stage,
            "teachers": [snapshot(m) for m in self.teachers],
            "optimizer_class": type(self.optimizers[0]).__name__,
            "optimizer_states": [copy.deepcopy(o.state_dict()) for o in self.optimizers],
            "models": [snapshot(m) for m in self.models],
            "partition": self.partition,
            "round_index": self.round_index,
        }

    def load_state_dict(self, state):
        if state["method"] != self.method:
            raise ValueError("Wrong coalition algorithm checkpoint")
        if state.get("optimizer_class") != type(self.optimizers[0]).__name__ or len(state.get("optimizer_states", ())) != len(self.models):
            raise ValueError("incompatible optimizer checkpoint")
        for opt, saved in zip(self.optimizers, state["optimizer_states"], strict=True):
            for live, group in zip(opt.param_groups, saved["param_groups"], strict=True):
                if any(live.get(k) != group.get(k) for k in ("lr", "weight_decay", "momentum", "betas")):
                    raise ValueError("optimizer settings differ from candidate protocol")
        index = state.get("stage")
        if type(index) is not int or index < 0 or len(state.get("teachers",())) != (len(self.models) if index > 1 and self.kd else 0):
            raise ValueError("Invalid DCFCL teacher checkpoint")
        self.stage = index
        self.teachers = []
        for m,saved in zip(self.models,state["teachers"]):
            teacher = copy.deepcopy(m).eval().requires_grad_(False)
            teacher.load_state_dict(saved)
            self.teachers.append(teacher)
        restore_models(self.models, state["models"])
        for opt, saved in zip(self.optimizers, state["optimizer_states"], strict=True):
            opt.load_state_dict(saved)
        self.partition, self.round_index = (
            canonical_partition(state["partition"]),
            state["round_index"],
        )
