from __future__ import annotations

import copy

import math

from dataclasses import dataclass

from typing import Callable

import torch


def _finite(value, name):
    if not math.isfinite(float(value)):
        raise ValueError(name + " must be finite")
    return float(value)


def _compatible(states):
    if not states:
        raise ValueError("At least one model is required")
    first = states[0]
    for state in states:
        if state.keys() != first.keys():
            raise ValueError("Model parameter names differ")
        for key in first:
            if (
                state[key].shape != first[key].shape
                or state[key].dtype != first[key].dtype
            ):
                raise ValueError("Model parameter shape/dtype differs: " + key)
            if not torch.isfinite(state[key]).all():
                raise ValueError("Nonfinite model tensor: " + key)


def average_states(states, weights=None, buffer_reference=0):
    """Average floating tensors; retain local integer counters explicitly."""
    _compatible(states)
    if not 0 <= buffer_reference < len(states):
        raise ValueError("Invalid local buffer reference")
    weights = [1.0] * len(states) if weights is None else list(weights)
    if (
        len(weights) != len(states)
        or any(_finite(w, "Weight") < 0 for w in weights)
        or sum(weights) <= 0
    ):
        raise ValueError("Nonnegative weights with a positive sum are required")
    total = sum(weights)
    result = {}
    for name, first in states[0].items():
        if not (first.is_floating_point() or first.is_complex()):
            result[name] = states[buffer_reference][name].detach().clone()
        else:
            result[name] = torch.zeros_like(first)
            for weight, state in zip(weights, states):
                result[name].add_(state[name].to(first.device), alpha=weight / total)
    return result


@dataclass(frozen=True)
class Selection:
    clients: tuple[int, ...]
    oracle_calls: tuple[tuple[tuple[int, ...], float], ...]


def dpfl_select(
    owner, available, cardinality, oracle: Callable, *, variant="rgl", rng=None
):
    """DPFL subset oracle with owner retention and an explicit size bound."""
    available = list(available)
    if len(set(available)) != len(available) or owner not in available:
        raise ValueError("Unique available client IDs including the owner required")
    if type(cardinality) is not int or not 1 <= cardinality <= len(available):
        raise ValueError(
            "Cardinality includes the owner and must fit the available set"
        )
    if variant not in ("rgl", "non_monotone_greedy") or (
        variant == "rgl" and rng is None
    ):
        raise ValueError("Declare the DPFL selection variant and seeded RNG")
    calls = []

    def evaluate(group):
        group = tuple(group)
        value = _finite(oracle(group), "Subset reward")
        calls.append((group, value))
        return value

    lower = [owner]
    if cardinality == 1:
        return Selection(tuple(lower), tuple(calls))
    others = [i for i in available if i != owner]
    if variant == "non_monotone_greedy":
        while len(lower) < cardinality and others:
            base = evaluate(lower)
            gains = [(evaluate(lower + [i]) - base, i) for i in others]
            gain, candidate = max(gains, key=lambda value: (value[0], -value[1]))
            if gain < 0:
                break
            lower.append(candidate)
            others.remove(candidate)
    else:
        rng.shuffle(others)
        upper = [owner] + others
        low_reward, high_reward = evaluate(lower), evaluate(upper)
        for candidate in others:
            plus = evaluate(lower + [candidate])
            removed = [i for i in upper if i != candidate]
            minus = evaluate(removed)
            add_gain, remove_gain = (
                max(plus - low_reward, 0),
                max(minus - high_reward, 0),
            )
            probability = (
                add_gain / (add_gain + remove_gain)
                if add_gain + remove_gain > 0
                else 1.0
            )
            if rng.random() < probability:
                lower.append(candidate)
                low_reward = plus
            else:
                upper = removed
                high_reward = minus
            if len(lower) == cardinality:
                break
    return Selection(tuple(lower), tuple(calls))
