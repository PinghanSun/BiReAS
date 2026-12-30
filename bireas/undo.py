"""Reverse a direct Add using only completed actions in this client stage."""
from math import isfinite


class Undo:
    def __init__(self):
        self._adds: dict[str, tuple[str, float]] = {}

    def correct(self, parent, kind, remove, original):
        if kind != "remove" or not remove:
            return original, False
        hit = self._adds.get(parent)
        if hit is None or hit[0] != remove:
            return original, False
        # Remaining peers may have changed their logits during fitting.
        return -hit[1], True

    def observe(self, child, kind, add, gain):
        if not child or not isfinite(gain):
            raise ValueError("A finished state and finite gain are required")
        if kind == "add" and add:
            self._adds[child] = (add, gain)
        else:
            self._adds.pop(child, None)
