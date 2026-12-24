"""Filter noisy prediction means using only outcomes known before a decision."""

from dataclasses import dataclass


@dataclass
class GainGuard:
    count: int = 0
    absolute_error: float = 0.0
    zero_error: float = 0.0

    def enabled(self):
        return self.count >= 4 and self.absolute_error < self.zero_error

    def observe(self, prediction, target):
        self.absolute_error += abs(prediction - target)
        self.zero_error += abs(target)
        self.count += 1

    def snapshot(self):
        return dict(
            count=self.count,
            absolute_error=self.absolute_error,
            zero_error=self.zero_error,
            enabled=self.enabled(),
        )

 
class ParentMedian:
    """Per-stage median of prior completed gains with the same parent and edit."""
    def __init__(self):
        self.history = {}

    def predict(self, parent, kind):
        values = self.history.get((parent, kind), ())
        n = len(values)
        if not n:
            return 0.0, 0
        if n % 2:
            return values[n // 2], n
        return (values[n // 2 - 1] + values[n // 2]) * 0.5, n

    def observe(self, parent, kind, gain, status):
        import bisect
        import math
        if status != "complete":
            return
        if not math.isfinite(gain):
            raise ValueError("Invalid gain")
        bisect.insort(self.history.setdefault((parent, kind), []), gain)
