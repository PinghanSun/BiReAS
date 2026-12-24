"""Development policies. No old images, release scores or report scores are inputs."""
import math
from statistics import median


class OnlineScale:
    """Bounded prequential least squares by action kind, with a zero prior."""
    def __init__(self):
        self.rows = {}
        self.endpoints = {}
        self.effects = {}

    def predict(self, kind, raw, parent, add, remove):
        count, xy, xx, peak = self.rows.get(kind, (0, 0., 1e-4, 0.))
        scale = min(1., max(0., xy / xx))
        ridge = max(-peak, min(peak, raw * scale))
        if kind in ("add", "remove", "replace"):
            # Reciprocal edits use only previous single-package interventions.
            def effect(key):
                values = self.effects.get(key)
                return median(values) if values else 0.
            delta = effect(add) - effect(remove)
        else:
            values = self.endpoints.get(kind)
            delta = median(values) - parent if values else 0.
        # Prior weight 0.4 on zero to damp noisy validation improvements.
        return 0.4 * delta + 0.2 * ridge, count, scale

    def observe(self, kind, raw, gain, parent, add, remove):
        if not math.isfinite(raw) or not math.isfinite(gain):
            raise ValueError("Non-finite gain")
        if kind == "add" and add:
            self.effects.setdefault(add, []).append(gain)
        elif kind == "remove" and remove:
            self.effects.setdefault(remove, []).append(-gain)
        elif kind not in ("replace", "add", "remove"):
            self.endpoints.setdefault(kind, []).append(parent + gain)
        n, xy, xx, peak = self.rows.get(kind, (0, 0., 1e-4, 0.))
        self.rows[kind] = n + 1, xy + raw * gain, xx + raw * raw, max(peak, abs(gain))


def block_epochs(epochs, total, remaining, attempt, cap):
    # Revert to normal blocks when remaining attempts become scarce.
    if remaining * 5 > total * 3 and (cap - attempt) * epochs >= 2 * remaining:
        return max(1, epochs // 2)
    return epochs


def fog_policy(enabled, domain, seen_clear, half_lr=False):
    """Keep the learning-rate and post-clear switching interventions independent."""
    if domain not in ('0.005', '0.01', '0.02'):
        return 1., 0.
    return (0.5 if half_lr else 1.), (0.0025 if enabled and seen_clear else 0.)
