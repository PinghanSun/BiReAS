"""Reconstruct the fixed fitting views of the four-stage detector protocol."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .experiment_io import DOMAINS, digest

POLICY = "formal_four_v1"
CYCLE = ("original", "geometric", "photometric", "degradation")

# The annotation hash helps seed each transform. Fog views keep the archived
# fog annotation hash even when their boxes come from the clear image.
_ANNOTATIONS = {
    "ACDC": "33be9416b6c4c66d55fe61ee0d3dd1e2ecf06fc82db38480aa377e5341c24487",
    "clear": "cbfa029bcaeccca6832e5b1900eb23be88f8d4a1faf311c30a646183accc32ba",
    "foggy": "8902783401423eca0e9a120d11719824bd86df6583e06de74c08fd795efc0219",
}


@dataclass(frozen=True)
class Parameters:
    seed: int
    geometry: str
    factors: tuple
    mode: str
    sigma: float


def parameters(record):
    if record.get("role") != "D":
        raise ValueError("Training variations are restricted to D")
    if "view_origin" in record:
        domain = record["domain"]
        if domain in DOMAINS["ACDC"]:
            source = "ACDC"
        elif domain in DOMAINS["ControlledFog"]:
            source = "clear" if domain == "clear" else "foggy"
        else:
            raise ValueError("Unknown domain in a frozen sample")
        annotation_id = _ANNOTATIONS[source]
    else:
        annotation_id = "custom-or-example"
    key = digest([record["image_sha256"], annotation_id,
                  record["boxes"], record.get("evaluation_annotations")])
    return _sample(key)


@lru_cache(maxsize=16384)
def _sample(key):
    seed = int(digest([1219, key])[:16], 16)
    rng = np.random.Generator(np.random.PCG64(seed))
    angle = int(rng.choice([-5, 5]))
    geometry = "rotate_plus5" if angle == 5 else "rotate_minus5"
    if rng.random() < 0.5:
        geometry += "_then_hflip"
    factors = (float(rng.uniform(0.8, 1.2)), float(rng.uniform(0.8, 1.2)),
               float(rng.uniform(0.9, 1.1)))
    if rng.random() < 0.5:
        mode, sigma = "blur_sigma_px", float(rng.uniform(0.3, 1.0))
    else:
        mode, sigma = "noise_sigma", float(rng.uniform(0.005, 0.02))
    return Parameters(seed, geometry, factors, mode, sigma)


def _blur(x, sigma):
    radius = int(np.ceil(3 * sigma))
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    weights = np.exp(-0.5 * (offsets / sigma) ** 2)
    weights = (weights / weights.sum()).astype(np.float32)
    result = x
    for axis in (2, 1):
        pads = [(0, 0)] * 3
        pads[axis] = (radius, radius)
        padded = np.pad(result, pads, mode="reflect")
        result = np.zeros_like(x)
        for i, weight in enumerate(weights):
            section = [slice(None)] * 3
            section[axis] = slice(i, i + result.shape[axis])
            result += padded[tuple(section)] * weight
    return result


def appearance(rgb, view, params):
    """Transform unpadded, resized float32 CHW data without changing box geometry."""
    x = np.ascontiguousarray(rgb, dtype=np.float32)
    if x.ndim != 3 or x.shape[0] != 3:
        raise ValueError("Expected a channel-first RGB image")
    if view == "photometric":
        brightness, contrast, saturation = map(np.float32, params.factors)
        lum = x[0] * np.float32(0.299) + x[1] * np.float32(0.587) + x[2] * np.float32(0.114)
        mean = lum.mean(dtype=np.float32)
        y = (((x - lum) * saturation + lum - mean) * contrast + mean) * brightness
    elif view == "degradation" and params.mode == "noise_sigma":
        rng = np.random.Generator(np.random.PCG64(params.seed ^ 0xCAFE))
        y = x + rng.standard_normal(x.shape, dtype=np.float32) * np.float32(params.sigma)
    elif view == "degradation" and params.mode == "blur_sigma_px":
        y = _blur(x, params.sigma)
    else:
        raise ValueError("Unknown variation or degradation mode")
    return np.clip(y, 0, 1).astype(np.float32, copy=False)
