"""Input checks and optional hardware cost measurements for BiReAS runs."""
from dataclasses import asdict
import math

from .config import validate_config
from .experiment_io import BASELINES, ROOT, digest, file_hash
from .metering import CostProfile
from .runtime import MemoryGuard, RuntimeSpec


def code_hash():
    """Record the sources used for a run. Jetson workers also compare this value."""
    files = [*ROOT.glob("*.py"), *(ROOT / "bireas").rglob("*.py")]
    return digest({p.relative_to(ROOT).as_posix(): file_hash(p) for p in files})


def check_schedule(cfg, doc, stages):
    """Keep shorter local runs and custom partitions distinct from the paper splits."""
    spec = cfg["protocol"]
    partition = doc["partition"]
    if (doc["dataset"] != cfg["randomization"]["dataset"] or not isinstance(partition, str)
            or type(doc["seed"]) is not int or not 0 <= doc["seed"] < 2**32):
        raise ValueError("Expected a matching dataset, a named partition and a 32-bit seed")
    if type(stages) is not int or not 1 <= stages <= spec["stages"]:
        raise ValueError("Stage count is outside the dataset schedule")
    if type(doc["example"]) is not bool or doc["example"] != (partition == "example"):
        raise ValueError("Inconsistent example and partition flags")
    if doc["dataset"] == "BDD100K":
        if stages != 8 or partition != "bdd100k-v1" or doc["seed"] not in spec["seeds"]:
            raise ValueError("Expected eight BDD100K revisits on a supported seed")
    elif partition == "frozen":
        if doc["seed"] not in range(1001, 1006) or doc["seed"] not in spec["seeds"]:
            raise ValueError("Unknown frozen split seed")
    elif partition not in ("example", "uniform"):
        if not partition.startswith("dirichlet-"):
            raise ValueError("Unrecognized data partition")
        alpha = float(partition.removeprefix("dirichlet-"))
        if not math.isfinite(alpha) or alpha <= 0:
            raise ValueError("Dirichlet concentration must be finite and positive")
    if partition in ("frozen", "bdd100k-v1") and partition not in spec["partitions"]:
        raise ValueError("Split is outside the detector protocol")


def _check_costs(row, *, component=False):
    if not isinstance(row, dict):
        raise ValueError("Each cost measurement must be an object")
    for field in ("evaluation_W", "evaluation_F", "fit_step_W", "fit_step_F", "peak_additional_bytes"):
        x = row.get(field)
        if (type(x) not in (float, int) or not math.isfinite(x) or x < 0
                or (not component and field.startswith("evaluation") and x == 0)):
            raise ValueError(f"Invalid calibration field: {field}")


def load_costs(path, cfg, bundle, method):
    """Only search runs that supply measurements use the strict cost meter."""
    if path is None:
        return None
    if method in BASELINES:
        raise ValueError("Detector baselines use their own update accounting")
    if cfg["purpose"] == "EXAMPLE":
        raise ValueError("Cost profiles apply to research data")
    rt = RuntimeSpec(**cfg["runtime"])
    rt.validate()
    profile = CostProfile(path, rt.identity(), strict=True)
    data = profile.data
    if (data.get("base_sha256") != bundle["specs"][0]["base"]
            or digest(data.get("port_interfaces")) != digest(bundle["specs"])):
        raise ValueError("Calibration differs from the source detector or its six ports")
    if (not isinstance(data.get("models"), dict) or not data["models"]
            or not isinstance(data.get("execution"), str) or not data["execution"]
            or data.get("unknown_operators") != {}
            or data.get("overrides") != cfg["meter"]["overrides"]
            or data.get("counting_convention") != cfg["flop_meter"]
            or data.get("admission_safety") != cfg["calibration"]["admission_safety"]):
        raise ValueError("Calibration arithmetic or operator coverage differs from this configuration")
    for row in data["models"].values():
        _check_costs(row)
    components = data.get("component_model")
    if components is not None:
        for group in ("base", "branches"):
            if not isinstance(components, dict) or not isinstance(components.get(group), dict):
                raise ValueError("Component costs require base and branch tables")
            for row in components[group].values():
                _check_costs(row, component=True)
    estimates = dict(cfg["estimates"])
    fields = ("feedback_W", "search_close_W")
    if any(key in data for key in fields):
        for key in fields:
            value = data.get(key)
            if type(value) not in (float, int) or not math.isfinite(value) or value <= 0:
                raise ValueError(f"Expected positive measured seconds for {key}")
            estimates[key] = value
    effective = dict(cfg, estimates=estimates, cost_profile=file_hash(profile.path),
                     meter=dict(cfg["meter"], strict=True))
    cfg.update(validate_config(effective))
    return profile


def attach(backend, cfg, profile):
    if profile is not None:
        data = profile.data
        if (data["base_sha256"] != backend.identity or data["execution"] != backend.execution
                or digest(data["port_interfaces"]) != digest([asdict(p) for p in backend.specs])):
            raise ValueError("Calibration differs from the detector, ports or execution mode")
        backend.cost_profile = profile
    elif cfg["meter"]["strict"]:
        raise ValueError("Missing hardware cost measurements")
    memory = cfg["working_memory"]
    cuda = memory["cuda_bytes"] if cfg["runtime"]["device"] != "cpu" else None
    backend.memory_guard = MemoryGuard(memory["process_bytes"], memory["minimum_free_bytes"], cuda)
