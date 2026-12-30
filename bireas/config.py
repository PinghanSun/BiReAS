"""Configuration loading and validation."""

from copy import deepcopy
import json
import math
from pathlib import Path
from .ablations import DIRECTIONS
from .actions import NATIVE_PROPOSALS
from .controller import make_encoder
from .resources import Cost

METHODS = (
    "local",
    "local_nas_hpo",
    "fixed_collaboration",
    "serial",
    "round_robin",
    "bireas",
)
DEV_ONLY = ("logit_reset", "no_gap", "guarded_gain", "parent_median")
ABLATIONS = (
    "none",
    "nas_only",
    "hpo_only",
    "no_handoff",
    *DIRECTIONS,
    "no_refine",
    "discrete",
    "no_gain",
)


def merge_dict(base, overrides):
    value = deepcopy(base)
    for key, item in overrides.items():
        value[key] = (
            merge_dict(value[key], item)
            if isinstance(item, dict) and isinstance(value.get(key), dict)
            else item
        )
    return value


def _read_config(path, parents=()):
    path = Path(path).resolve()
    if path in parents:
        raise ValueError("Configuration inheritance cycle")
    d = json.loads(path.read_text(encoding="utf-8"))
    if "extends" in d:
        parent = path.parent / d.pop("extends")
        d = merge_dict(_read_config(parent, (*parents, path)), d)
    return d


def load_config(path, overrides=None):
    d = merge_dict(_read_config(path), overrides or {})
    return validate_config(d)


def validate_config(d):
    """Validate the effective configuration, including job-level overrides."""
    if d["method"] not in METHODS or d["ablation"] not in ABLATIONS + DEV_ONLY:
        raise ValueError("Unknown matched method/intervention")
    purpose = d.get("purpose")
    if purpose not in ("STANDARD", "EXAMPLE", "DEVELOPMENT"):
        raise ValueError("Unknown run type")
    if d["ablation"] in DEV_ONLY and (d["method"] != "bireas" or purpose != "DEVELOPMENT"):
        raise ValueError("This intervention requires a BiReAS development run")
    direction = DIRECTIONS.get(d["ablation"])
    if direction and d["method"] != "bireas":
        raise ValueError("Directional handoff ablations require the BiReAS method")
    if d.get("handoff") != (direction.transition() if direction else None):
        raise ValueError("Handoff direction differs from the selected ablation")
    protocol = d.get("protocol")
    dataset = d["randomization"]["dataset"]
    bdd = dataset == "BDD100K"
    jetson = d.get("jetson")
    stages = 8 if bdd else 4
    if direction and (jetson or stages != 4):
        raise ValueError("Directional handoffs require a four-stage detector protocol")
    seeds = list(range(1001, 1009 if bdd or jetson else 1006))
    required = "bdd100k-v1" if bdd else "frozen"
    if (not isinstance(protocol, dict) or dataset not in ("ACDC", "ControlledFog", "BDD100K")
            or type(protocol.get("stages")) is not int or protocol["stages"] != stages
            or protocol.get("image_size") != (640 if jetson else 1280)
            or protocol.get("seeds") != seeds or not isinstance(protocol.get("partitions"), list)
            or required not in protocol["partitions"]):
        raise ValueError("Dataset schedule differs from the benchmark configuration")
    if d.get("proposal_protocol") != NATIVE_PROPOSALS or d.get("fitting", {}).get("unit") != "epochs":
        raise ValueError("Detector training uses the native epoch schedule")
    if d.get("flop_meter") != "scalar_ops_mac2_v1" or type(d["meter"]["strict"]) is not bool:
        raise ValueError("Invalid computation accounting settings")
    if d["meter"]["strict"] and not d.get("cost_profile"):
        raise ValueError("Strict cost accounting needs measured hardware costs")
    if d.get("deployment", {}).get("mode") != ("jetson_live" if jetson else "local_audit"):
        raise ValueError("Deployment mode differs from the selected device")
    limits = {
        "device_limits": {"deployed_tensor_bytes", "peak_process_ram_bytes"},
        "storage": {"cache_bytes", "checkpoint_bytes", "transient_bytes"},
        "working_memory": {"process_bytes", "minimum_free_bytes"},
    }
    if d["runtime"]["device"] != "cpu":
        limits["device_limits"].add("cuda_peak_allocated_bytes")
        limits["working_memory"].add("cuda_bytes")
    for group, fields in limits.items():
        if not isinstance(d.get(group), dict) or not fields <= d[group].keys():
            raise ValueError(f"Missing {group} limits")
        for field, value in d[group].items():
            lower = 0 if field == "minimum_free_bytes" else 1
            if type(value) is not int or value < lower:
                raise ValueError(f"Invalid {group} limit for {field}")
    for key in ("fit_batch_size", "evaluation_batch_size"):
        if type(d.get(key)) is not int or d[key] < 1:
            raise ValueError(f"Expected a positive integer for {key}")
    make_encoder(d["features"])
    for name in ("feedback_W", "search_close_W"):
        value = d.get("estimates", {}).get(name, 0)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
        ):
            raise ValueError("Tail-time reserve must be a finite nonnegative estimate")
    for name in ("search", "release"):
        budget = d["budgets"][name]
        if (set(budget) != {"F", "E", "B", "W"}
                or any(type(v) not in (int, float) or v < 0 for v in budget.values())):
            raise ValueError(f"Invalid {name} allowance")
        Cost(**budget)  # also rejects non-finite values
    for name in ("phi_steps", "beta_steps", "attempts", "proposals_per_type"):
        if isinstance(d[name], bool) or not isinstance(d[name], int) or d[name] < 0:
            raise ValueError("Invalid block/attempt length")
    if any(
        type(d[k]) not in (int, float) or not math.isfinite(d[k]) or d[k] <= 0
        for k in ("beta_lr", "residual_epsilon", "ridge_lambda", "priority_epsilon")
    ):
        raise ValueError("Invalid fitting constants")
    if (
        type(d["kappa"]) not in (int, float)
        or type(d["audit_epsilon"]) not in (int, float)
        or not math.isfinite(d["kappa"])
        or d["kappa"] < 0
        or not math.isfinite(d["audit_epsilon"])
    ):
        raise ValueError("Invalid controller or audit constant")
    if (
        isinstance(d["archive_capacity"], bool)
        or not isinstance(d["archive_capacity"], int)
        or d["archive_capacity"] < 2
    ):
        raise ValueError("Archive must have room for entry and champion")
    fitting = d["fitting"]
    for name in ("stage_epochs", "local_epochs", "receiving_epochs"):
        v = fitting.get(name)
        if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
            raise ValueError("Positive integer epoch limits required")
    rounds = d.get("round_budget")
    if rounds is not None:
        for field in ("per_client", "stages", "epochs_per_round"):
            if type(rounds.get(field)) is not int or rounds[field] <= 0:
                raise ValueError("Positive integer round budget fields required")
        if rounds["per_client"] % rounds["stages"] or (
            rounds["per_client"] * rounds["epochs_per_round"]
            != rounds["stages"] * fitting["stage_epochs"]
        ):
            raise ValueError(
                "Round budget and cumulative stage epoch allowance differ"
            )
    limit = d.get("retained_checkpoints", 8)
    if type(limit) is not int or not 1 <= limit <= 8:
        raise ValueError("Retain between one and eight releases")
    sessions = d.get("report_measurement_sessions", 1)
    if isinstance(sessions, bool) or not isinstance(sessions, int) or sessions < 1:
        raise ValueError("Positive integer reporting measurement sessions required")
    if d["method"] == "serial":
        s = d["serial"]
        if (
            set(s["order"]) != {"configuration", "collaboration"}
            or not 0 < s["fraction"] < 1
            or not 0 < s["attempt_fraction"] < 1
        ):
            raise ValueError("Explicit Serial order/resource/attempt split required")
    return d
