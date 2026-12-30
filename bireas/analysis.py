"""Average detection scores across clients, then compare methods on paired seeds."""
import csv
from collections import defaultdict
import io
import itertools
import math
import re
from statistics import mean, stdev

from scipy.stats import t as student_t

from .experiment_io import CLIENTS, DOMAINS, digest, new_directory, read, save, write_text

METRICS = ("seen_map50_pct", "seen_map_pct", "current_map_pct", "past_map_pct",
           "worst_client_map_pct", "af_pp", "bwt_pp")
STRATA = ("dataset", "detector", "partition", "example", "base", "image_size", "epochs", "batch", "views")
EVALUATION_FIELDS = ("evaluation_device", "evaluation_batch_size", "evaluation_threads")
DIMENSIONS = ("dataset", "detector", "partition", "example", *EVALUATION_FIELDS, "protocol")


def evaluation_settings(report):
    """Validate the evaluation device, batch size and thread count for one report."""
    device = report.get("evaluation_device")
    if not isinstance(device, str) or not re.fullmatch(r"cpu|cuda(?::(?:0|[1-9][0-9]*))?", device):
        raise ValueError("Missing or invalid evaluation_device (expected cpu, cuda or cuda:N)")
    for field in EVALUATION_FIELDS[1:]:
        if type(report.get(field)) is not int or report[field] < 1:
            raise ValueError(f"Missing or invalid {field} (expected a positive integer)")
    return {field: report[field] for field in EVALUATION_FIELDS}


def valid_score(value):
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError("Missing or invalid fractional AP")
    return value


def trajectory(report):
    """Average domains within each client, then weight clients equally at each stage."""
    if (report.get("schema") != "bireas.evaluation.v1" or report.get("scope") != "trajectory"
            or report.get("role") != "T" or report.get("score_units") != "fraction"
            or report.get("stages") != 4 or type(report.get("seed")) is not int):
        raise ValueError("Expected an independently evaluated, complete four-stage T trajectory")
    evaluation_settings(report)
    order = report["order"]
    if (set(order) != set(CLIENTS)
            or any(sorted(seq) != sorted(DOMAINS[report["dataset"]]) for seq in order.values())):
        raise ValueError("Invalid domain order")
    matrix = {}
    for row in report["rows"]:
        owner, stage, domain = row["client"], row["stage"], row["domain"]
        key = owner, stage, domain
        if (key in matrix or owner not in CLIENTS or type(stage) is not int or not 1 <= stage <= 4
                or domain not in order[owner][:stage] or row["current"] != order[owner][stage - 1]):
            raise ValueError(f"Unexpected or duplicate client/stage/domain cell {key}")
        scores = row["metrics"]
        if scores.get("score_units") != "fraction" or scores.get("supported_classes", 0) < 1:
            raise ValueError("Unsupported evaluation units or no eligible ground truth")
        matrix[key] = tuple(valid_score(scores[name]) for name in ("AP50", "AP50_95"))
    if len(matrix) != 40:
        raise ValueError(f"Expected 40 unique test cells, found {len(matrix)}")

    aggregates = []
    for stage in range(1, 5):
        seen50, seen, current, past, af, bwt = [], [], [], [], [], []
        for owner in CLIENTS:
            domains = order[owner][:stage]
            values = [matrix[owner, stage, d] for d in domains]
            seen50.append(mean(v[0] for v in values))
            seen.append(mean(v[1] for v in values))
            current.append(values[-1][1])
            if stage > 1:
                past.append(mean(v[1] for v in values[:-1]))
                drops, changes = [], []
                for learned, domain in enumerate(domains[:-1], 1):
                    earlier = [matrix[owner, s, domain][1] for s in range(learned, stage)]
                    now = matrix[owner, stage, domain][1]
                    drops.append(max(0, max(earlier) - now))
                    changes.append(now - earlier[0])
                af.append(mean(drops))
                bwt.append(mean(changes))
        numbers = [mean(seen50), mean(seen), mean(current), mean(past) if past else None,
                   min(seen), mean(af) if af else None, mean(bwt) if bwt else None]
        aggregates.append({metric: None if val is None else val * 100
                           for metric, val in zip(METRICS, numbers, strict=True)})
    return aggregates


def paired(values):
    """Summarize paired differences across seeds. Undefined statistics stay None."""
    result = {"pairs": len(values), "delta_pp": None, "sd_pp": None, "low95_pp": None,
              "high95_pp": None, "p_t": None, "p_sign_flip": None}
    if not values:
        return result
    result["delta_pp"] = center = mean(values)
    if len(values) == 1:
        return result
    result["sd_pp"] = sd = stdev(values)
    if sd > 0:
        se = sd / math.sqrt(len(values))
        margin = float(student_t.ppf(.975, len(values) - 1)) * se
        result.update(low95_pp=center - margin, high95_pp=center + margin,
                      p_t=float(2 * student_t.sf(abs(center / se), len(values) - 1)))
    if len(values) <= 16:
        total = abs(sum(values))
        hits = sum(abs(sum(v * s for v, s in zip(values, signs))) >= total - 1e-12
                   for signs in itertools.product((-1, 1), repeat=len(values)))
        result["p_sign_flip"] = hits / (2 ** len(values))
    return result


def as_csv(rows, fields):
    handle = io.StringIO()
    writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return handle.getvalue()


def summarize(paths, output, expected=None):
    grouped, plans, protocols, by_seed = defaultdict(dict), {}, {}, []
    settings = {}
    for path in paths:
        report = read(path)
        rows = trajectory(report)
        protocol = {k: report[k] for k in STRATA}
        protocol["protocol_id"] = report.get("protocol_id", "standard")
        params = evaluation_settings(report)
        reference, first_path = settings.setdefault(digest(protocol), (params, path))
        mismatches = [f"{k}={reference[k]!r} vs {params[k]!r}" for k in EVALUATION_FIELDS
                      if params[k] != reference[k]]
        if mismatches:
            raise ValueError(f"Incompatible evaluation settings in {first_path} and {path}: "
                             + ", ".join(mismatches) + ". Re-evaluate under the same settings.")
        protocol.update(params)
        label = digest(protocol)[:16]
        protocols[label] = protocol
        seed, method = report["seed"], report["method"]
        block = (label, seed)
        plan = (report["test_hash"], report["train_hash"], digest(report["order"]))
        if plans.setdefault(block, plan) != plan:
            raise ValueError(f"Unmatched train/test partition or order for seed {seed}")
        if seed in grouped[label, method]:
            raise ValueError(f"Duplicate method and seed: {method}, {seed}")
        grouped[label, method][seed] = rows
        for stage, row in enumerate(rows, 1):
            by_seed.append(dict(**{k: protocol[k] for k in DIMENSIONS[:-1]}, protocol=label,
                                method=method, seed=seed, stage=stage, **row))
    if not grouped:
        raise ValueError("At least one evaluation report is required")

    summary, differences = [], []
    for (label, method), results in sorted(grouped.items()):
        protocol = protocols[label]
        dimensions = dict(**{k: protocol[k] for k in DIMENSIONS[:-1]}, protocol=label)
        seeds = sorted(results)
        if expected and sorted(expected) != seeds:
            raise ValueError(f"Expected seeds {sorted(expected)} for {method}, found {seeds}")
        reference = grouped.get((label, "BiReAS"), {})
        common = sorted(reference.keys() & results.keys())
        for index in range(4):
            for metric in METRICS:
                values = [results[seed][index][metric] for seed in seeds]
                if all(v is None for v in values):
                    continue
                if any(v is None or not math.isfinite(v) for v in values):
                    raise ValueError("Missing values within a defined metric")
                common_fields = dict(**dimensions, method=method, stage=index + 1, metric=metric)
                summary.append(dict(**common_fields, n=len(values), seeds=" ".join(map(str, seeds)),
                                    mean=mean(values), sd=stdev(values) if len(values) > 1 else None))
                if method != "BiReAS":
                    deltas = [reference[s][index][metric] - results[s][index][metric] for s in common]
                    differences.append(dict(**common_fields, paired_seeds=" ".join(map(str, common)),
                                            **paired(deltas)))
    root = new_directory(output)
    write_text(root / "by_seed.csv", as_csv(by_seed, (*DIMENSIONS, "method", "seed", "stage", *METRICS)))
    fields = (*DIMENSIONS, "method", "stage", "metric")
    write_text(root / "summary.csv", as_csv(summary, (*fields, "n", "seeds", "mean", "sd")))
    write_text(root / "paired.csv", as_csv(differences, (*fields, "paired_seeds", *paired([]).keys())))
    save(root / "protocols.json", protocols)
    print(f"Summarized {len(paths)} trajectories in {len(protocols)} protocol group(s).")
    if any(p["example"] for p in protocols.values()):
        print("Rows marked example=True report workflow checks on generated data. Use the research splits for benchmark comparisons.")
