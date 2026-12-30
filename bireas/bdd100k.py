"""BDD100K per-image JSON, four-stage transfer and eight-stage domain revisits."""
import hashlib
import io
import json
import zlib
from collections import Counter, defaultdict
from statistics import mean

from PIL import Image

from .analysis import evaluation_settings, paired, valid_score
from .data import validate_registry
from .datasets import exclusion_keys, identity, relative_image
from .experiment_io import CLIENTS, LABELS, digest, new_directory, read, save

DOMAINS = ("clear_partly", "overcast", "adverse", "night")
VAL_SIGNATURE = "a5070b4b8255094d3ea0aa8e858db469a062b094338ae906d4d9812077b72ca6"
TRAIN_SIGNATURE = "cf03f411afa61edecdbd75155a88a0daa7561fc37f86e4461b375ef690b5a2a2"
SCHEMA = "bireas.bdd100k.v1"
ROLES = ("D", "V", "A")


def domain(attributes):
    if attributes["timeofday"] == "night":
        return "night"
    return {"clear": "clear_partly", "partly cloudy": "clear_partly",
            "overcast": "overcast", "rainy": "adverse", "snowy": "adverse",
            "foggy": "adverse"}.get(attributes["weather"], "reserved")


def annotations(doc):
    if len(doc["frames"]) != 1:
        raise ValueError("Expected one labelled frame per BDD100K image")
    result = []
    for obj in doc["frames"][0]["objects"]:
        if "box2d" not in obj:
            continue
        name = obj["category"]
        name = {"bike": "bicycle", "motor": "motorcycle"}.get(name, name)
        if name in ("traffic light", "traffic sign"):
            continue
        x, y, right, bottom = (float(obj["box2d"][k]) for k in ("x1", "y1", "x2", "y2"))
        if right <= x or bottom <= y:
            continue
        if not (0 <= x < right <= 1280 and 0 <= y < bottom <= 720):
            raise ValueError(f"Invalid BDD100K box in {doc['name']}")
        w, h = (right - x) / 1280, (bottom - y) / 720
        box = [LABELS.index(name), (x + right) / 2560, (y + bottom) / 1440, w, h]
        result.append(dict(box=box, iscrowd=0, ignore=0, area_normalized=w * h))
    return result


def records(root, part, directory):
    images = root / "images" / "100k" / part
    labels = root / "labels" / "100k" / part
    paths = sorted(labels.glob("*.json"))
    count = {"val": 10000, "train": 70000}[part]
    if len(paths) != count or {p.stem for p in paths} != {p.stem for p in images.glob("*.jpg")}:
        raise ValueError(f"Expected {count} matching JPG and JSON files for {part}")
    rows = []
    for p in paths:
        raw = p.read_bytes()
        doc = json.loads(raw)
        if doc["name"] != p.stem:
            raise ValueError(f"Label identity mismatch at {p.name}")
        path = images / (p.stem + ".jpg")
        data = path.read_bytes()
        with Image.open(io.BytesIO(data)) as im:
            if im.size != (1280, 720):
                raise ValueError(f"Unexpected resolution at {path.name}")
        targets = annotations(doc)
        rows.append(dict(resource_id=p.stem, scene_id="bdd100k/" + p.stem,
                         image=relative_image(path, directory),
                         image_sha256=hashlib.sha256(data).hexdigest(),
                         image_crc=zlib.crc32(data), label_sha256=hashlib.sha256(raw).hexdigest(),
                         domain=domain(doc["attributes"]), role="T", stage=0, client="shared",
                         boxes=[t["box"] for t in targets], evaluation_annotations=targets))
    if part == "train" and digest([[r["resource_id"], r["label_sha256"], r["image_crc"]]
                                   for r in rows]) != TRAIN_SIGNATURE:
        raise ValueError("Training image or label inventory differs from the per-image edition")
    return rows


def schedule(seed):
    return {c: sorted(DOMAINS, key=lambda d: digest([seed, c, d])) * 2 for c in CLIENTS}


def allocate(rows, held_out, seed):
    # Exclude every copy of a repeated training image, independent of file order.
    counts = Counter(r["image_sha256"] for r in rows)
    blocked = set(exclusion_keys(held_out))
    groups = defaultdict(list)
    for row in rows:
        if (row["domain"] in DOMAINS and counts[row["image_sha256"]] == 1
                and blocked.isdisjoint(exclusion_keys([row]))):
            groups[row["domain"]].append(row)
    order = schedule(seed)
    output = []
    for d in DOMAINS:
        group = sorted(groups[d], key=lambda r: digest([seed, d, r["resource_id"]]))
        for slot in range(8):
            c = CLIENTS[slot % 4]
            stage = order[c].index(d) + 1 + 4 * (slot // 4)
            subset = group[slot::8]
            k = max(1, len(subset) // 8)
            if len(subset) <= 2 * k:
                raise ValueError(f"Insufficient training support for {d}")
            for j, row in enumerate(subset):
                role = "V" if j < k else "A" if j < 2 * k else "D"
                output.append(dict(row, client=c, stage=stage, role=role))
    return order, output


def validate_order(order):
    if set(order) != set(CLIENTS) or any(len(o) != 8 or set(o[:4]) != set(DOMAINS)
                                         or o[4:] != o[:4] for o in order.values()):
        raise ValueError("Expected two visits to each domain in the same client order")


def validate(doc, part):
    rows = doc["records"]
    if (doc["schema"] != SCHEMA or doc["part"] != part or doc["dataset"] != "BDD100K"
            or tuple(doc["labels"]) != LABELS or doc["example"] is not False
            or doc["records_hash"] != identity(rows) or doc["partition"] != "bdd100k-v1"):
        raise ValueError("Incorrect or altered BDD100K registry")
    if part == "val":
        signature = [[r["resource_id"], r["label_sha256"], r["image_crc"]] for r in rows]
        if (len(rows) != 10000 or digest(signature) != VAL_SIGNATURE
                or any((r["role"], r["client"], r["stage"]) != ("T", "shared", 0) for r in rows)):
            raise ValueError("Expected the complete reference validation split in image ID order")
        return
    order = doc["client_order"]
    validate_order(order)
    if doc["seed"] not in range(1001, 1009) or order != schedule(doc["seed"]):
        raise ValueError("Incorrect BDD100K seed schedule")
    validate_registry(rows, exposure_policy="single_exposure", grouping_basis="known_identity")
    expected = {(c, j, role, d) for c in CLIENTS for j, d in enumerate(order[c], 1) for role in ROLES}
    if {(r["client"], r["stage"], r["role"], r["domain"]) for r in rows} != expected:
        raise ValueError("Incomplete or invalid BDD100K training assignments")


def prepare(args):
    directory = new_directory(args.output)
    if args.part == "val":
        rows = records(args.root, "val", directory)
        extra = {}
    else:
        if args.val is None:
            raise ValueError("Supply --val to exclude held-out images before splitting")
        held = read(args.val)
        validate(held, "val")
        order, rows = allocate(records(args.root, "train", directory), held["records"], args.seed)
        extra = dict(client_order=order, seed=args.seed)
    doc = dict(schema=SCHEMA, part=args.part, dataset="BDD100K", partition="bdd100k-v1",
               example=False, records=rows, labels=list(LABELS), records_hash=identity(rows), **extra)
    validate(doc, args.part)
    save(directory / (args.part + ".json"), doc, compact=True)
    save(directory / "summary.json", dict(images=len(rows), roles=Counter(r["role"] for r in rows),
                                          domains=Counter(r["domain"] for r in rows),
                                          records_hash=doc["records_hash"], **extra))


def stage_metrics(report):
    mode = report["scope"]
    if mode not in ("transfer", "revisit") or report["schema"] != SCHEMA:
        raise ValueError("Expected BDD100K evaluation")
    n = 4 if mode == "transfer" else 8
    order = report["order"]
    if n == 8:
        validate_order(order)
    elif set(order) != set(CLIENTS) or any(len(v) != 4 for v in order.values()):
        raise ValueError("Incomplete source order")
    values = {}
    for row in report["rows"]:
        key = row["client"], row["stage"], row["domain"]
        if key in values:
            raise ValueError("Duplicate score")
        values[key] = valid_score(row["metrics"]["AP50_95"]) * 100
    expected = 16 if n == 4 else 104
    if len(values) != expected:
        raise ValueError(f"Expected {expected} client-stage-domain scores")
    result = []
    for j in range(1, n + 1):
        if mode == "transfer":
            result.append(dict(stage=j, transfer_map_pct=mean(values[c, j, "all"] for c in CLIENTS)))
            continue
        seen, current, af, bwt = [], [], [], []
        for c in CLIENTS:
            d = order[c][j - 1]
            domains = list(dict.fromkeys(order[c][:j]))
            current.append(values[c, j, d])
            seen.append(mean(values[c, j, k] for k in domains))
            for k in domains:
                if k == d:
                    continue
                first = order[c].index(k) + 1
                peak = max(values[c, t, k] for t in range(first, j))
                af.append(max(0, peak - values[c, j, k]))
                bwt.append(values[c, j, k] - values[c, first, k])
        result.append(dict(stage=j, seen_map_pct=mean(seen), current_map_pct=mean(current),
                           af_pp=mean(af) if af else None, bwt_pp=mean(bwt) if bwt else None))
    return result


def summarize(args):
    by_method = defaultdict(dict)
    common, splits = None, {}
    seeds = sorted(set(args.expect_seeds))
    if len(seeds) != len(args.expect_seeds):
        raise ValueError("Duplicate expected seed")
    for path in args.reports:
        r = read(path)
        settings = {k: r[k] for k in ("scope", "dataset", "detector", "base", "partition",
                                      "image_size", "epochs", "batch", "views", "test_hash")}
        settings["protocol_id"] = r.get("protocol_id", "standard")
        settings.update(evaluation_settings(r))
        if common is None:
            common = settings
        if common != settings or r["example"] or r["score_units"] != "fraction":
            raise ValueError("Mixed evaluation settings, weights, splits or protocols")
        seed = r["seed"]
        group = by_method[r["method"]]
        binding = (r["train_hash"], r["order"])
        if seed in group or splits.setdefault(seed, binding) != binding:
            raise ValueError("Duplicate seed or unpaired training split")
        group[seed] = stage_metrics(r)
    if any(sorted(group) != seeds for group in by_method.values()):
        raise ValueError("Each method must cover exactly the expected seeds")
    result = dict(settings=common, seeds=seeds, by_seed=by_method, means={}, paired={})
    for method, group in by_method.items():
        result["means"][method] = [
            {key: mean(x[key] for x in rows) if rows[0][key] is not None else None for key in rows[0]}
            for rows in zip(*(group[k] for k in seeds), strict=True)]
        if method == "BiReAS" or "BiReAS" not in by_method:
            continue
        def differences(metric, stages):
            return paired([mean(by_method["BiReAS"][k][j - 1][metric] - group[k][j - 1][metric]
                                for j in stages) for k in seeds])
        stats = {}
        for row in result["means"][method]:
            j = row["stage"]
            stats[str(j)] = {key: differences(key, [j]) for key, v in row.items()
                             if v is not None and key != "stage"}
        if common["scope"] == "revisit":
            stats["revisit_current"] = differences("current_map_pct", range(5, 9))
        result["paired"]["BiReAS minus " + method] = stats
    save(args.output, result)
