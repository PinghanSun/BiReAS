"""COCO conversion and reconstruction of the four-client benchmark partitions."""
from collections import Counter
import hashlib
import math
import os
from pathlib import Path
import random

from PIL import Image

from .allocation import balanced_quotas, hard_group_assignment
from .data import validate_registry
from .experiment_io import (CLIENTS, DOMAINS, LABELS, ROOT, digest, file_hash, read,
                            new_directory, save)
from .partition import shared_targets

SCHEMA = "bireas.records.v1"
CODES = {"D": "1234", "V": "abcd", "A": "ABCD"}


def base_name(value):
    return str(value).replace("\\", "/").rsplit("/", 1)[-1]


def frozen_assignment(dataset, seed, part, names):
    """Recover the fixed split from sorted image filenames without reading labels."""
    plan = read(ROOT / "configs" / "splits" / f"{dataset}.json")
    if (plan["schema"] != "bireas.assignment.v1" or plan["dataset"] != dataset
            or tuple(plan["domains"]) != DOMAINS[dataset] or str(seed) not in plan["seeds"]):
        raise ValueError("Fixed allocations are available for seeds 1001 to 1005")
    spec = plan["train" if part == "train" else "val"]
    ordered = sorted(names)
    token = hashlib.sha256("\n".join(ordered).encode("utf-8")).hexdigest()
    if len(ordered) != spec["count"] or token != spec["sorted_names_sha256"]:
        raise ValueError(f"Expected exactly {spec['count']} {dataset} {part} filenames "
                         "with the recorded basename digest. Check the split and annotation files.")
    layout = plan["seeds"][str(seed)]
    order = layout["client_order"]
    if dataset == "ACDC":
        leader = list(range(len(ordered)))
        for group in spec["linked_positions"]:
            for position in group:
                leader[position] = group[0]
    else:
        clear = [n for n in ordered if n.endswith("_leftImg8bit.png")]
        positions = {n.split("_leftImg8bit")[0]: i for i, n in enumerate(clear)}
        if len(positions) * 4 != len(ordered):
            raise ValueError("Expected one clear and three fog views per scene")
    assignments = {}
    for pos, name in enumerate(ordered):
        if dataset == "ACDC":
            domain = plan["domains"][int(spec["domain_indices"][pos])]
            group = ordered[leader[pos]]
            index = pos
        else:
            group, suffix = name.split("_leftImg8bit", 1)
            index = positions[group]
            domain = "clear" if suffix == ".png" else suffix.removeprefix("_foggy_beta_").removesuffix(".png")
        scene = digest([dataset, group])
        if part == "test":
            role, client, stage = "T", "shared", 0
        else:
            code = layout["assignment"][index]
            if code in ("s", "q"):
                role, client, stage = ("SOURCE_TRAIN" if code == "s" else "SOURCE_VAL"), "source", 0
            else:
                role = next(r for r, values in CODES.items() if code in values)
                client = CLIENTS[CODES[role].index(code)]
                stage = order[client].index(domain) + 1
        assignments[name] = dict(scene_id=scene, domain=domain, role=role, client=client, stage=stage)
    return assignments, order


def coco_index(paths):
    """Category IDs are file-specific. Preserve ignored and crowd boxes for evaluation."""
    catalogue = {}
    for path in paths:
        doc = read(path)
        categories = {c["id"]: c["name"] for c in doc["categories"]}
        if len(categories) != len(doc["categories"]):
            raise ValueError(f"Duplicate COCO category IDs in {path.name}")
        names = {}
        for item in doc["images"]:
            name = base_name(item["file_name"])
            if not name or name in catalogue or item["id"] in names:
                raise ValueError(f"Duplicate image basename or COCO image ID: {name}")
            names[item["id"]] = name
            catalogue[name] = (item, [])
        for ann in doc["annotations"]:
            if ann["image_id"] not in names or ann["category_id"] not in categories:
                raise ValueError(f"Annotation references an unknown image or category in {path.name}")
            name = names[ann["image_id"]]
            label = categories[ann["category_id"]]
            if label not in LABELS:
                raise ValueError(f"Unsupported category {label!r} in {path.name}")
            item, target = catalogue[name]
            w, h = int(item["width"]), int(item["height"])
            x, y, bw, bh = map(float, ann["bbox"])
            if (min(w, h) < 1 or not all(math.isfinite(q) for q in (x, y, bw, bh))
                    or min(bw, bh) <= 0 or min(x, y) < -1e-5
                    or x + bw > w + 1e-5 or y + bh > h + 1e-5):
                raise ValueError(f"Invalid COCO bounding box for {name}")
            box = [LABELS.index(label), (x + bw / 2) / w, (y + bh / 2) / h, bw / w, bh / h]
            area = float(ann.get("area", bw * bh)) / (w * h)
            flags = (ann.get("iscrowd", 0), ann.get("ignore", 0))
            if any(v not in (0, 1) for v in flags) or not math.isfinite(area) or area < 0:
                raise ValueError(f"Invalid ignore flags or area for {name}")
            target.append(dict(box=box, iscrowd=int(flags[0]), ignore=int(flags[1]),
                               area_normalized=area))
    if not catalogue:
        raise ValueError("No images in the COCO annotations")
    return catalogue


def allocate(records, dataset, seed, alpha, uniform=False):
    """Assign whole scenes under fixed D/V/A role quotas, once for all domains."""
    levels = DOMAINS[dataset]
    pool = {}
    for r in records:
        if r["role"] not in CODES:
            raise ValueError("Only D/V/A may participate in client allocation")
        cell = r["domain"] + "/" + r["role"]
        group = pool.setdefault(r["scene_id"], dict(id=r["scene_id"], images=0,
                                class_boxes=[0] * len(LABELS), cell_images={}, cell_classes={}))
        group["images"] += 1
        group["cell_images"][cell] = group["cell_images"].get(cell, 0) + 1
        values = group["cell_classes"].setdefault(cell, [0] * len(LABELS))
        for index, *_ in r["boxes"]:
            values[index] += 1
            group["class_boxes"][index] += 1
    groups = [pool[k] for k in sorted(pool)]
    quotas = balanced_quotas(groups, len(CLIENTS))
    if len(quotas) != len(levels) * len(CODES) or any(min(ns) == 0 for ns in quotas.values()):
        raise ValueError("Supply at least four scenes per domain and online role")
    target = shared_targets(seed, len(CLIENTS), len(LABELS), alpha=alpha, equal=uniform)
    result = hard_group_assignment(groups, target, seed, quotas)
    rng = random.Random(seed)
    order = {client: rng.sample(levels, len(levels)) for client in CLIENTS}
    for r in records:
        r["client"] = CLIENTS[result["assignment"][r["scene_id"]]]
        r["stage"] = order[r["client"]].index(r["domain"]) + 1
    return order


def identity(rows):
    return digest([{k: v for k, v in r.items() if k != "image"} for r in rows])


def validate(doc, part):
    if doc.get("schema") != SCHEMA or doc.get("part") != part or tuple(doc["labels"]) != LABELS:
        raise ValueError(f"Expected a BiReAS {part} registry with the fixed class vocabulary")
    levels = DOMAINS[doc["dataset"]]
    rows = doc["records"]
    if type(doc["seed"]) is not int or not 0 <= doc["seed"] < 2**32:
        raise ValueError("Expected the original 32-bit split seed")
    if type(doc["example"]) is not bool or doc["example"] != (doc["partition"] == "example"):
        raise ValueError("Inconsistent example and partition flags")
    if not rows or doc["records_hash"] != identity(rows):
        raise ValueError("Empty or altered registry")
    if part == "source":
        if doc["partition"] == "frozen" and (doc["dataset"] != "ControlledFog" or len(rows) != 540):
            raise ValueError("The frozen source pool must contain 540 clear training images")
        if any(r["role"] != "SOURCE_TRAIN" or r["domain"] != "clear" for r in rows):
            raise ValueError("Expected only clear SOURCE_TRAIN images for auxiliary negatives")
        if len({r["image_sha256"] for r in rows}) != len(rows):
            raise ValueError("Duplicate source image")
        return
    validate_registry(rows, exposure_policy="repeated_content", grouping_basis="known_identity")
    if part == "test":
        if doc["partition"] == "frozen":
            plan, _ = frozen_assignment(doc["dataset"], doc["seed"], "test",
                                        [base_name(r["image"]) for r in rows])
            if any(r["scene_id"] != plan[base_name(r["image"])]["scene_id"]
                   or r["domain"] != plan[base_name(r["image"])]["domain"] for r in rows):
                raise ValueError("Held-out image in the wrong domain or scene")
        if ({r["domain"] for r in rows} != set(levels)
                or any((r["role"], r["client"], r["stage"]) != ("T", "shared", 0) for r in rows)):
            raise ValueError("Expected a separate shared T registry covering all four domains")
        return
    order = doc["client_order"]
    if set(order) != set(CLIENTS) or any(sorted(o) != sorted(levels) for o in order.values()):
        raise ValueError("Expected one permutation of the domains for each of four clients")
    counts = Counter()
    for r in rows:
        c, stage, role = r["client"], r["stage"], r["role"]
        if (c not in CLIENTS or type(stage) is not int or not 1 <= stage <= 4 or role not in CODES
                or order[c][stage - 1] != r["domain"]):
            raise ValueError("Invalid online role, stage or domain assignment")
        counts[c, stage, role] += 1
    if len(counts) != 4 * 4 * 3:
        raise ValueError("Every client and stage must have D, V and A records")
    if doc["partition"] == "frozen":
        recipe = read(ROOT / "configs" / "splits" / f"{doc['dataset']}.json")
        if order != recipe["seeds"].get(str(doc["seed"]), {}).get("client_order"):
            raise ValueError("Client order differs from the frozen split seed")
        scheduled = [{"image": r["image"]} for r in rows]
        bind_schedule(doc["dataset"], doc["seed"], scheduled, [])
        if any(any(r.get(k) != check[k] for k in ("native_rank", "baseline_rank", "view_origin"))
               for r, check in zip(rows, scheduled, strict=True)):
            raise ValueError("Training order or view origin differs from the frozen schedule")
        for (client, _, role), n in counts.items():
            expected = (76 if role == "D" else 12) if doc["dataset"] == "ACDC" else (
                (439 if client == "C4" else 440) if role == "D" else 77)
            if n != expected:
                raise ValueError("The frozen quota for a client, stage or role changed")


def load_registry(path, part):
    doc = read(path)
    validate(doc, part)
    return doc


def exclusion_keys(rows):
    return sorted({digest([key, row[key]]) for row in rows for key in ("scene_id", "image_sha256")})


def ensure_disjoint(keys, rows):
    if set(keys).intersection(exclusion_keys(rows)):
        raise ValueError("A scene or image is shared across protected partitions")


def export_registry(directory, dataset, part, seed, records, order, partition, *, example=False):
    doc = dict(schema=SCHEMA, dataset=dataset, labels=list(LABELS), part=part,
               seed=seed, partition=partition, example=example, records=records,
               records_hash=identity(records))
    if part == "train":
        doc.update(client_order=order)
    validate(doc, part)
    save(directory / f"{part}.json", doc, compact=True)
    return dict(part=part, images=len(records), groups=len({r["scene_id"] for r in records}),
                roles=dict(Counter(r["role"] for r in records)), records_hash=doc["records_hash"])


def relative_image(path, directory):
    try:
        return Path(os.path.relpath(path.resolve(), directory)).as_posix()
    except ValueError:  # Windows cannot express a relative path between drives.
        return path.resolve().as_posix()


def expand_fog(catalogue):
    """Reuse each clear image's boxes for its three fog levels."""
    if not all(k.endswith("_leftImg8bit.png") for k in catalogue):
        return
    for name, value in list(catalogue.items()):
        for beta in DOMAINS["ControlledFog"][1:]:
            catalogue[f"{name[:-4]}_foggy_beta_{beta}.png"] = value


def bind_schedule(dataset, seed, records, source):
    """Restore sample order and each image's starting index in the four-view cycle."""
    layout = read(ROOT / "configs" / "splits" / f"{dataset}-schedule.json")
    if layout["dataset"] != dataset or layout["schema"] != "bireas.schedule.v1":
        raise ValueError("Wrong frozen training schedule")
    def check_names(items, tag):
        names = [base_name(row["image"]) for row in items]
        token = hashlib.sha256("\n".join(names).encode()).hexdigest()
        if token != layout[tag]:
            raise ValueError("Unrecognized training file order")
    check_names(records, "names_sha256")
    origins = layout["view_origins"][str(seed)]
    for row, native, baseline, origin in zip(records, layout["native_rank"],
                                              layout["baseline_rank"], origins, strict=True):
        row.update(native_rank=native, baseline_rank=baseline, view_origin=int(origin))
    if source:
        check_names(source, "auxiliary_names_sha256")
        source[:] = [row for _, row in sorted(zip(layout["auxiliary_rank"], source, strict=True))]


def collect_images(roots, target, dataset, catalogue, assignments, wanted):
    """Resolve and verify only the requested basenames and their COCO annotations."""
    files = {}
    for root in roots:
        if not root.is_dir():
            raise FileNotFoundError(root)
        for f in root.rglob("*"):
            if f.name in wanted and f.is_file():
                if f.name in files and files[f.name].resolve() != f.resolve():
                    raise ValueError(f"Ambiguous basename: {f.name}")
                files[f.name] = f
    missing = wanted - files.keys()
    if missing:
        raise FileNotFoundError(f"{len(missing)} missing images, including {min(missing)}")
    records = []
    for name in sorted(wanted):
        item, annotations = catalogue[name]
        path = files[name]
        with Image.open(path) as im:
            if im.size != (item["width"], item["height"]):
                raise ValueError(f"COCO size differs from image size: {name}")
        a = assignments[name]
        row = dict(**a, resource_id=digest([dataset, name])[:20], image=relative_image(path, target),
                   image_sha256=file_hash(path), allocation_group=a["scene_id"],
                   boxes=[b["box"] for b in annotations if not b["iscrowd"] and not b["ignore"]],
                   evaluation_annotations=annotations)
        records.append(row)
    return records


def convert(args):
    catalogue = coco_index(args.annotations)
    dataset, seed, part = args.dataset, args.seed, args.part
    if dataset == "ControlledFog" and not args.custom:
        expand_fog(catalogue)
    if not args.custom:
        assignments, order = frozen_assignment(dataset, seed, part, catalogue)
    else:
        assignments, order = {}, None
        for name, (image, _) in catalogue.items():
            required = ("scene_id", "domain", "role")
            if any(image.get(k) in (None, "") for k in required):
                raise ValueError("Custom COCO images need scene_id, domain and role")
            role, domain = image["role"], image["domain"]
            if domain not in DOMAINS[dataset] or role not in (("T",) if part == "test"
                                                              else ("D", "V", "A", "SOURCE_TRAIN")):
                raise ValueError("Invalid custom role or domain")
            if role == "SOURCE_TRAIN" and domain != "clear":
                raise ValueError("Auxiliary source images must be clear")
            assignments[name] = dict(scene_id=digest(["custom", image["scene_id"]]),
                                     role=role, domain=domain, client="shared", stage=0)
    wanted = {name for name, r in assignments.items() if r["role"] in (*CODES, "T")
              or (r["role"] == "SOURCE_TRAIN" and r["domain"] == "clear")}
    target = new_directory(args.output)
    rows = collect_images(args.images, target, dataset, catalogue, assignments, wanted)
    records = [r for r in rows if r["role"] != "SOURCE_TRAIN"]
    source = [r for r in rows if r["role"] == "SOURCE_TRAIN"]
    if not args.custom and part == "train":
        bind_schedule(dataset, seed, records, source)
    if args.custom and part == "train":
        order = allocate(records, dataset, seed, args.alpha, args.uniform)
    if source:
        ensure_disjoint(exclusion_keys(records), source)
    mode = ("uniform" if args.uniform else f"dirichlet-{args.alpha:g}") if args.custom else "frozen"
    summaries = [export_registry(target, dataset, part, seed, records, order, mode)]
    if source:
        summaries.append(export_registry(target, dataset, "source", seed, source, None, mode))
    save(target / "summary.json", summaries)
    return summaries


def example(output, dataset, seed):
    """Generate 96 × 96 images with one labelled square each and write the example registries."""
    target = new_directory(output)
    image_dir = target / "images"
    image_dir.mkdir()
    rng = random.Random(seed)
    idx = 0

    def make(domain, role, scene, label):
        nonlocal idx
        idx += 1
        path = image_dir / f"sample-{idx:03d}.png"
        im = Image.new("RGB", (96, 96), (idx % 255, rng.randrange(220), rng.randrange(220)))
        x, y = rng.randrange(8, 48), rng.randrange(8, 48)
        im.paste((235, 230, 240), (x, y, x + 32, y + 32))
        im.save(path)
        return dict(resource_id=path.stem, scene_id=scene, allocation_group=scene,
                    image=relative_image(path, target), image_sha256=file_hash(path),
                    boxes=[[label, (x + 16) / 96, (y + 16) / 96, 1 / 3, 1 / 3]],
                    role=role, client="shared", domain=domain, stage=0)

    rows, test = [], []
    for i, domain in enumerate(DOMAINS[dataset]):
        key = i if dataset == "ACDC" else 0
        for role, count in [("D", 8), ("V", 4), ("A", 4), ("T", 2)]:
            for j in range(count):
                item = make(domain, role, f"scene-{key}-{role}-{j}", (i + j) % 8)
                (test if role == "T" else rows).append(item)
    source = [make("clear", "SOURCE_TRAIN", f"aux-{j}", 0) for j in range(4)]
    order = allocate(rows, dataset, seed, 1.0)
    ensure_disjoint(exclusion_keys(rows + source), test)
    summaries = [export_registry(target, dataset, part, seed, group, order, "example", example=True)
                 for part, group in [("train", rows), ("test", test), ("source", source)]]
    save(target / "summary.json", summaries)
    return summaries
