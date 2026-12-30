"""Build the supervised SOURCE split without reading online or test images."""
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from .datasets import (base_name, collect_images, coco_index, expand_fog, frozen_assignment,
                       identity, relative_image)
from .experiment_io import DOMAINS, LABELS, ROOT, digest, file_hash, new_directory, read, save

SCHEMA = "bireas.source-data.v1"
SCHEDULE = ROOT / "configs" / "splits" / "ControlledFog-source.json"
PARTS = (("train", "SOURCE_TRAIN"), ("validation", "SOURCE_VAL"))


def content(rows):
    return digest([[base_name(row["image"]), row["domain"], row["image_sha256"],
                    row["boxes"], row["evaluation_annotations"]] for row in rows])


def validate(data):
    if (data.get("schema") != SCHEMA or tuple(data["labels"]) != LABELS
            or type(data.get("example")) is not bool):
        raise ValueError("Expected the supervised registry from prepare_source.py")
    plan = read(SCHEDULE)
    if plan["schema"] != "bireas.source-order.v1":
        raise ValueError("Unexpected source schedule")
    train_count, val_count = (16, 8) if data["example"] else (2160, 60)
    all_images, all_scenes = set(), set()
    for part, role in PARTS:
        rows = data[part]
        expected = train_count if part == "train" else val_count
        if len(rows) != expected or data["hashes"][part] != identity(rows):
            raise ValueError(f"Wrong {part} count or modified source records")
        groups = defaultdict(list)
        for row in rows:
            if (row["role"] != role or row["client"] != "source" or row["stage"] != 0
                    or not row["scene_id"] or row["scene_id"] in all_scenes
                    or row["image_sha256"] in all_images):
                raise ValueError("Duplicate image, scene overlap or wrong SOURCE role")
            all_images.add(row["image_sha256"])
            groups[row["scene_id"]].append(row["domain"])
        all_scenes.update(groups)
        expected_domains = DOMAINS["ControlledFog"] if part == "train" else ("clear",)
        if any(Counter(domains) != Counter(expected_domains) for domains in groups.values()):
            raise ValueError("Expected all four training views and clear-only validation")
        if not data["example"]:
            filenames = [base_name(r["image"]) for r in rows]
            if digest(filenames) != plan[part]["ordered_names_sha256"]:
                raise ValueError("Source order differs from the reference")
            if content(rows) != plan[part]["content_sha256"]:
                raise ValueError("SOURCE images or annotations differ from the fixed edition")
    return data


def load_source(path):
    path = Path(path).resolve()
    registry = validate(read(path))
    for part, _ in PARTS:
        for row in registry[part]:
            if file_hash(path.parent / row["image"]) != row["image_sha256"]:
                raise ValueError(f"Modified SOURCE image: {row['image']}")
    return registry


def _example(folder):
    images = folder / "images"
    images.mkdir()
    groups = {"train": [], "validation": []}
    index = 0
    for part, role in PARTS:
        domains = DOMAINS["ControlledFog"] if part == "train" else ("clear",)
        for scene in range(4 if part == "train" else 8):
            for domain in domains:
                path = images / f"source-{index:02d}.png"
                canvas = Image.new("RGB", (96, 96), (85, 33 + index, 132))
                x, y = 8 + (index * 7) % 49, 10 + (index * 11) % 47
                canvas.paste((183, 223, 250), (x, y, x + 32, y + 32))
                canvas.save(path)
                groups[part].append(dict(role=role, domain=domain, client="source", stage=0,
                    image=relative_image(path, folder), image_sha256=file_hash(path),
                    resource_id=path.stem, scene_id=f"source-{part}-{scene}",
                    boxes=[[index % 8, (x + 16) / 96, (y + 16) / 96, 1 / 3, 1 / 3]]))
                index += 1
    return groups


def prepare(output, *, example=False, images=None, annotations=None):
    if example and (images or annotations):
        raise ValueError("Choose either the generated example or a research dataset for this registry")
    if not example and not (images and annotations):
        raise ValueError("Provide --images and --annotations or use --example")
    folder = new_directory(output)
    if example:
        groups = _example(folder)
    else:
        catalogue = coco_index(annotations)
        expand_fog(catalogue)
        # All five online splits reserve the same set of 600 source scenes.
        assignments, _ = frozen_assignment("ControlledFog", 1001, "train", catalogue)
        wanted = {n for n, a in assignments.items() if a["role"] == "SOURCE_TRAIN" or
                  (a["role"] == "SOURCE_VAL" and a["domain"] == "clear")}
        rows = collect_images(images, folder, "ControlledFog", catalogue, assignments, wanted)
        plan = read(SCHEDULE)
        groups = {}
        for part, role in PARTS:
            selected = [r for r in rows if r["role"] == role]
            order = plan[part]["permutation"]
            if sorted(order) != list(range(len(selected))):
                raise ValueError("Incomplete SOURCE ordering")
            groups[part] = [selected[i] for i in order]
    doc = dict(schema=SCHEMA, labels=list(LABELS), example=example, **groups,
               hashes={key: identity(value) for key, value in groups.items()})
    validate(doc)
    path = folder / "initialization.json"
    save(path, doc, compact=True)
    print(f"{path} | {len(doc['train'])} labelled training images | "
          f"{len(doc['validation'])} clear validation images | example={example}")
    return path
