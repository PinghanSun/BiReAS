"""Check data conversion, client assignments, split isolation and file integrity."""
from argparse import Namespace
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from bireas.competitors import schedule
from bireas.datasets import (coco_index, convert, ensure_disjoint, example, exclusion_keys,
                             expand_fog, frozen_assignment, identity, load_registry, validate)
from bireas.experiment_io import CLIENTS, DOMAINS, ROOT, read, save
from bireas.training import configuration, methods


class DatasetTests(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)

    def test_both_examples_and_roles(self):
        for name in DOMAINS:
            root = self.root / name
            example(root, name, 1001)
            doc = load_registry(root / "train.json", "train")
            test = load_registry(root / "test.json", "test")
            self.assertEqual(len(doc["records"]), 64)
            ensure_disjoint(exclusion_keys(doc["records"]), test["records"])
            with self.assertRaises(ValueError):
                ensure_disjoint(exclusion_keys(doc["records"]), doc["records"][:1])
            with self.assertRaises(ValueError):
                load_registry(root / "test.json", "train")
            self.assertEqual(len({r["scene_id"] for r in doc["records"]}),
                             16 if name == "ControlledFog" else 64)
            damaged = deepcopy(doc)
            damaged["records"][0]["image_sha256"] = "edited"
            with self.assertRaises(ValueError):
                validate(damaged, "train")
            rows = damaged["records"]
            rows[0]["scene_id"] = next(r["scene_id"] for r in rows if r["role"] != rows[0]["role"])
            damaged["records_hash"] = identity(rows)
            with self.assertRaises(ValueError):
                validate(damaged, "train")

    def test_coco_conversion_preserves_ignored_targets(self):
        images = self.root / "images"
        images.mkdir()
        doc = {"images": [], "categories": [{"id": 99, "name": "car"}], "annotations": []}
        for index, domain in enumerate(DOMAINS["ACDC"]):
            file = f"{domain}.png"
            Image.new("RGB", (10, 10), (12, 13, index)).save(images / file)
            doc["images"].append(dict(id=index, file_name=file, width=10, height=10,
                                      scene_id=domain, domain=domain, role="T"))
            for crowd, ignore in ((0, 0), (1, 0), (0, 1)):
                doc["annotations"].append(dict(image_id=index, category_id=99, bbox=[1, 2, 4, 6],
                                               iscrowd=crowd, ignore=ignore))
        path = self.root / "source.json"
        save(path, doc)
        args = Namespace(annotations=[path], images=[images], dataset="ACDC", seed=1001, part="test",
                         custom=True, output=self.root / "out", uniform=False, alpha=1.0)
        convert(args)
        test = load_registry(args.output / "test.json", "test")
        for r in test["records"]:
            self.assertEqual(r["boxes"], [[2, 0.3, 0.5, 0.4, 0.6]])
            self.assertEqual(len(r["evaluation_annotations"]), 3)
        doc["annotations"][0]["bbox"][0] = -1
        save(path, doc)
        with self.assertRaises(ValueError):
            coco_index([path])

    def test_frozen_plans_and_filename_guard(self):
        for dataset in DOMAINS:
            plan = read(ROOT / "configs" / "splits" / f"{dataset}.json")
            self.assertEqual(set(plan["seeds"]), {str(i) for i in range(1001, 1006)})
            for seed, layout in plan["seeds"].items():
                self.assertEqual(set(layout["client_order"]), set(CLIENTS))
                for order in layout["client_order"].values():
                    self.assertCountEqual(order, DOMAINS[dataset])
                self.assertEqual(len(layout["assignment"]), 1600 if dataset == "ACDC" else 2975)
                with self.assertRaises(ValueError):
                    frozen_assignment(dataset, int(seed), "train", ["wrong.png"])
        views = {"sample_leftImg8bit.png": ("item", [])}
        expand_fog(views)
        self.assertEqual(len(views), 4)
        self.assertIn("sample_leftImg8bit_foggy_beta_0.005.png", views)

    def test_all_methods_and_budgets(self):
        self.assertEqual(len(methods()), 21)
        for dataset in DOMAINS:
            doc = dict(dataset=dataset, seed=1003, example=False)
            for name in methods():
                cfg, plan, size = configuration(doc, name, "cpu")
                self.assertEqual(cfg["seed"], 1003)
                self.assertEqual(plan["name"], name)
                self.assertEqual(size, 1280)
                self.assertNotIn("cuda_peak_allocated_bytes", cfg["device_limits"])
                self.assertEqual(cfg["fitting"]["stage_epochs"], 100)
                self.assertEqual(cfg["budgets"]["search"]["E"], cfg["attempts"] + 1)
            for count in (19, 110):
                for name in ("DPFL", "DCFCL", "DeModCL", "pFedDIL"):
                    options = read(ROOT / "configs/baselines" / f"{name}.json")["options"]
                    for stage in range(1, 5):
                        rounds = schedule(name, options, count * 100, stage)
                        before = options.get("pretrain_steps", 0) if stage == 1 else 0
                        self.assertEqual(before + rounds * options["local_steps"], count * 100)

    def test_frozen_read_order_and_view_cycle(self):
        from bireas.augmentation import VIEWS, view_for

        for dataset, count in (("ACDC", 1600), ("ControlledFog", 9500)):
            plan = read(ROOT / "configs" / "splits" / f"{dataset}-schedule.json")
            self.assertEqual(plan["dataset"], dataset)
            self.assertEqual(set(plan["view_origins"]), {str(s) for s in range(1001, 1006)})
            for field in ("native_rank", "baseline_rank"):
                self.assertEqual(sorted(plan[field]), list(range(count)))
            for origins in plan["view_origins"].values():
                self.assertEqual(len(origins), count)
                self.assertLessEqual(set(origins), set("0123"))
            if dataset == "ControlledFog":
                self.assertEqual(sorted(plan["auxiliary_rank"]), list(range(540)))
        for origin in range(4):
            for epoch in range(8):
                view = view_for("held", 1001, epoch, "four_geometric_views", origin=origin)
                self.assertEqual(view, VIEWS[(origin + epoch) % 4])
        with self.assertRaises(ValueError):
            view_for("held", 1001, 0, "four_geometric_views", origin=4)

    def test_custom_training_groups_and_class_mapping(self):
        images = self.root / "rgb"
        images.mkdir()
        doc = {"images": [], "categories": [{"id": 43, "name": "bicycle"}], "annotations": []}
        for domain in DOMAINS["ControlledFog"]:
            for role in ("D", "V", "A"):
                for number in range(4):
                    index = len(doc["images"])
                    path = images / f"image-{index}.png"
                    Image.new("RGB", (12, 12), (12, index, 80)).save(path)
                    doc["images"].append(dict(id=index, file_name=path.name, width=12, height=12,
                                              scene_id=f"{role}-{number}", domain=domain, role=role))
                    doc["annotations"].append(dict(image_id=index, category_id=43, bbox=[3, 3, 6, 6]))
        ann = self.root / "boxes.json"
        save(ann, doc)
        args = Namespace(annotations=[ann], images=[images], dataset="ControlledFog", seed=1002,
                         part="train", custom=True, output=self.root / "result", uniform=True, alpha=1.0)
        convert(args)
        data = load_registry(args.output / "train.json", "train")
        self.assertEqual(data["partition"], "uniform")
        self.assertEqual(len(data["records"]), 48)
        owners = {}
        for row in data["records"]:
            self.assertEqual(row["boxes"], [[7, .5, .5, .5, .5]])
            previous = owners.setdefault(row["scene_id"], (row["client"], row["role"]))
            self.assertEqual(previous, (row["client"], row["role"]))
        self.assertEqual(len(owners), 12)
        with self.assertRaises(FileExistsError):
            convert(args)

    def test_example_profiles_and_record_tampering(self):
        doc = dict(dataset="ACDC", seed=1001, example=True)
        for method, full, epochs, attempts in (("BiReAS", False, 4, 4), ("BiReAS", True, 100, 16),
                                               ("Cap8", False, 100, 8), ("Cap12", False, 100, 12),
                                               ("Cap24", False, 100, 24)):
            cfg, _, size = configuration(doc, method, "cpu", full)
            self.assertEqual((size, cfg["fitting"]["stage_epochs"], cfg["attempts"]), (96, epochs, attempts))
        out = self.root / "example"
        example(out, "ACDC", 1001)
        test = read(out / "test.json")
        test["example"] = False
        with self.assertRaises(ValueError):
            validate(test, "test")
        from bireas.benchmark import checked_files
        from bireas.experiment_io import file_hash
        original = dict(files=[dict(path="test.json", sha256=file_hash(out / "test.json"))])
        self.assertEqual(checked_files(out, original, 1), [out / "test.json"])
        save(out / "test.json", test)
        with self.assertRaises(ValueError):
            checked_files(out, original, 1)
        original["files"][0]["path"] = "../outside.pt"
        with self.assertRaises(ValueError):
            checked_files(out, original, 1)
