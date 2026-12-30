"""Detector profiles, source data separation and one-to-one predictions."""
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch

from bireas.checkpoints import (SOURCE_SCHEMA, bundled_path, detector, load_deployment,
                                ports, profile, read_bundle, specs_for, tensor_digest)
from bireas.coco_evaluation import coco_bbox_report
from bireas.datasets import identity
from bireas.detector_baselines import ARCHITECTURES
from bireas.experiment_io import DOMAINS, LABELS, ROOT, file_hash, read
from bireas.initialization import initialize, step_rate
from bireas.postprocess import decode
from bireas.source_data import load_source, prepare, validate
from bireas.training import configuration, methods
from check_environment import pinned


class DetectorProfileTests(unittest.TestCase):
    def test_all_detector_method_dataset_combinations(self):
        self.assertEqual(set(ARCHITECTURES), {"YOLOv8n", "YOLO11n", "YOLO26n"})
        for name in ARCHITECTURES:
            for dataset in DOMAINS:
                for method in methods():
                    doc = dict(dataset=dataset, seed=1001, example=False)
                    config, recipe, size = configuration(doc, method, "cpu", architecture=name)
                    self.assertEqual(config["randomization"], {"dataset": dataset, "detector": name})
                    self.assertEqual((recipe["name"], size), (method, 1280))

    def test_prepared_weights_and_feature_ports(self):
        for name in ARCHITECTURES:
            with self.subTest(detector=name):
                path, info = bundled_path(name), profile(name)
                manifest = read(path.with_suffix(".json"))
                self.assertEqual(path.name, manifest["file"])
                self.assertEqual(name, manifest["detector"])
                self.assertEqual(info["modules"], manifest["ports"])
                if name != "YOLOv8n":
                    self.assertEqual(info["selection"], manifest["selection"])
                    if not path.exists():
                        with self.assertRaisesRegex(FileNotFoundError, "train_source.py"):
                            read_bundle(path, expected=name)
                        continue
                self.assertEqual(file_hash(path), manifest["sha256"])
                bundle = read_bundle(path, expected=name)
                base = info["selection"]["checkpoint_sha256"]
                self.assertEqual(bundle["specs"][0]["base"], base)
                if name != "YOLOv8n":
                    self.assertEqual(bundle["schema"], SOURCE_SCHEMA)
                    self.assertNotIn("state", bundle)
                    self.assertFalse(bundle["initialization"]["example"])
                    self.assertEqual(tensor_digest(bundle["detector"]), manifest["tensor_sha256"])
                    with self.assertRaisesRegex(ValueError, "source detector"):
                        load_deployment(path)
                model = detector(bundle)
                self.assertEqual(tuple(model.names.values()), LABELS)
                self.assertEqual(model.end2end, name == "YOLO26n")
                features = {}
                hooks = [model.model[i].register_forward_hook(
                    lambda module, args, out, k=i: features.update({k: tuple(out.shape)}))
                         for i in ports(bundle)]
                try:
                    with torch.no_grad():
                        out = model(torch.zeros(1, 3, 96, 96))
                finally:
                    for hook in hooks:
                        hook.remove()
                self.assertEqual(len(decode(out, len(LABELS), end2end=model.end2end)), 1)
                for i, spec in zip(ports(bundle), specs_for(name, base), strict=True):
                    self.assertEqual(features[i], (1, spec.channels, 96 // spec.stride, 96 // spec.stride))

    def test_architecture_and_weight_mismatch(self):
        with self.assertRaisesRegex(ValueError, "mismatch"):
            read_bundle(bundled_path("YOLOv8n"), "YOLO26n")
        with self.assertRaisesRegex(ValueError, "COCO"):
            initialize(profile("YOLO26n"), ROOT / "requirements.txt", example=False)
        with self.assertRaisesRegex(ValueError, "coco"):
            initialize(profile("YOLOv8n"), None, example=False)

    def test_keep_overlapping_one_to_one_predictions_and_drop_invalid_area(self):
        # Positive overlapping outputs stay intact. Invalid predictions never reach AP.
        raw = torch.tensor([[[1., 1., 7., 7., .85, 2.], [1., 1., 7., 7., .88, 2.],
                             [1., 1., 0., 7., .95, 2.], [1., 2., 8., 2., .97, 2.],
                             [1., 4., 8., 2., .96, 2.]]])
        decoded = decode(raw, 8, end2end=True)[0]
        torch.testing.assert_close(decoded, raw[0, [1, 0]])
        with self.assertRaisesRegex(ValueError, "Positive area"):
            coco_bbox_report([decoded], [torch.tensor([[2., 1., 2., 8., 2.]])], LABELS)
        raw[0, 0, 1] = float("nan")
        with self.assertRaisesRegex(ValueError, "Nonfinite"):
            decode(raw, 8, end2end=True)

    def test_training_rates(self):
        cfg = profile("YOLOv8n")["source"]
        self.assertAlmostEqual(step_rate(cfg, 0, 540), 0.0001 / 54)
        self.assertAlmostEqual(step_rate(cfg, 5399, 540), 0.00001)
        for name, rate in (("YOLO11n", 1e-4), ("YOLO26n", 3e-4)):
            self.assertEqual(step_rate(profile(name)["source"], 2699, 270), rate)

    def test_environment_pins(self):
        requirements = pinned(ROOT / "requirements.txt")
        snapshot = pinned(ROOT / "constraints/windows-py311-cu118.txt")
        for name, expected in requirements.items():
            self.assertEqual(snapshot[name].split("+")[0], expected)
        self.assertEqual(set(requirements), {"numpy", "pillow", "psutil", "scipy", "torch",
                                             "torchvision", "ultralytics"})


class InitializationDataTests(unittest.TestCase):
    def test_disjoint_supervision_and_no_online_inputs(self):
        with TemporaryDirectory() as name:
            path = prepare(Path(name) / "source", example=True)
            data = load_source(path)
            self.assertEqual((len(data["train"]), len(data["validation"])), (16, 8))
            self.assertEqual({r["domain"] for r in data["validation"]}, {"clear"})
            self.assertEqual(len({r["scene_id"] for r in data["train"]}), 4)
            for field, value in [("role", "T"), ("role", "D"), ("domain", "0.01"),
                                 ("scene_id", data["train"][0]["scene_id"]),
                                 ("image_sha256", data["train"][0]["image_sha256"])]:
                with self.subTest(field=field, value=value):
                    bad = deepcopy(data)
                    bad["validation"][0][field] = value
                    bad["hashes"]["validation"] = identity(bad["validation"])
                    with self.assertRaises(ValueError):
                        validate(bad)
            with self.assertRaises(ValueError):
                validate(dict(data, example=False))
            with self.assertRaises(FileExistsError):
                prepare(path.parent, example=True)
            (path.parent / data["train"][0]["image"]).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Modified"):
                load_source(path)


if __name__ == "__main__":
    unittest.main()
