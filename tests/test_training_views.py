"""Check the fitting schedule, transformed pixels and independent evaluation paths."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image
import torch

from bireas.augmentation import view_for
from bireas.data import DetectionBatches, detection_record_batch
from bireas.datasets import example, load_registry
from bireas.experiment_io import file_hash
from bireas.training import batches, configuration
from bireas.training_views import CYCLE, POLICY, appearance, parameters


class TrainingViewTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        img = self.root / "pattern.png"
        rng = np.random.default_rng(641)
        Image.fromarray(rng.integers(0, 256, size=(48, 96, 3), dtype=np.uint8)).save(img)
        self.record = dict(image=img.name, image_sha256=file_hash(img), role="D", domain="night",
                           view_origin=0, boxes=[[1, .4, .5, .2, .2]], resource_id="fixed")

    def test_four_view_cycle_and_order(self):
        self.assertEqual(CYCLE, ("original", "geometric", "photometric", "degradation"))
        for origin in range(4):
            sequence = [view_for("example", 1001, epoch, POLICY, origin=origin)
                        for epoch in range(8)]
            self.assertEqual(sequence, list((CYCLE * 3)[origin:origin + 8]))
        split = DetectionBatches([self.record], self.root, 96, 1, POLICY, 1001)
        first = []
        for epoch, name in enumerate(CYCLE):
            result = split.with_epoch(epoch, 1001)[0]
            expected = detection_record_batch(self.record, self.root, 96, view=name)
            self.assertTrue(torch.equal(result["img"], expected["img"]))
            self.assertTrue(torch.equal(result["bboxes"], expected["bboxes"]))
            self.assertTrue(torch.equal(result["img"], split.with_epoch(epoch + 4, 1001)[0]["img"]))
            first.append(result)
        for result in first[1:]:
            self.assertFalse(torch.equal(first[0]["img"], result["img"]))
            self.assertTrue(torch.equal(first[0]["img"][:, :, :24], result["img"][:, :, :24]))
        self.assertFalse(torch.equal(first[0]["bboxes"], first[1]["bboxes"]))
        for result in first[2:]:
            self.assertTrue(torch.equal(first[0]["bboxes"], result["bboxes"]))

    def test_blur_and_noise_are_replayable(self):
        rgb = np.random.default_rng(12).random((3, 48, 96), dtype=np.float32)
        original = rgb.copy()
        for name, sigma in (("noise_sigma", .015), ("blur_sigma_px", .75)):
            p = replace(parameters(self.record), mode=name, sigma=sigma)
            changed = appearance(rgb, "degradation", p)
            self.assertTrue(np.array_equal(changed, appearance(rgb, "degradation", p)))
            self.assertFalse(np.array_equal(original, changed))
            self.assertTrue(0 <= changed.min() <= changed.max() <= 1)
        self.assertTrue(np.array_equal(original, rgb))

    def test_no_augmentation_in_selection_audit_or_test(self):
        for role in ("V", "A", "T", "SOURCE_TRAIN"):
            for view in CYCLE[1:]:
                with self.assertRaises(ValueError):
                    detection_record_batch(dict(self.record, role=role), self.root, 96, view=view)

    def test_native_and_baselines_use_the_same_policy(self):
        out = self.root / "example"
        example(out, "ACDC", 1001)
        doc = load_registry(out / "train.json", "train")
        for method in ("BiReAS", "DPFL", "DCFCL", "DeModCL", "pFedDIL"):
            cfg, _, size = configuration(doc, method, "cpu")
            data = batches(doc, out, "C1", 1, size, cfg, baseline=method != "BiReAS")
            self.assertEqual(data.D.batches.view_policy, POLICY)
            self.assertIsNone(data.V.batches.view_policy)
            self.assertIsNone(data.A.batches.view_policy)
