"""Check the bundled deployment and how the first search proposal uses it."""

import json
import math
import unittest
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import torch

from bireas import run_stage
from bireas.actions import Proposal
from bireas.baselines import METHODS
from bireas.cache import PackageCache
from bireas.config import load_config
from bireas.handoff import initialize_add
from bireas.resources import Cost, Ledger
from bireas.state import Package, PortSpec, State
from bireas.undo import Undo
from infer import PORTS, WEIGHT, load

ROOT = Path(__file__).resolve().parents[1]


class StopBeforeFit(Exception):
    """Stop at the first proposal, before fitting starts."""


class ReleaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.meta = json.loads(WEIGHT.with_suffix(".json").read_text(encoding="utf-8"))
        cls.bundle = torch.load(WEIGHT, map_location="cpu", weights_only=True)
        cls.state = State.read(cls.bundle["state"], cls.bundle["deployed"])

    def test_deployment(self):
        self.assertEqual(self.meta["file"], WEIGHT.name)
        self.assertEqual(self.meta["sha256"], sha256(WEIGHT.read_bytes()).hexdigest())
        self.assertEqual(self.meta["deployed_state"], self.state.hash)
        self.assertEqual(self.meta["ports"], list(PORTS))
        self.assertEqual(self.meta["peer_packages"], len(self.state.C))
        self.assertEqual(set(self.bundle["packages"]), set(self.state.C))
        for key, wire in self.bundle["packages"].items():
            self.assertEqual(Package.read(wire).hash, key)
        model, labels = load()
        self.assertFalse(model.training)
        self.assertEqual(self.meta["labels"], list(labels))

    def test_baseline_names_and_stage_settings(self):
        self.assertEqual(set(METHODS), {"DPFL", "DCFCL", "DeModCL", "pFedDIL"})
        for dataset in ("ACDC", "ControlledFog"):
            cfg = load_config(ROOT / "configs" / f"BiReAS-YOLOv8n-{dataset}.json")
            self.assertEqual(cfg["method"], "bireas")
            self.assertEqual(cfg["randomization"]["dataset"], dataset)
            self.assertEqual(cfg["attempts"], 16)

    def test_stage_accepts_packaged_state(self):
        cfg = load_config(ROOT / "configs" / "BiReAS-YOLOv8n-ACDC.json")
        interfaces = [PortSpec(**spec) for spec in self.bundle["specs"]]
        cache = PackageCache(cfg["cache_bytes"], interfaces)
        for key, wire in self.bundle["packages"].items():
            item = Package.read(wire)
            cache.put(key, wire, now=item.available)
        ledger = Ledger(Cost(**cfg["budgets"]["search"]), Cost(**cfg["budgets"]["release"]))
        events = []
        # The first proposal only needs an initial score to populate the archive.
        stub = SimpleNamespace(evaluate=lambda *args: (0.0, None))
        data = SimpleNamespace(D=SimpleNamespace(client="C1", stage=4, domain="ACDC",
                                                 batches=(None,)), V=None)

        def first_proposal(archive, count):
            self.assertEqual(count, 0)
            self.assertEqual(archive.champion.state.hash, self.state.hash)
            self.assertEqual(set(cache.keys()), set(self.state.C))
            raise StopBeforeFit

        with self.assertRaises(StopBeforeFit):
            run_stage(SimpleNamespace(identity="YOLOv8n"), self.state, data, cache,
                      SimpleNamespace(cache=cache), ledger, cfg, evaluator=stub,
                      proposal_provider=first_proposal, owner="C1", report=events.append)
        self.assertEqual(events[0]["name"], "full_cp_undo_v1")
        self.assertIn("stage", {e["event"] for e in events})

    def test_handoff_and_direct_undo(self):
        key = self.state.C[-1]
        old = replace(self.state, C=self.state.C[:-1], beta=self.state.beta[:-1])
        new = replace(old, C=old.C + (key,), beta=old.beta + ((key, 0.0),))
        proposal = Proposal(old.hash, "add", 1, Cost(1), add=key)
        child = initialize_add(old, new, proposal)
        self.assertEqual(child.phi, old.phi)
        self.assertEqual(child.beta[:-1], old.beta)
        self.assertAlmostEqual(dict(child.beta)[key], -math.log(4))
        undo = Undo()
        undo.observe(child.hash, "add", key, -0.25)
        self.assertEqual(undo.correct(child.hash, "remove", key, 0.01), (0.25, True))
        self.assertEqual(undo.correct(old.hash, "remove", key, 0.01), (0.01, False))


if __name__ == "__main__":
    unittest.main()
