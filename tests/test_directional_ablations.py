"""Check one-way state reuse on both datasets and all three detectors."""
from types import SimpleNamespace
import unittest

from bireas.ablations import audit_policy
from bireas.config import DEV_ONLY, validate_config
from bireas.proposals import ProposalFactory
from bireas.protocols import check_schedule
from bireas.search import ARMS, SearchFactory
from bireas.training import configuration


CASES = (
    ("ConfigToPeer", "config_to_peer", "configuration", "collaboration"),
    ("PeerToConfig", "peer_to_config", "collaboration", "configuration"),
)


class DirectionalTests(unittest.TestCase):
    def test_directional_profiles(self):
        for dataset in ("ACDC", "ControlledFog"):
            for detector in ("YOLOv8n", "YOLO11n", "YOLO26n"):
                for seed in range(1001, 1006):
                    doc = dict(dataset=dataset, seed=seed, partition="frozen", example=False)
                    main, _, _ = configuration(doc, "BiReAS", "cpu", architecture=detector)
                    for name, mode, source, target in CASES:
                        with self.subTest(dataset=dataset, detector=detector, seed=seed, name=name):
                            cfg, recipe, size = configuration(doc, name, "cpu", architecture=detector)
                            handoff = {"source": source, "target": target}
                            self.assertEqual(size, 1280)
                            self.assertEqual(cfg, dict(main, ablation=mode, handoff=handoff))
                            self.assertEqual(recipe["handoff"], handoff)
                            check_schedule(cfg, doc, 4)

    def test_direction_matches_method(self):
        doc = dict(dataset="ACDC", seed=1001, example=False)
        for name, mode, source, target in CASES:
            cfg, _, _ = configuration(doc, name, "cpu")
            for change in (dict(ablation="none"), dict(handoff=None),
                           dict(handoff={"source": target, "target": source})):
                with self.subTest(name=name, change=change), self.assertRaises(ValueError):
                    validate_config(dict(cfg, **change))

    def test_method_scope(self):
        doc = dict(dataset="ACDC", seed=1001, example=False)
        cfg, _, _ = configuration(doc, "BiReAS", "cpu")
        for name, mode, _, _ in CASES:
            with self.assertRaisesRegex(ValueError, "BiReAS method"):
                validate_config(dict(cfg, method="serial", ablation=mode))
            with self.assertRaisesRegex(ValueError, "BDD100K"):
                configuration(dict(doc, dataset="BDD100K"), name, "cpu")
            selected, _, _ = configuration(doc, name, "cpu")
            with self.assertRaisesRegex(ValueError, "four-stage"):
                validate_config(dict(selected, jetson={"stages": 4}))
        for mode in DEV_ONLY:
            with self.assertRaisesRegex(ValueError, "development run"):
                validate_config(dict(cfg, ablation=mode))

    def test_local_schedules(self):
        doc = dict(dataset="ACDC", seed=1001, partition="frozen", example=False)
        for name, *_ in CASES:
            cfg, _, _ = configuration(doc, name, "cpu")
            for stages in (1, 4):
                check_schedule(cfg, doc, stages)
            for invalid, stages in ((doc, 5), (dict(doc, seed=1006), 4),
                                    (dict(doc, partition="unknown"), 4),
                                    (dict(doc, partition="dirichlet-nan"), 4)):
                with self.assertRaises(ValueError):
                    check_schedule(cfg, invalid, stages)
            example = dict(doc, example=True, partition="example")
            quick, _, size = configuration(example, name, "cpu")
            check_schedule(quick, example, 4)
            self.assertEqual((size, quick["attempts"]), (96, 4))

    def test_handoff_selection_and_audit(self):
        doc = dict(dataset="ControlledFog", seed=1001, example=False)
        # Draw the first eligible parent in hash order, independent of RNG state.
        first = SimpleNamespace(integers=lambda count: 0)
        for name, mode, source, target in CASES:
            cfg, _, _ = configuration(doc, name, "cpu")
            for parent, child, permitted in ((source, target, True), (target, source, False)):
                with self.subTest(name=name, parent=parent, child=child):
                    leader = SimpleNamespace(state=SimpleNamespace(hash="a"), family=parent,
                                             utility=1, from_stage_revision=True)
                    same = SimpleNamespace(state=SimpleNamespace(hash="b"), family=child,
                                           utility=0, from_stage_revision=True)
                    entry = SimpleNamespace(state=SimpleNamespace(hash="entry"), family="incumbent",
                                            utility=0, from_stage_revision=False)
                    archive = SimpleNamespace(items={"a": leader, "b": same, "entry": entry}, incumbent="entry")
                    expected = leader if permitted else same
                    factory = SearchFactory(cfg, None, None, policy=ARMS["full"], report=lambda event: None)
                    self.assertIs(factory._parent(archive, child, first), expected)
                    self.assertEqual(factory.handoffs, {child} if permitted else set())
                    # Subsequent slots use tournament selection under the same direction rule.
                    self.assertIs(factory._parent(archive, child, first), expected)
                    self.assertIs(ProposalFactory(cfg, None, None)._parent(archive, child, first), expected)
                    action = dict(attempt=1, status="complete", no_gap=False, no_gain=False,
                                  decision="cold", kind="add" if child == "collaboration" else "fresh",
                                  parent_from_stage_revision=True, parent_family=parent, child_family=child,
                                  cross_family_parent=True, packages=[])
                    if permitted:
                        self.assertEqual(audit_policy([action], mode)[mode], 1)
                    else:
                        with self.assertRaisesRegex(ValueError, "forbidden direction"):
                            audit_policy([action], mode)
                    with self.assertRaisesRegex(ValueError, "forbidden direction"):
                        audit_policy([action], "no_handoff")
