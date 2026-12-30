"""Stage metrics and paired comparisons for generated reports with known scores."""
import csv
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from bireas.analysis import paired, summarize, trajectory
from bireas.experiment_io import CLIENTS, DOMAINS, save


def report(seed=1001, name="BiReAS", gap=0):
    domains = list(DOMAINS["ACDC"])
    rows = []
    for i, owner in enumerate(CLIENTS):
        for stage in range(1, 5):
            for first, domain in enumerate(domains[:stage], 1):
                value = 0.7 - (stage - first) * 0.1 - 0.01 * i - gap
                rows.append(dict(client=owner, stage=stage, current=domains[stage - 1], domain=domain,
                                 metrics=dict(score_units="fraction", supported_classes=4,
                                              AP50=value + 0.1, AP50_95=value)))
    return dict(schema="bireas.evaluation.v1", scope="trajectory", role="T", score_units="fraction",
                seed=seed, dataset="ACDC", detector="YOLOv8n", stages=4, rows=rows, example=True,
                method=name, order={c: domains for c in CLIENTS}, train_hash=str(seed), test_hash="fixed",
                partition="example", image_size=96, epochs=4, base="shared", batch=4, views="example",
                evaluation_device="cpu", evaluation_batch_size=1, evaluation_threads=2)


class ReportingTests(unittest.TestCase):
    def test_client_macro_and_retention(self):
        scores = trajectory(report())
        self.assertIsNone(scores[0]["af_pp"])
        self.assertIsNone(scores[0]["bwt_pp"])
        self.assertIsNone(scores[0]["past_map_pct"])
        last = scores[-1]
        for k, expected in dict(seen_map50_pct=63.5, seen_map_pct=53.5, current_map_pct=68.5,
                                past_map_pct=48.5, worst_client_map_pct=52, af_pp=20, bwt_pp=-20).items():
            self.assertAlmostEqual(last[k], expected)
        altered = report()
        for r in altered["rows"]:
            if r["stage"] == 4:
                r["metrics"]["AP50_95"] = 0.8
        self.assertEqual(trajectory(altered)[-1]["af_pp"], 0)
        self.assertGreater(trajectory(altered)[-1]["bwt_pp"], 0)

    def test_pairing_intervals_and_undefined_cases(self):
        self.assertIsNone(paired([])["delta_pp"])
        self.assertIsNone(paired([1.0])["sd_pp"])
        self.assertIsNone(paired([1.0, 1.0])["p_t"])
        result = paired([1, 2, 3, 4, 5])
        self.assertEqual(result["delta_pp"], 3)
        self.assertAlmostEqual(result["p_sign_flip"], 0.0625)
        self.assertAlmostEqual(result["low95_pp"], 1.0367568385, places=6)
        self.assertAlmostEqual(result["high95_pp"], 4.9632431615, places=6)

    def test_reject_leakage_missing_or_duplicate_cells(self):
        base = report()
        for overrides in (
            dict(role="V"),
            dict(scope="single_deployment"),
            dict(stages=3),
            dict(rows=base["rows"][:-1]),
            dict(rows=base["rows"] + base["rows"][:1]),
        ):
            with self.assertRaises(ValueError):
                trajectory({**base, **overrides})
        altered = deepcopy(base)
        altered["rows"][0]["metrics"]["AP50_95"] = float("nan")
        with self.assertRaises(ValueError):
            trajectory(altered)

    def test_evaluation_settings_present_and_valid(self):
        for key, invalid in [("evaluation_device", [None, "gpu", "cuda:-1", ""]),
                             ("evaluation_batch_size", [0, True, "1", 1.5]),
                             ("evaluation_threads", [0, False, -1, "2"])]:
            data = report()
            del data[key]
            with self.assertRaisesRegex(ValueError, key):
                trajectory(data)
            for value in invalid:
                with self.subTest(key=key, value=value), self.assertRaisesRegex(ValueError, key):
                    trajectory({**data, key: value})

    def test_reject_mixed_evaluation_conditions_across_methods_and_seeds(self):
        with TemporaryDirectory() as name:
            a, b, out = (Path(name) / s for s in ("a.json", "b.json", "out"))
            save(a, report())
            for field, changed in (("evaluation_device", "cuda:0"), ("evaluation_batch_size", 2),
                                   ("evaluation_threads", 4)):
                for other in (report(name="DPFL"), report(seed=1002)):
                    save(b, {**other, field: changed})
                    with self.subTest(field=field), self.assertRaisesRegex(ValueError, field):
                        summarize([a, b], out)
                    self.assertFalse(out.exists())

    def test_matching_and_export(self):
        with TemporaryDirectory() as name:
            base = Path(name)
            a, b, out = base / "full.json", base / "dpfl.json", base / "tables"
            save(a, report())
            save(b, dict(report(name="DPFL", gap=.02), train_hash="unmatched"))
            with self.assertRaises(ValueError):
                summarize([a, b], out)
            with self.assertRaises(ValueError):
                summarize([a, a], out)
            save(b, report(name="DPFL", gap=.02))
            with self.assertRaises(ValueError):
                summarize([a, b], out, expected=[1001, 1002])
            summarize([a, b], out)
            with (out / "paired.csv").open(encoding="utf-8", newline="") as stream:
                rows = list(csv.DictReader(stream))
            row = next(r for r in rows if r["metric"] == "seen_map_pct" and r["stage"] == "4")
            self.assertAlmostEqual(float(row["delta_pp"]), 2)
            self.assertEqual(row["pairs"], "1")
            self.assertEqual(row["evaluation_device"], "cpu")
            self.assertEqual(row["evaluation_batch_size"], "1")
            self.assertEqual(row["evaluation_threads"], "2")
            self.assertEqual(row["low95_pp"], "")
