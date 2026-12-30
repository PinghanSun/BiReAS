"""BDD100K label mapping, revisit splits and evaluation calls on local test data."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from bireas.bdd100k import (DOMAINS, SCHEMA, allocate, annotations, domain, schedule,
                             stage_metrics, summarize, validate)
from bireas.datasets import identity
from bireas.experiment_io import CLIENTS, LABELS, read, save
from bireas.training import configuration


def fixture():
    order = schedule(1001)
    rows = []
    for c, levels in order.items():
        for j in range(1, 9):
            for d in dict.fromkeys(levels[:j]):
                rows.append(dict(client=c, stage=j, domain=d, metrics={"AP50_95": (90 - j) / 100}))
    return dict(rows=rows, order=order, schema=SCHEMA, scope="revisit")


class BDDTests(unittest.TestCase):
    def test_label_mapping(self):
        self.assertEqual(domain(dict(timeofday="night", weather="rainy")), "night")
        self.assertEqual(domain(dict(timeofday="daytime", weather="foggy")), "adverse")
        objects = [dict(category=k, box2d=dict(x1=0, y1=0, x2=1280, y2=720))
                   for k in ("traffic sign", "motor", "bike")]
        boxes = annotations(dict(frames=[dict(objects=objects)]))
        self.assertEqual([x["box"] for x in boxes], [[6, .5, .5, 1, 1], [7, .5, .5, 1, 1]])

    def test_revisit_registry(self):
        rows = [dict(domain=d, resource_id=d+str(j), image=d+str(j), image_sha256=d+str(j),
                     scene_id=d+str(j)) for d in DOMAINS for j in range(40)]
        order, selected = allocate(rows, rows[:1], 1001)
        self.assertEqual((order, selected), allocate(rows[::-1], rows[:1], 1001))
        self.assertNotIn(rows[0]["image"], {r["image"] for r in selected})
        doc = dict(dataset="BDD100K", schema=SCHEMA, part="train", labels=LABELS,
                   records=selected, client_order=order, seed=1001, example=False,
                   records_hash=identity(selected), partition="bdd100k-v1")
        validate(doc, "train")
        for method in ("BiReAS", "NoHandoff"):
            cfg, recipe, size = configuration(doc, method, "cpu")
            self.assertEqual((cfg["randomization"]["dataset"], recipe["name"], size),
                             ("BDD100K", method, 1280))
        order["C1"].reverse()
        with self.assertRaises(ValueError):
            validate(doc, "train")

    def test_metrics(self):
        r = fixture()
        self.assertEqual(len(r["rows"]), 104)
        for row in r["rows"]:
            if row["stage"] == 8 and row["domain"] == r["order"][row["client"]][-1]:
                row["metrics"]["AP50_95"] = 0
        result = stage_metrics(r)
        self.assertIsNone(result[0]["af_pp"])
        self.assertAlmostEqual(result[-1]["af_pp"], 6)
        self.assertAlmostEqual(result[-1]["bwt_pp"], -6)
        self.assertEqual(result[-1]["current_map_pct"], 0)
        r["rows"].pop()
        with self.assertRaises(ValueError):
            stage_metrics(r)

    def test_transfer(self):
        rows = [dict(stage=j, client=c, domain="all", metrics={"AP50_95": .25})
                for c in CLIENTS for j in range(1, 5)]
        r = dict(rows=rows, order={c: list(DOMAINS) for c in CLIENTS}, schema=SCHEMA, scope="transfer")
        self.assertEqual(stage_metrics(r)[-1]["transfer_map_pct"], 25)
        rows[-1] = rows[0]
        with self.assertRaises(ValueError):
            stage_metrics(r)

    def test_pairing(self):
        with TemporaryDirectory() as folder:
            paths = [Path(folder)/f"{m}.json" for m in ("BiReAS", "NoHandoff")]
            for path in paths:
                r = dict(fixture(), detector="YOLOv8n", dataset="BDD100K", method=path.stem,
                         seed=1001, example=False, score_units="fraction", evaluation_device="cpu",
                         evaluation_batch_size=1, evaluation_threads=2, image_size=1280, batch=4,
                         epochs=100, views="formal_four_v1", partition="bdd100k-v1",
                         base="same", test_hash="test", train_hash="train")
                save(path, r)
            args = SimpleNamespace(reports=paths, output=Path(folder)/"summary.json", expect_seeds=[1001])
            summarize(args)
            stats = read(args.output)["paired"]["BiReAS minus NoHandoff"]
            self.assertEqual(stats["revisit_current"]["delta_pp"], 0)
            save(paths[-1], dict(r, evaluation_batch_size=2))
            with self.assertRaises(ValueError):
                summarize(args)

    def test_saved_run_dispatch(self):
        from unittest.mock import patch, MagicMock
        from bireas.benchmark import evaluate_run, CONTEXT
        from bireas.experiment_io import file_hash
        with TemporaryDirectory() as root:
            folder = Path(root)
            save(folder / "excluded.json", [])
            for mode, n in (("transfer", 4), ("revisit", 8)):
                order = {c: ds[:n] for c, ds in schedule(1001).items()}
                info = dict(schema="bireas.run.v1", status="complete", requested_stages=n,
                            stages=[], method="BiReAS", client_order=order, seed=1001,
                            dataset="BDD100K" if n == 8 else "ACDC", example=False,
                            partition="bdd100k-v1" if n == 8 else "frozen", batch=4, epochs=100,
                            train_hash="split", source_hash=None, views="formal_four_v1",
                            detector="YOLOv8n", base="base", image_size=1280,
                            excluded_sha256=file_hash(folder / "excluded.json"))
                contexts = {}
                for j in range(1, n + 1):
                    files = []
                    for c in CLIENTS:
                        p = folder / f"{c}-{j}.pt"
                        p.write_bytes(b"test")
                        files.append(dict(path=p.name, sha256=file_hash(p)))
                        contexts[p.name] = dict(context=dict({k: info[k] for k in CONTEXT},
                                                client=c, stage=j, domain=order[c][j - 1]))
                    info["stages"].append(dict(stage=j, files=files))
                save(folder / "run.json", info)
                val = dict(partition="bdd100k-v1", records=[dict(domain=d, image_sha256=d, scene_id=d)
                                    for d in (*DOMAINS, "reserved")])
                with patch("bireas.bdd100k.validate"), patch("bireas.benchmark.read_bundle",
                        side_effect=lambda p, expected: contexts[p.name]), patch(
                        "bireas.benchmark.load_deployment", return_value=(MagicMock(), None)), patch(
                        "bireas.benchmark.evaluate_domain", return_value={"AP50_95": .5}) as score:
                    report = evaluate_run(folder, val, folder / "val.json", SimpleNamespace(device="cpu"),
                                          1, protocol=mode)
                    self.assertEqual(score.call_count, 16 if n == 4 else 104)
                    self.assertEqual(len(score.call_args.args[0].records), 5 if n == 4 else 1)
                    self.assertEqual(len(stage_metrics(dict(report, schema=SCHEMA))), n)
