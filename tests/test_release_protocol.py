"""Offline checks for training profiles, hardware costs, Jetson commands and report pairing."""
from copy import deepcopy
from dataclasses import asdict
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from bireas.checkpoints import specs_for
from bireas.config import load_config, validate_config
from bireas.experiment_io import CLIENTS, DOMAINS, ROOT, digest, file_hash, read, save
from bireas.jetson import cluster_config, settings, summarize, launch
from bireas.protocols import attach, check_schedule, load_costs
from bireas.runtime import RuntimeSpec
from bireas.training import configuration


class ProtocolTests(unittest.TestCase):
    def test_direct_profiles(self):
        files = sorted((ROOT / "configs").glob("BiReAS-*.json"))
        self.assertEqual(len(files), 7)
        for path in files:
            cfg = load_config(path)
            dataset = cfg["randomization"]["dataset"]
            bdd = dataset == "BDD100K"
            self.assertEqual(cfg["purpose"], "STANDARD")
            self.assertEqual(cfg["protocol"]["stages"], 8 if bdd else 4)
            self.assertFalse(cfg["meter"]["strict"])
            self.assertIsNone(load_costs(None, cfg, None, "BiReAS"))
            for seed in cfg["protocol"]["seeds"]:
                doc = dict(seed=seed, dataset=dataset, example=False,
                           partition="bdd100k-v1" if bdd else "frozen")
                check_schedule(cfg, doc, 8 if bdd else 4)
            if bdd:
                with self.assertRaises(ValueError):
                    check_schedule(cfg, doc, 4)

    def test_numeric_limits(self):
        cfg, _, _ = configuration(dict(dataset="ACDC", example=False, seed=1001), "BiReAS", "cpu")
        for group, key, value in (("working_memory", "process_bytes", 0),
                                  ("device_limits", "peak_process_ram_bytes", None),
                                  ("storage", "checkpoint_bytes", -1),
                                  ("protocol", "partitions", "frozen"),
                                  ("protocol", "image_size", 96),
                                  ("estimates", "feedback_W", float("nan")),
                                  ("fitting", "stage_epochs", False)):
            changed = deepcopy(cfg)
            changed[group][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_config(changed)

    def test_bad_inputs(self):
        doc = dict(seed=1001, dataset="ACDC", partition="frozen", example=False)
        cfg, _, _ = configuration(doc, "BiReAS", "cpu")
        for change in (dict(seed=-1), dict(seed=True), dict(seed=1001.0), dict(partition=None),
                       dict(dataset="ControlledFog"), dict(example=True), dict(partition="dirichlet-0")):
            with self.subTest(change=change), self.assertRaises(ValueError):
                check_schedule(cfg, dict(doc, **change), 4)
        for key in ("fit_batch_size", "evaluation_batch_size"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_config(dict(cfg, **{key: 0}))
        broken = deepcopy(cfg)
        del broken["storage"]["checkpoint_bytes"]
        with self.assertRaises(ValueError):
            validate_config(broken)

    def test_optional_cost_measurements(self):
        doc = dict(seed=1001, dataset="ACDC", partition="frozen", example=False)
        cfg, _, _ = configuration(doc, "BiReAS", "cpu")
        rt = RuntimeSpec(**cfg["runtime"]).identity()
        rt.pop("seed")
        specs = specs_for("YOLOv8n", "detector")
        bundle = {"specs": [asdict(p) for p in specs]}
        row = dict(evaluation_W=.2, evaluation_F=1, fit_step_W=.1, fit_step_F=1, peak_additional_bytes=1)
        data = dict(runtime_hash=digest(rt), status="coverage_complete", unknown_operators={},
                    base_sha256="detector", execution="cpu", port_interfaces=bundle["specs"],
                    counting_convention=cfg["flop_meter"], overrides={}, models={"sample":row},
                    admission_safety=cfg["calibration"]["admission_safety"])
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "cost.json"
            for fields in (dict(runtime_hash="other"), dict(unknown_operators={"op":1}),
                           dict(base_sha256="other"), dict(port_interfaces=[]), dict(models={}),
                           dict(models={"sample":dict(row, fit_step_F=-1)}),
                           dict(models=[row]), dict(models={"sample":None}),
                           dict(execution=""), dict(component_model={"base":{}}),
                           dict(feedback_W=-1, search_close_W=.5), dict(search_close_W=.5)):
                save(path, dict(data, **fields))
                original = deepcopy(cfg)
                with self.subTest(fields=fields), self.assertRaises(ValueError):
                    load_costs(path, cfg, bundle, "BiReAS")
                self.assertEqual(cfg, original)
            save(path, dict(data, feedback_W=.2, search_close_W=.1))
            profile = load_costs(path, cfg, bundle, "BiReAS")
            self.assertTrue(cfg["meter"]["strict"])
            self.assertEqual(cfg["cost_profile"], file_hash(path))
            self.assertEqual(cfg["estimates"]["feedback_W"], .2)
            backend = SimpleNamespace(identity="detector", execution="cpu", specs=specs)
            attach(backend, cfg, profile)
            self.assertIs(backend.cost_profile, profile)
            backend.execution = "different"
            with self.assertRaises(ValueError):
                attach(backend, cfg, profile)

    def test_device_matrix(self):
        for dataset, seconds in (("ACDC",[50,70]), ("ControlledFog",[165,230])):
            for method in ("BiReAS","Serial"):
                for limit, w in zip(("tight","standard"), seconds):
                    doc = dict(seed=1008, dataset=dataset, partition="dirichlet-1",example=False)
                    cfg, recipe, size = settings(doc,method,limit)
                    validate_config(cfg)
                    self.assertEqual((recipe["name"],size,cfg["fit_batch_size"]), (method,640,8))
                    self.assertEqual(cfg["runtime"]["family"], "jetson_orin")
                    self.assertEqual(cfg["protocol"]["image_size"], size)
                    self.assertEqual(cfg["protocol"]["seeds"], list(range(1001, 1009)))
                    with self.assertRaises(ValueError):
                        settings(dict(doc, partition="frozen"), method, limit)
                    self.assertEqual(cfg["budgets"]["search"]["W"], w)
                    self.assertEqual(cfg["features"]["scales"]["remaining_W"], w)
                    with self.assertRaises(ValueError):
                        settings(dict(doc,example=True),method,limit)

    def test_four_distinct_hosts(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"cluster.json"
            cfg=read(ROOT/"configs/jetson/cluster.example.json")
            for j,c in enumerate(CLIENTS,1):
                cfg["nodes"][c]["host"]=f"192.168.50.{j}"
            save(p,cfg)
            self.assertEqual(cluster_config(p),cfg)
            save(p, dict(cfg, cost_profile="relative.json"))
            with self.assertRaisesRegex(ValueError, "absolute"):
                cluster_config(p)
            save(p, cfg)
            with patch("bireas.jetson.subprocess.Popen") as popen:
                popen.return_value.poll.return_value=0
                popen.return_value.returncode=0
                launch(SimpleNamespace(cluster=p,name="check",method="Serial",limit="tight",timeout=10))
                self.assertEqual(popen.call_count,4)
                self.assertEqual([c.args[0][-1].split()[-1] for c in popen.call_args_list],list(CLIENTS))
            cfg["nodes"]["C3"]["host"]=cfg["nodes"]["C1"]["host"]
            save(p,cfg)
            with self.assertRaises(ValueError):
                cluster_config(p)

    def test_jetson_pairing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)
            args=SimpleNamespace(runs=[],reports=[],expect_seeds=[1001],output=root/"summary.json")
            for method in ("Serial","BiReAS"):
                folder=root/method
                doc=dict(seed=1001,dataset="ACDC",partition="frozen",example=False)
                cfg,_,_=settings(doc,method,"tight")
                info=dict(**doc,method=method,base="base",train_hash="split",protocol_id="same",
                          client_order={c:list(DOMAINS["ACDC"]) for c in CLIENTS},image_size=640,batch=8)
                save(folder/"run.json",dict(**info,config=cfg,status="complete"))
                rows=[]
                for j in range(1,5):
                    for k,c in enumerate(CLIENTS):
                        save(folder/f"stage-{j:02d}/{c}.latency.json",[dict(ms=[10.]*200)]*3)
                        save(folder/f"turn-{4*(j-1)+k+1}.json",dict(peak_rss_mib=800))
                        for domain in DOMAINS["ACDC"][:j]:
                            rows.append(dict(client=c,stage=j,current=DOMAINS["ACDC"][j-1],domain=domain,
                                metrics=dict(score_units="fraction",supported_classes=8,AP50=.4,AP50_95=.25)))
                report=dict(**info,schema="bireas.evaluation.v1",scope="trajectory",role="T",stages=4,
                       score_units="fraction",test_hash="test",evaluation_device="cpu",evaluation_threads=2,
                       evaluation_batch_size=1,run_sha256=file_hash(folder/"run.json"),
                       order=info["client_order"],rows=rows)
                save(folder/"test.json",report)
                args.runs.append(folder)
                args.reports.append(folder/"test.json")
            summarize(args)
            self.assertEqual(read(args.output)["paired_by_stage"][-1]["p95_ms"]["delta_ms"],0)
            args.output=root/"other.json"
            save(folder/"test.json",dict(report,evaluation_batch_size=2))
            with self.assertRaises(ValueError):
                summarize(args)
