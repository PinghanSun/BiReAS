"""Four physical clients, direct peer exchange and file-backed stage barriers."""
from dataclasses import asdict
import hashlib
import ipaddress
import json
import math
import os
from pathlib import Path
import re
import secrets
import shlex
from statistics import mean, median
import subprocess
import tempfile
import threading
import time

from .experiment_io import CLIENTS, ROOT, WEIGHTS, digest, file_hash, read, save

PROTOCOL = ROOT / "configs/jetson/protocol.json"


def cluster_config(path):
    cfg = read(path)
    nodes = cfg["nodes"]
    if set(nodes) != set(CLIENTS):
        raise ValueError("Map exactly C1 through C4")
    hosts = set()
    for node in nodes.values():
        ip = ipaddress.IPv4Address(node["host"])
        if (ip.is_link_local or ip.is_multicast or not ip.is_private or ip.is_loopback or ip.is_unspecified or ip.is_reserved
                or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.@-]*", node["ssh"])
                or type(node["port"]) is not int or not 1 <= node["port"] <= 65535):
            raise ValueError("Use private peer addresses, SSH aliases and valid TCP ports")
        hosts.add(ip)
    if len(hosts) != 4 or len({v["ssh"] for v in nodes.values()}) != 4:
        raise ValueError("Each client needs a different board")
    for k in ("project", "python", "train", "shared"):
        if not isinstance(cfg[k], str) or not cfg[k].startswith("/"):
            raise ValueError(f"Use an absolute Linux path for {k}")
    if "cost_profile" in cfg:
        path = cfg["cost_profile"]
        if not isinstance(path, str) or not path.startswith("/"):
            raise ValueError("Use an absolute Linux path for the optional cost profile")
    return cfg


def launch(args):
    cluster = cluster_config(args.cluster)
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", args.name):
        raise ValueError("Use a fresh run name without directory components")
    request = dict(cluster=cluster, method=args.method, limit=args.limit, name=args.name,
                   nonce=secrets.token_hex(16), token=secrets.token_hex(32),
                   protocol=file_hash(PROTOCOL), weights=file_hash(WEIGHTS))
    processes = {}
    try:
        for owner in CLIENTS:
            remote = shlex.join([cluster["python"], "-B", cluster["project"] + "/jetson.py", "worker", owner])
            cmd = ["ssh", "-T", "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
                   "-o", "ConnectTimeout=15", cluster["nodes"][owner]["ssh"], remote]
            p = processes[owner] = subprocess.Popen(cmd, stdin=subprocess.PIPE)
            p.stdin.write((json.dumps(request) + "\n").encode())
            p.stdin.close()
        deadline = time.monotonic() + args.timeout
        while any(p.poll() is None for p in processes.values()):
            if any(p.poll() not in (None,0) for p in processes.values()):
                raise RuntimeError("A board disconnected or failed. Inspect the shared markers.")
            if time.monotonic() > deadline:
                raise TimeoutError("Cluster job exceeded the launcher timeout")
            time.sleep(1)
        failed = {c: p.returncode for c, p in processes.items() if p.returncode}
        if failed:
            raise RuntimeError(f"Inspect failed nodes and run markers: {failed}")
    finally:
        for p in processes.values():
            if p.poll() is None:
                p.terminate()
                p.wait(timeout=15)


def settings(doc, method, limit):
    from .training import configuration
    protocol = read(PROTOCOL)
    if (doc["example"] or doc["dataset"] not in protocol["stage_seconds"]
            or doc["seed"] not in protocol["seeds"] or method not in protocol["methods"]
            or doc["partition"] not in ("frozen", "dirichlet-1")):
        raise ValueError("Expected a frozen or independent alpha=1 four-stage Jetson split")
    cfg, recipe, _ = configuration(doc, method, protocol["device"], architecture=protocol["detector"])
    if limit not in protocol["stage_seconds"][doc["dataset"]]:
        raise ValueError("Unknown Jetson time limit")
    seconds = protocol["stage_seconds"][doc["dataset"]][limit]
    cfg["budgets"]["search"]["W"] = cfg["features"]["scales"]["remaining_W"] = seconds
    cfg["runtime"]["family"] = protocol["family"]
    cfg["working_memory"].update(process_bytes=protocol["device_limits"]["peak_process_ram_bytes"],
                                 minimum_free_bytes=protocol["minimum_free_bytes"],
                                 cuda_bytes=protocol["device_limits"]["cuda_peak_allocated_bytes"])
    cfg["protocol"].update(image_size=protocol["image_size"], seeds=protocol["seeds"],
                           partitions=["frozen", "dirichlet-1"])
    cfg.update(jetson=protocol, limit=limit, fit_batch_size=protocol["train_batch"],
               evaluation_batch_size=protocol["inference_batch"], device_limits=protocol["device_limits"],
               deployment={"mode": "jetson_live"}, report_measurement_sessions=protocol["latency"]["sessions"])
    from .config import validate_config
    from .protocols import check_schedule
    validate_config(cfg)
    check_schedule(cfg, doc, protocol["stages"])
    return cfg, recipe, protocol["image_size"]


def await_files(root, names, timeout):
    end = time.monotonic() + timeout
    while True:
        errors = list(root.glob("failed-*.json"))
        if errors:
            raise RuntimeError(f"Four-device job interrupted: {errors[0].name}")
        if all((root / n).is_file() for n in names):
            return
        if time.monotonic() >= end:
            raise TimeoutError(f"Timed out waiting for {names}")
        time.sleep(.25)


def timed_requests(checkpoint, inputs, runtime, spec):
    """Time preprocessing, device transfers, inference and postprocessing after image decoding."""
    import numpy as np
    import torch
    from PIL import Image
    from .checkpoints import load_deployment
    from .postprocess import decode
    model, labels = load_deployment(checkpoint)
    model = model.to(runtime.device).eval()
    size = model.input_size
    if size != 640:
        raise ValueError("Jetson deployment must use 640 pixels")
    samples = []
    with torch.no_grad():
        for session in range(spec["sessions"]):
            durations = []
            for j in range(spec["warmup"] + spec["timed_requests"]):
                image = inputs[(session * spec["timed_requests"] + j) % len(inputs)]
                with Image.open(image) as im:
                    rgb = im.convert("RGB")
                runtime.synchronize()
                start = time.perf_counter_ns()
                w, h = rgb.size
                scale = size / max(w, h)
                nw, nh = round(w * scale), round(h * scale)
                left, top = (size - nw) // 2, (size - nh) // 2
                x = torch.from_numpy(np.array(rgb, dtype=np.float32) / 255).permute(2, 0, 1)[None]
                x = torch.nn.functional.interpolate(x, (nh, nw), mode="bilinear", align_corners=False)
                x = torch.nn.functional.pad(x, (left, size-nw-left, top, size-nh-top), value=114/255)
                boxes = decode(model(runtime.batch(x)), len(labels), end2end=model.end2end)[0].cpu()
                runtime.synchronize()
                elapsed = (time.perf_counter_ns() - start) / 1e6
                del x, boxes
                rgb.close()
                if j >= spec["warmup"]:
                    durations.append(elapsed)
            samples.append(dict(ms=durations, median_ms=median(durations),
                                p95_ms=float(np.percentile(durations, 95))))
    return samples


def worker(owner, request):
    import resource
    import torch
    from .checkpoints import read_bundle
    from .datasets import exclusion_keys, load_registry
    from .protocols import code_hash, load_costs
    from .runtime import RuntimeSpec
    from .training import ClientLoop, batches, POLICY
    from .transport import PeerServer, PeerService, LiveExchange
    cluster = request["cluster"]
    root = Path(cluster["shared"]) / request["name"]
    nonce = request["nonce"]
    if not Path(cluster["shared"]).is_dir():
        raise ValueError("Mount the shared run directory before launching")
    if owner == "C1":
        root.mkdir(exist_ok=False)
        save(root / "request.json", dict(nonce=nonce))
    else:
        await_files(root, ["request.json"], 120)
    if read(root / "request.json")["nonce"] != nonce:
        raise ValueError("The shared output directory belongs to another launch")
    try:
        if file_hash(PROTOCOL) != request["protocol"] or file_hash(WEIGHTS) != request["weights"]:
            raise ValueError("Runner and boards differ in protocol or weights")
        train = Path(cluster["train"])
        doc = load_registry(train, "train")
        method, limit = request["method"], request["limit"]
        cfg, recipe, size = settings(doc, method, limit)
        p = cfg["jetson"]
        timeout = p["timeout"]
        torch.set_num_threads(p["threads"])
        runtime = RuntimeSpec(**cfg["runtime"])
        runtime.validate()
        model_name = Path("/proc/device-tree/model").read_text().rstrip("\x00")
        if "Orin Nano" not in model_name or not 7 <= torch.cuda.get_device_properties(0).total_memory / 2**30 <= 9:
            raise ValueError("The paper profile requires an Orin Nano 8 GB")
        uid = hashlib.sha256(Path("/proc/device-tree/serial-number").read_bytes()).hexdigest()
        bundle = read_bundle(WEIGHTS, expected="YOLOv8n")
        profile = load_costs(cluster.get("cost_profile"), cfg, bundle, method)
        accounting = cfg.get("cost_profile", "standard")
        software_hash = code_hash()
        info = dict(dataset=doc["dataset"], method=method, seed=doc["seed"], detector="YOLOv8n",
                    train_hash=doc["records_hash"], partition=doc["partition"], example=False,
                    image_size=size, batch=p["train_batch"], epochs=cfg["fitting"]["stage_epochs"],
                    views=POLICY, base=bundle["specs"][0]["base"],
                    protocol_id=f"jetson-{limit}-{accounting}-{request['protocol'][:12]}")
        for row in doc["records"]:
            if row["client"] == owner and file_hash(train.parent / row["image"]) != row["image_sha256"]:
                raise ValueError("Local image content changed")
        loop = ClientLoop(bundle, size, cfg, owners=(owner,), profile=profile)
        peers = dict(cluster["nodes"])
        local = peers.pop(owner)
        transport = cfg["transport"]
        token_env = transport["token_env"]
        os.environ[token_env] = request.pop("token")
        def live(client, cache, ledger, stage):
            return LiveExchange(client, cache, ledger, peers, token_env,
                                timeout=transport["timeout_seconds"], stage=stage)
        def barrier(label):
            await_files(root, [f"{label}-{c}.json" for c in CLIENTS], timeout)
        with tempfile.TemporaryDirectory(prefix="bireas-") as tmp:
            service = PeerService(owner, loop.servers[owner], token_env, tmp, transport["source_payload_quota"])
            with PeerServer((local["host"], local["port"]), service) as server:
                thread = threading.Thread(target=server.serve_forever, daemon=True)
                thread.start()
                try:
                    binding = digest([info, software_hash, cfg, doc["client_order"], runtime.identity(), recipe])
                    save(root / f"ready-{owner}.json", dict(board=uid, binding=binding, config=cfg))
                    barrier("ready")
                    ready = [read(root / f"ready-{c}.json") for c in CLIENTS]
                    if len({r["board"] for r in ready}) != 4 or any(r["binding"] != binding for r in ready):
                        raise ValueError("Four distinct boards on the same split and software stack are required")
                    for stage in range(1, 5):
                        idx = (stage-1)*4 + CLIENTS.index(owner)
                        if idx:
                            await_files(root, [f"turn-{idx}.json"], timeout)
                        directory = root / f"stage-{stage:02d}"
                        directory.mkdir(exist_ok=True)
                        split = batches(doc, train.parent, owner, stage, size, cfg)
                        paths = loop.run(stage, [split], directory, info, live=live, publish=service.publish)
                        save(root / f"turn-{idx+1}.json", dict(stage=stage, owner=owner,
                             sha256=file_hash(paths[0]), peak_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024))
                    await_files(root, ["turn-16.json"], timeout)
                finally:
                    server.shutdown()
                    thread.join()
            if service.ledger.violations()["search"]:
                raise RuntimeError("Peer serving budget exceeded")
            save(root / f"served-{owner}.json", dict(records=service.records, used=asdict(service.ledger.used["search"])))
        del loop, bundle, split
        torch.cuda.empty_cache()
        barrier("served")
        for stage in range(1, 5):
            folder = root / f"stage-{stage:02d}"
            images = [train.parent / r["image"] for r in doc["records"]
                      if (r["client"], r["stage"], r["role"]) == (owner, stage, "D")]
            sessions = timed_requests(folder / (owner+".pt"), images, runtime, p["latency"])
            save(folder / (owner+".latency.json"), sessions)
        save(root / f"done-{owner}.json", dict(runtime=runtime.identity()))
        barrier("done")
        if owner == "C1":
            save(root/"excluded.json", exclusion_keys(doc["records"]), compact=True)
            stages = []
            for j in range(1, 5):
                files = []
                for k,c in enumerate(CLIENTS):
                    turn = read(root / f"turn-{(j-1)*4+k+1}.json")
                    rel = f"stage-{j:02d}/{c}.pt"
                    if turn["owner"] != c or turn["stage"] != j or file_hash(root/rel) != turn["sha256"]:
                        raise ValueError("Incomplete stage export")
                    files.append(dict(path=rel, sha256=turn["sha256"]))
                stages.append(dict(stage=j, files=files))
            save(root/"run.json", dict(schema="bireas.run.v1", **info, config=cfg, recipe=recipe,
                 code_sha256=software_hash, registry_sha256=file_hash(train),
                 client_order=doc["client_order"], requested_stages=4, source_hash=None,
                 excluded_sha256=file_hash(root/"excluded.json"), weights_sha256=file_hash(WEIGHTS),
                 stages=stages, status="complete", threads=p["threads"], torch_version=str(torch.__version__)))
    except BaseException as exc:
        save(root / f"failed-{owner}.json", {"error": str(exc)})
        raise


def summarize(args):
    from .analysis import trajectory, evaluation_settings, paired
    if len(args.runs) != len(args.reports) or args.output.exists():
        raise ValueError("Supply one held-out report per run and a new output path")
    protocol = read(PROTOCOL)
    slots, splits, common = {}, {}, None
    for folder, report_path in zip(args.runs, args.reports, strict=True):
        info, report = read(folder/"run.json"), read(report_path)
        cfg = info["config"]
        if (report["run_sha256"] != file_hash(folder/"run.json") or info["status"] != "complete"
                or cfg["jetson"] != protocol or info["image_size"] != 640 or info["batch"] != 8
                or info["example"] or report["evaluation_batch_size"] != 1
                or any(info[k] != report[k] for k in ("protocol_id","train_hash","dataset","seed","base","method"))):
            raise ValueError("Incompatible Jetson evaluation or run identity")
        signature = [info["protocol_id"], info["base"], info["dataset"], info["partition"],
                     report["test_hash"], evaluation_settings(report), cfg["limit"]]
        if common is None:
            common = signature
        if common != signature:
            raise ValueError("Use a separate summary per dataset, partition type and time limit")
        seed, method = info["seed"], info["method"]
        if (seed,method) in slots or seed not in protocol["seeds"] or method not in protocol["methods"]:
            raise ValueError("Unexpected or duplicate seed/method")
        plan = [info["train_hash"],info["client_order"]]
        if splits.setdefault(seed,plan) != plan:
            raise ValueError("Unmatched training split")
        metrics = trajectory(report)
        stages = []
        for stage in range(1,5):
            medians, tails, memory = [], [], {}
            for k, c in enumerate(CLIENTS):
                samples = read(folder/f"stage-{stage:02d}/{c}.latency.json")
                if len(samples) != 3:
                    raise ValueError("Three sessions required")
                for sample in samples:
                    x = sorted(sample["ms"])
                    if len(x) != 200 or any(not math.isfinite(z) or z <= 0 for z in x):
                        raise ValueError("Require 200 finite positive request times per session")
                    medians.append(median(x))
                    tails.append(x[189]*.95+x[190]*.05)
                memory[c] = read(folder/f"turn-{4*(stage-1)+k+1}.json")["peak_rss_mib"]
            stages.append(dict(stage=stage, median_ms=mean(medians), p95_ms=mean(tails),
                               peak_rss_mib=memory, **metrics[stage-1]))
        slots[seed,method] = stages
    expected = sorted(args.expect_seeds)
    if (len(expected) != len(set(expected)) or
            set(slots) != {(k,m) for k in expected for m in protocol["methods"]}):
        raise ValueError("Pair BiReAS and Serial for each expected seed")
    stats = []
    for j in range(4):
        row = {"stage": j+1}
        for metric in ("seen_map_pct","median_ms","p95_ms"):
            diff = paired([slots[k,"BiReAS"][j][metric]-slots[k,"Serial"][j][metric] for k in expected])
            if metric.endswith("_ms"):
                diff = {key.replace("_pp","_ms"): val for key,val in diff.items()}
            row[metric] = diff
        stats.append(row)
    means = {method: [dict(stage=j+1, **{metric: mean(slots[k,method][j][metric] for k in expected)
                         for metric in ("seen_map_pct","median_ms","p95_ms")}) for j in range(4)]
             for method in protocol["methods"]}
    save(args.output, dict(dataset=common[2], limit=common[-1], protocol=common[0],
         means_by_stage=means, seeds=expected, seconds=protocol["stage_seconds"][common[2]][common[-1]],
         evaluation=common[-2], by_seed=[dict(seed=k,method=m,stages=v) for (k,m),v in sorted(slots.items())],
         difference="BiReAS minus Serial", units="percentage points and milliseconds",
         paired_by_stage=stats))


def split(args):
    """New seeded allocation with fixed roles and an independent T registry."""
    from .datasets import allocate, export_registry, load_registry, relative_image, exclusion_keys, ensure_disjoint
    from .experiment_io import new_directory
    train = load_registry(args.train, "train")
    test = load_registry(args.test, "test")
    if (train["dataset"] != test["dataset"] or train["partition"] != "frozen"
            or test["partition"] != "frozen" or train["example"] or test["example"]):
        raise ValueError("Start from matching frozen research registries")
    ensure_disjoint(exclusion_keys(train["records"]), test["records"])
    out = new_directory(args.output)
    for data, path in ((train, args.train), (test, args.test)):
        for row in data["records"]:
            row["image"] = relative_image(path.resolve().parent / row["image"], out)
            for key in ("view_origin","baseline_rank","native_rank"):
                row.pop(key, None)
    order = allocate(train["records"], train["dataset"], args.seed, 1.0)
    for data in (train, test):
        export_registry(out, data["dataset"], data["part"], args.seed, data["records"], order, "dirichlet-1")
