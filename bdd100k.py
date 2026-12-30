"""Prepare BDD100K, run domain revisits and score saved deployments."""
import argparse
from pathlib import Path

import torch

from bireas.bdd100k import SCHEMA, prepare, stage_metrics, summarize, validate
from bireas.benchmark import evaluate_run
from bireas.experiment_io import read, save
from bireas.runtime import RuntimeSpec
from bireas.training import run


def evaluate(args):
    val = read(args.val)
    validate(val, "val")
    torch.set_num_threads(args.threads)
    runtime = RuntimeSpec(device=args.device, family="cpu" if args.device == "cpu" else "desktop")
    runtime.activate()
    with torch.no_grad():
        report = evaluate_run(args.run, val, args.val.resolve(), runtime, args.batch_size,
                              protocol=args.command)
    report.update(schema=SCHEMA, score_units="fraction", test_hash=val["records_hash"],
                  evaluation_device=str(runtime.device), evaluation_threads=args.threads,
                  evaluation_batch_size=args.batch_size)
    report["metrics"] = stage_metrics(report)
    save(args.output, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    data = commands.add_parser("prepare")
    data.add_argument("--root", type=Path, required=True)
    data.add_argument("--part", choices=["val", "train"], required=True)
    data.add_argument("--val", type=Path)
    data.add_argument("--seed", type=int, choices=range(1001, 1009), default=1001)
    data.add_argument("--output", type=Path, required=True)
    train = commands.add_parser("train")
    train.add_argument("--cost-profile", type=Path, help="Optional hardware cost measurements for search")
    train.add_argument("--train", type=Path, required=True)
    train.add_argument("--method", choices=["BiReAS", "NoHandoff"], default="BiReAS")
    train.add_argument("--check", action="store_true")
    train.add_argument("--output", type=Path)
    train.set_defaults(detector="YOLOv8n", stages=8, full_budget=True, source=None)
    for name in ("transfer", "revisit"):
        score = commands.add_parser(name)
        score.add_argument("--run", type=Path, required=True)
        score.add_argument("--val", type=Path, required=True)
        score.add_argument("--batch-size", type=int, default=1)
        score.add_argument("--output", type=Path, required=True)
    for sub in (train, commands.choices["transfer"], commands.choices["revisit"]):
        sub.add_argument("--device", default="cpu")
        sub.add_argument("--threads", type=int, default=2)
    summary = commands.add_parser("summarize")
    summary.add_argument("--reports", type=Path, nargs="+", required=True)
    summary.add_argument("--expect-seeds", type=int, nargs="+", required=True)
    summary.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        if min(getattr(args, "threads", 1), getattr(args, "batch_size", 1)) < 1:
            raise ValueError("Use positive thread and batch counts")
        if args.command == "prepare":
            prepare(args)
        elif args.command == "train":
            run(args, revisit=True)
        elif args.output.exists() or args.output.suffix.lower() != ".json":
            raise ValueError("Choose a new JSON report path")
        elif args.command == "summarize":
            summarize(args)
        else:
            evaluate(args)
    except (KeyError, ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
