"""Launch, validate, or summarize a four-board BiReAS job."""
import argparse
from pathlib import Path
import json
import sys
from bireas.experiment_io import CLIENTS
from bireas.jetson import cluster_config, launch, split, summarize, worker


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="action", required=True)
    check = sub.add_parser("check", help="Validate cluster addresses locally without making connections")
    check.add_argument("--cluster", type=Path, required=True)
    data = sub.add_parser("split", help="Independent alpha=1 allocation from frozen registries")
    for k in ("train", "test", "output"):
        data.add_argument("--"+k, type=Path, required=True)
    data.add_argument("--seed", type=int, choices=range(1001, 1009), required=True)
    start = sub.add_parser("launch", help="Start four SSH workers on provisioned Orin Nano hosts")
    start.add_argument("--cluster", type=Path, required=True)
    start.add_argument("--name", required=True)
    start.add_argument("--timeout", type=int, default=43200)
    start.add_argument("--method", choices=("BiReAS", "Serial"), required=True)
    start.add_argument("--limit", choices=("tight", "standard"), required=True)
    node = sub.add_parser("worker", help="Internal SSH entry")
    node.add_argument("node", choices=CLIENTS)
    stats = sub.add_parser("summarize")
    for k in ("runs","reports"):
        stats.add_argument("--"+k, nargs="+", type=Path, required=True)
    stats.add_argument("--expect-seeds", nargs="+", type=int, default=list(range(1001,1009)))
    stats.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    if args.action == "worker":
        worker(args.node, json.load(sys.stdin))
    elif args.action == "check":
        cluster_config(args.cluster)
        print("Cluster addresses and paths passed local checks.")
    elif args.action == "launch":
        if args.timeout <= 0:
            cli.error("Use a positive timeout")
        launch(args)
    elif args.action == "split":
        split(args)
    else:
        summarize(args)


if __name__ == "__main__":
    main()
