"""Evaluate a saved run or a BiReAS checkpoint with model parameters held fixed."""
import argparse
from pathlib import Path

from bireas.benchmark import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test", required=True, type=Path, help="Separate labelled T registry")
    parser.add_argument("--output", required=True, type=Path, help="New report ending in .json")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--run", type=Path, help="Training directory with run.json and all saved stages")
    mode.add_argument("--weights", type=Path, help="One deployment, defaults to bundled ACDC weights")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--threads", type=int, default=2)
    args = parser.parse_args()
    if min(args.batch_size, args.threads) < 1:
        parser.error("Batch size and thread count must be positive")
    try:
        run(args)
    except (ValueError, KeyError, OSError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
