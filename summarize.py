"""Summarize complete evaluation reports with one independent unit per seed."""
import argparse
from pathlib import Path

from bireas.analysis import summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reports", nargs="+", type=Path, required=True,
                        help="JSON reports written by evaluate.py --run")
    parser.add_argument("--output", type=Path, required=True, help="New or empty destination")
    parser.add_argument("--expect-seeds", nargs="+", type=int,
                        help="Require exactly these seeds for every method and protocol")
    args = parser.parse_args()
    try:
        summarize(args.reports, args.output, args.expect_seeds)
    except (ValueError, OSError, KeyError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
