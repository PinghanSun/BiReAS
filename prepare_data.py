"""Build data registries from an authorized COCO export or locally generated images."""
import argparse
import json
import math
from pathlib import Path

from bireas.datasets import convert, example
from bireas.experiment_io import DOMAINS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", choices=DOMAINS, default="ACDC")
    parser.add_argument("--seed", type=int, default=1001)
    parser.add_argument("--output", required=True, type=Path, help="New or empty directory")
    parser.add_argument("--example", action="store_true", help="Generate synthetic images and registries for workflow checks")
    parser.add_argument("--part", choices=["train", "test"], default="train",
                        help="Use official train for D/V/A, official validation for T")
    parser.add_argument("--images", type=Path, nargs="+", help="One or more extracted image roots")
    parser.add_argument("--annotations", type=Path, nargs="+", help="COCO detection JSON files")
    parser.add_argument("--custom", action="store_true", help="Use explicit scene_id, role and domain fields")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--alpha", type=float, default=1.0, help="Custom symmetric Dirichlet concentration")
    choice.add_argument("--uniform", action="store_true", help="Custom equal class targets")
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32 or not math.isfinite(args.alpha) or args.alpha <= 0:
        parser.error("Supply a nonnegative 32-bit seed and positive finite alpha")
    if (args.uniform or args.alpha != 1.0) and (not args.custom or args.part != "train"):
        parser.error("Alternate partitions require --custom --part train")
    if args.example and (args.images or args.annotations or args.custom or args.part == "test"):
        parser.error("The example writes all roles without reading any external images")
    if not args.example and not (args.images and args.annotations):
        parser.error("Supply --images and --annotations or request --example")
    try:
        summaries = example(args.output, args.dataset, args.seed) if args.example else convert(args)
    except (OSError, KeyError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(summaries, indent=2))


if __name__ == "__main__":
    main()
