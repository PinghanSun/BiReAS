"""Prepare an eight-class detector from a pinned COCO checkpoint using labelled SOURCE data."""
import argparse
from pathlib import Path

from bireas.detector_baselines import ARCHITECTURES
from bireas.initialization import run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="initialization.json from prepare_source.py")
    parser.add_argument("--detector", choices=ARCHITECTURES, default="YOLOv8n")
    parser.add_argument("--coco", type=Path, help="Pinned upstream weights, required for research training")
    parser.add_argument("--device", default="cpu", help="cpu or cuda:0")
    parser.add_argument("--threads", type=int, help="Override the source profile's CPU thread count")
    parser.add_argument("--output", type=Path, help="New directory or --resume directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true", help="Continue at the last completed epoch")
    mode.add_argument("--check", action="store_true", help="Check inputs and weight transfer before training")
    mode.add_argument("--validate-bundled", action="store_true",
                      help="Evaluate the bundled base alone on clear SOURCE_VAL images")
    args = parser.parse_args()
    try:
        run(args)
    except (KeyError, ValueError, OSError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
