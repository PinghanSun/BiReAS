"""Run BiReAS, an ablation, a matched control or one detector baseline."""
import argparse
from pathlib import Path

from bireas.detector_baselines import ARCHITECTURES
from bireas.training import methods, run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cost-profile", type=Path, help="Optional hardware cost measurements for search")
    parser.add_argument("--train", type=Path, required=True, help="D/V/A train.json from prepare_data.py")
    parser.add_argument("--detector", choices=ARCHITECTURES, default="YOLOv8n")
    parser.add_argument("--initial", type=Path,
                        help="Source weights from train_source.py. Required for YOLO11n and YOLO26n")
    parser.add_argument("--method", choices=methods(), default="BiReAS")
    parser.add_argument("--source", type=Path, help="Clear training negatives for pFedDIL")
    parser.add_argument("--device", default="cpu", help="cpu or a CUDA device such as cuda:0")
    parser.add_argument("--stages", type=int, choices=range(1, 5), default=4,
                        help="Stop at this stage after training all preceding stages")
    parser.add_argument("--full-budget", action="store_true", help="Keep full epoch limits even on example data")
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--output", type=Path, help="New or empty run directory")
    parser.add_argument("--check", action="store_true", help="Validate inputs in read-only mode before training")
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("A positive thread count is required")
    try:
        run(args)
    except (ValueError, OSError, KeyError, RuntimeError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
