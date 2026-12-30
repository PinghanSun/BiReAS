"""Prepare the 540 training and 60 validation scenes for supervised detector initialization."""
import argparse
from pathlib import Path

from bireas.source_data import prepare


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", nargs="+", type=Path, help="Cityscapes training COCO file(s)")
    parser.add_argument("--images", nargs="+", type=Path, help="Clear and foggy training roots")
    parser.add_argument("--output", required=True, type=Path, help="New or empty directory")
    parser.add_argument("--example", action="store_true", help="Use 24 generated 96-pixel images")
    args = parser.parse_args()
    try:
        prepare(**vars(args))
    except (KeyError, ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
