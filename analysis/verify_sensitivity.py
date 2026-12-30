"""Recompute summary columns of the BiReAS partition sensitivity table.

The script verifies the table arithmetic using the supplied per-seed values.
"""
import argparse
import csv
import itertools
import math
from pathlib import Path
from statistics import mean, stdev

KEYS = ("Dataset", "Detector", "Method", "Partition")
SEEDS = ("1001", "1002", "1003", "1004", "1005")
SUMMARY = ("Mean mAP50-95 (%)", "Sample SD", "Mean change vs default (pp)")
DATASETS = ("ACDC", "ControlledFog")
DETECTORS = ("YOLOv8n", "YOLO11n", "YOLO26n")
METHODS = ("DPFL", "DCFCL", "DeModCL", "pFedDIL", "BiReAS")
PARTITIONS = ("α 0.1", "α 0.3", "α 0.5", "α 0.7", "α 1.0", "Uniform")


def check_table(path):
    expected = set(itertools.product(DATASETS, DETECTORS, METHODS, PARTITIONS))
    groups = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        if len(set(fields)) != len(fields) or set(fields) != set(KEYS + SEEDS + SUMMARY):
            raise ValueError("Expected the twelve unique columns of Sensitivity.csv")
        for number, row in enumerate(reader, 2):
            if None in row or any(not cell or not cell.strip() for cell in row.values()):
                raise ValueError(f"Row {number} has missing or extra data")
            if row["Partition"] == "均匀分配":
                row["Partition"] = "Uniform"
            key = tuple(row[col] for col in KEYS)
            if key not in expected or key in groups:
                raise ValueError(f"Row {number} has an unknown or duplicate group {key}")
            values = tuple(float(row[col]) for col in SEEDS)
            if not all(0 <= x <= 100 for x in values):
                raise ValueError(f"Out-of-range percentage in row {number}")
            groups[key] = (mean(values), stdev(values), row, number)
    missing = expected.difference(groups)
    if missing:
        raise ValueError(f"Missing {len(missing)} group(s), including {min(missing)}")

    for key, (score, sd, row, n) in groups.items():
        change = score - groups[key[:3] + ("α 1.0",)][0]
        for col, value in zip(SUMMARY, (score, sd, change), strict=True):
            if not math.isclose(float(row[col]), value, rel_tol=0, abs_tol=1e-8):
                raise ValueError(f"Row {n}, {col} differs from the per-seed calculation")
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_file", type=Path)
    args = parser.parse_args()
    try:
        groups = check_table(args.csv_file)
    except (OSError, ValueError, csv.Error) as error:
        parser.error(str(error))

    print(f"Checked {len(groups)} groups across {len(SEEDS)} seeds.")
    print("Default partition (alpha = 1.0), YOLOv8n, mAP50-95 in percent")
    print("Dataset          Method       Mean   Sample SD")
    for dataset, method in itertools.product(DATASETS, METHODS):
        score, sd, _, _ = groups[(dataset, "YOLOv8n", method, "α 1.0")]
        print(f"{dataset:<16} {method:<10} {score:6.2f}  {sd:7.2f}")


if __name__ == "__main__":
    main()
