"""Check Python dependencies, the bundled YOLOv8n checkpoint and experiment settings."""
import argparse
from importlib import metadata
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parent


def pinned(path):
    packages = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        text = line.split("#", 1)[0].strip()
        if not text:
            continue
        name, sep, version = text.partition("==")
        if not sep or not name or not version or name.lower() in packages:
            raise ValueError(f"Expected a single exact pin in {path.name}: {line}")
        packages[name.lower()] = version
    return packages


def check(reference=False):
    problems = []
    direct = pinned(ROOT / "requirements.txt")
    if sys.version_info[:2] != (3, 11):
        problems.append("Use Python 3.11 for the tested stack")
    if reference:
        packages = pinned(ROOT / "constraints/windows-py311-cu118.txt")
        if platform.system() != "Windows" or platform.python_version() != "3.11.9":
            problems.append("The reference snapshot uses Windows with CPython 3.11.9")
        for name, need in direct.items():
            if packages.get(name, "").split("+")[0] != need:
                problems.append(f"Inconsistent requirement and reference pin for {name}")
    else:
        packages = direct
    for name, wanted in packages.items():
        try:
            version = metadata.version(name)
        except metadata.PackageNotFoundError:
            problems.append(f"Missing {name}=={wanted}")
            continue
        actual = version if reference else version.split("+")[0]
        if actual != wanted:
            problems.append(f"{name}: expected {wanted}, found {version}")
    if problems:
        raise RuntimeError("\n".join(problems))
    import torch
    from torchvision.ops import nms
    import ultralytics  # noqa: F401
    keep = nms(torch.zeros((1, 4)), torch.ones(1), 0.7)
    if keep.tolist() != [0]:
        raise RuntimeError("The torchvision CPU operator check failed")
    print(f"Python {platform.python_version()} | {len(packages)} version checks passed | "
          f"torch {torch.__version__} | torchvision CPU operator OK")


def check_package():
    """Check the download without opening a model or reading an image."""
    from bireas.ablations import DIRECTIONS
    from bireas.detector_baselines import ARCHITECTURES
    from bireas.experiment_io import BASELINES, DOMAINS, WEIGHTS, file_hash, read
    from bireas.training import configuration, methods

    manifest = read(WEIGHTS.with_suffix(".json"))
    if manifest["file"] != WEIGHTS.name or file_hash(WEIGHTS) != manifest["sha256"]:
        raise ValueError(f"Checksum mismatch for {WEIGHTS.name}")
    profiles = [(dataset, name) for dataset in DOMAINS for name in ARCHITECTURES]
    profiles.append(("BDD100K", "YOLOv8n"))
    entries = methods()
    expected = set(BASELINES) | {d.name for d in DIRECTIONS.values()}
    if missing := expected.difference(entries):
        raise ValueError("Missing method files: " + ", ".join(sorted(missing)))
    for dataset, name in profiles:
        doc = dict(dataset=dataset, seed=1001, example=False)
        choices = entries if (dataset, name) == ("ACDC", "YOLOv8n") else ("BiReAS",)
        for method in choices:
            configuration(doc, method, "cpu", architecture=name)
    print(f"YOLOv8n checksum OK | {len(profiles)} dataset and detector profiles | {len(entries)} methods")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", action="store_true", help="Check the recorded Windows cu118 build")
    try:
        check(parser.parse_args().reference)
        check_package()
    except (ImportError, KeyError, ValueError, RuntimeError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
