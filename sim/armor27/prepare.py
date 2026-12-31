"""Copy only OpenVINO IR files and benchmark samples from two pinned checkouts."""

import argparse
import hashlib
import json
import shutil
import subprocess
from pathlib import Path

BASE = Path(__file__).resolve().parent
INFANTRY = "df51121f74f6369cdb3aa77fee3522e6a756a217"
SIDE = "08cc437cf8318f8cbcb8e3d89e08d2a0213720ed"
OLD = "b5abb64c3b97f896522ea1e1df0c9445ff8b5770"


def check(repo, revision):
    head = subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], text=True
    ).strip()
    if head != revision:
        raise SystemExit(f"Expected {revision}, got {head} for {repo}")


def prepare(root):
    check(root / "infantry", INFANTRY)
    check(root / "side", SIDE)
    out = BASE / "models"
    out.mkdir(exist_ok=True)
    sources = {
        "armor_2027": root / "side/assets/armor_2027",
        "armor_2027_side": root / "side/assets/armor_2027_side",
    }
    for size in ("s", "n"):
        for prec in ("fp16", "int8"):
            key = size + ("16" if prec == "fp16" else "8")
            sources[key] = (
                root / f"infantry/weights/yolo11{size}_pose/openvino_{prec}/best"
            )
    files = {}
    for ext in ("xml", "bin"):
        files[f"yolov5.{ext}"] = subprocess.check_output(
            ["git", "-C", str(root / "side"), "show", f"{OLD}:assets/yolov5.{ext}"]
        )
    for name, path in sources.items():
        for suffix in (".bin", ".xml"):
            files[name + suffix] = path.with_suffix(suffix).read_bytes()

    def digest(name, data):
        if name.endswith(".xml"):
            data = data.replace(b"\r\n", b"\n")
        return hashlib.sha256(data).hexdigest()

    hashes = {name: digest(name, data) for name, data in files.items()}
    lock = BASE / "models.sha256.json"
    if json.loads(lock.read_text()) != hashes:
        raise SystemExit("Weight digest differs from lock file")
    for name, data in files.items():
        dst = out / name
        if not dst.is_file() or digest(name, dst.read_bytes()) != hashes[name]:
            dst.write_bytes(data)
    for img in (root / "infantry/calib_640").glob("*.jpg"):
        (out / "samples").mkdir(exist_ok=True)
        shutil.copyfile(img, out / "samples" / img.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkouts", type=Path)
    prepare(parser.parse_args().checkouts)
