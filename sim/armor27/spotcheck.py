"""Approximate visual checks for the official blue 7 clip 70. Not a training label file."""

import argparse
import json
from pathlib import Path

import numpy as np

from panels import consistency

# Manual horizontal centers, every ninth 30 fps sample, measured in a 282 x 99 crop.
# Crop [228:416,225:291] of the 640x360 input is displayed at 1.5x.
CENTERS = [
    [68, 157],
    [68, 157],
    [68, 157],
    [65, 148],
    [106, 188],
    [68, 167],
    [136],
    [106, 201],
    [78, 174],
    [129],
    [73, 172],
    [101, 194],
    [118],
    [138],
    [71, 155],
    [61, 159],
    [87, 185],
    [126],
    [74, 173],
    [131],
    [87, 186],
    [135],
    [76, 173],
    [99, 192],
    [117],
    [135],
    [70, 154],
    [62, 159],
    [87, 183],
    [122],
    [76, 171],
    [135],
    [94, 190],
    [67, 141],
    [78, 173],
    [100, 190],
    [120],
    [60, 140],
    [74, 159],
    [70, 163],
    [93, 186],
    [120],
    [64, 153],
    [99, 191],
    [70, 150],
    [106, 182],
    [69, 165],
    [117],
    [66, 148],
    [68, 161],
]


def check(path):
    data = json.loads(path.read_text(encoding="utf8"))
    if (
        data["source"] != "clip70.mp4"
        or data["stride"] != 4
        or data["width"] != 3840
        or data["height"] != 2160
    ):
        raise ValueError("This check is specific to the official clip 70 at stride 4")
    frames = data["frames"]
    hits = total = extras = 0
    misses = []
    for n, centers in enumerate(CENTERS):
        idx = 9 * n
        if frames[idx]["index"] != idx * 4:
            raise ValueError("Unexpected frame alignment")
        unmatched = frames[idx]["detections"].copy()
        for center in centers:
            x = 228 + center / 1.5
            total += 1
            for d in unmatched:
                u, v = np.mean(d["corners"], axis=0) / 6
                if d["label"] == "B7" and abs(u - x) < 10 and abs(v - 257) < 13:
                    hits += 1
                    unmatched.remove(d)
                    break
            else:
                misses.append(idx)
        extras += len(unmatched)
    return {
        "observations": total,
        "matched": hits,
        "unmatched": extras,
        "missed_samples": misses,
        "panels": consistency(frames),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("measurements", type=Path, nargs="+")
    for path in p.parse_args().measurements:
        print(path.name, check(path))
