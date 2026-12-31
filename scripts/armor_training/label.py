"""Generate weak TL, BL, BR, TR corner labels from the known single-robot clips."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from armor_paths import DATA_ROOT

# Split by whole recordings. Each test clip is excluded from model selection.
TEST = {8, 14, 21, 27, 40, 45, 49, 52, 55, 60, 63, 66, 69}
VAL = {11, 46, 56, 70}
ORDER = np.float32([[-1, -1], [-1, 1], [1, 1], [1, -1]])


def refine(signal, quad, allow_occlusion=False):
    """Fit the four luminous ridges independently, intersect adjacent lines."""
    start = quad[:, None, None, :]
    delta = np.roll(start, -1, axis=0) - start
    length = np.linalg.norm(delta, axis=-1, keepdims=True)
    if length.min() < 5:
        return None
    normal = delta[..., ::-1] * np.float32([1, -1]) / length
    along = np.linspace(0.17, 0.83, 20, dtype=np.float32)[None, :, None, None]
    radius = np.clip(length.max() * 0.105, 2.6, 6)
    across = np.linspace(-1, 1, 25, dtype=np.float32)[None, None, :, None] * radius
    samples = start + along * delta + across * normal
    profile = cv2.remap(signal, samples.reshape(-1, 25, 2), None, cv2.INTER_LINEAR).reshape(
        4, 20, 25
    )
    peaks = profile.max(axis=2)

    offset = np.take_along_axis(across[..., 0], profile.argmax(2)[..., None], axis=2)[..., 0]
    # Robust linear regression, ignoring broken LEDs and adjacent digit strokes.
    x = along.reshape(-1) - 0.5
    keep = np.abs(offset - np.median(offset, axis=1, keepdims=True)) < 2.1
    keep &= peaks > 45
    weak = (np.median(peaks, axis=1) < 45) | (keep.sum(axis=1) < 6)
    if weak.any():
        # A chassis bracket can occlude the inboard vertical LED strip.
        # Require the opposite side and both horizontal strips. Use their
        # visible endpoints to constrain the missing edge, not the digit.
        if not allow_occlusion or weak.sum() != 1 or weak[1] or weak[3]:
            return None
        keep[weak] = True
        offset[weak] = 0
    n = keep.sum(axis=1)
    mx = (keep * x).sum(axis=1) / n
    my = (keep * offset).sum(axis=1) / n
    slope = ((offset * keep * x).sum(axis=1) - n * mx * my) / (
        (keep * x * x).sum(axis=1) - n * mx * mx
    )
    mid = start[:, 0, 0] + (my - mx * slope)[:, None] * normal[:, 0, 0] + delta[:, 0, 0] / 2
    direction = delta[:, 0, 0] + slope[:, None] * normal[:, 0, 0]
    equations = direction[:, ::-1] * [-1, 1]
    lines = np.column_stack([equations, -(equations * mid).sum(1)])
    points = np.cross(np.roll(lines, 1, axis=0), lines)
    if np.abs(points[:, 2]).min() < 5:
        return None
    return (points[:, :2] / points[:, 2:]).astype(np.float32)


def annotate(path, red):
    img = cv2.imread(str(path))
    b, g, r = cv2.split(img)
    main, other = (r, b) if red else (b, r)
    diff = cv2.subtract(main, other)
    mask = (diff > 53) & (cv2.subtract(main, g) > (46 if red else 28)) & (main > 82)
    mask = cv2.morphologyEx(mask.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
    # Constrain pseudo-labels to the floor region in these recordings only.
    clip = int(path.parent.name)
    far = clip < 22
    signal = cv2.addWeighted(main, 0.58, diff, 0.42, 0)
    signal[diff < 35] = 0
    boxes = []
    partial = []
    for c in contours:
        x, y, w, h = cv2.boundingRect(c)
        if not (12 <= h <= 120 and 0.24 * h <= w <= 1.55 * h and 245 < y < 670):
            continue
        if far and (y < 400 or h > 32 or not 235 < x < 985):
            continue
        if clip >= 54 and y < 420:
            continue
        if not far and h < 29:
            continue
        if x < 4 or x + w > 1276 or diff[y : y + h, x : x + w].max() < 94:
            continue
        hull = cv2.convexHull(c).reshape(-1, 2)
        if cv2.contourArea(hull) < 0.38 * w * h:
            continue
        initial = hull[(ORDER @ hull.T).argmax(axis=1)].astype(np.float32)
        q = refine(signal, initial)
        missing_edge = q is None
        if missing_edge:
            if cv2.contourArea(hull) < 0.43 * w * h or w > 1.1 * h:
                continue
            q = refine(signal, initial, allow_occlusion=True)
            if q is None:
                # At steep yaw a diagonal support vector may select the same end twice.
                initial = hull[((ORDER * [2.0, 1.0]) @ hull.T).argmax(axis=1)].astype(np.float32)
                q = refine(signal, initial, allow_occlusion=True)
        if q is None or not cv2.isContourConvex(q):
            continue
        sides = np.roll(q, -1, axis=0) - q
        left, bottom, right, top = sides
        if min(left[1], -right[1]) < 0.57 * h or max(abs(left[0]), abs(right[0])) > 0.48 * h:
            continue
        if min(bottom[0], -top[0]) < 0.12 * h or max(abs(bottom[1]), abs(top[1])) > 0.42 * h:
            continue
        if np.linalg.norm(left + right) > 0.23 * h or cv2.contourArea(q, oriented=True) >= 0:
            continue
        # Reject background props and clipped edges.
        width = (bottom[0] - top[0]) / 2
        height = (left[1] - right[1]) / 2
        if not 0.17 < width / height < 1.32 or not (
            15 <= height <= 23 if far else 26 <= height <= 68
        ):
            continue
        if missing_edge or width / height < 0.32 or min(bottom[0], -top[0]) < 0.24 * h:
            # Skip slivers whose width would be less than 3.5 input pixels.
            if width >= 7:
                partial.append(q)
        else:
            boxes.append(q)

    # Single robot per clip. Only recover a partial plate beside an intact one.
    if len(boxes) == 1:
        anchor = boxes[0]
        height = (anchor[[1, 2], 1] - anchor[[0, 3], 1]).mean()
        for q in partial:
            dx, dy = np.abs(q.mean(0) - anchor.mean(0)) / height
            ratio = (q[[1, 2], 1] - q[[0, 3], 1]).mean() / height
            if 2.2 < dx < 4.8 and dy < 0.85 and 0.65 < ratio < 1.35:
                boxes.append(q)
                break
    return [q.astype(float).round(2).tolist() for q in boxes]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DATA_ROOT)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    clips = sorted((args.root / "frames").glob("[0-9][0-9]/meta.json"))
    if len(clips) != 38:
        raise ValueError(f"Expected 38 complete clips, found {len(clips)}. Run download.py first.")
    temp = args.root / "labels.jsonl.tmp"
    with ThreadPoolExecutor(6) as pool, temp.open("w") as out:
        for meta_path in clips:
            meta = json.loads(meta_path.read_text())
            index = meta["index"]
            red = "红方" in meta["source"]
            number = int(meta["source"].split("/")[-2][0])
            split = "test" if index in TEST else "val" if index in VAL else "train"
            files = sorted(meta_path.parent.glob("*.jpg"))
            if len(files) != meta["count"]:
                raise ValueError(f"Incomplete frames for {index}")
            counts = []
            for path, boxes in zip(files, pool.map(annotate, files, [red] * len(files))):
                counts.append(len(boxes))
                row = {
                    "path": str(path.relative_to(args.root)),
                    "split": split,
                    "red": int(red),
                    "number": number,
                    "points": boxes,
                }
                print(json.dumps(row), file=out)
            print(index, split, len(files), np.bincount(counts), flush=True)
    temp.replace(args.root / "labels.jsonl")


if __name__ == "__main__":
    main()
