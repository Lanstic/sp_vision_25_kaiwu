"""Deterministic image-plane fixture: two manually marked source plates, controlled dropout."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from detector import BASE, MODELS, Detector
from measure import media

# Coordinates measured on the light border in two 340-pixel crops of the first 4K frames.
SPECS = {
    "B7": (70, 1825, 1407, [[109, 116], [115, 228], [229, 225], [222, 113]]),
    "R7": (11, 930, 1309, [[134, 139], [130, 202], [204, 201], [208, 138]]),
}


def patches(src):
    result = {}
    for label, (idx, x, y, points) in SPECS.items():
        cap, shape, _ = media(src / f"clip{idx}.mp4")
        ok, frame = cap.read()
        cap.release()
        if not ok or shape != [3840, 2160]:
            raise ValueError(f"Expected original official clip {idx}")
        result[label] = (frame[y : y + 340, x : x + 340].copy(), np.float32(points))
    return result


def frame(i, patch):
    # Motion is prescribed in pixels, not physical dimensions or robot control coordinates.
    t = i / 30
    gt = {}
    img = np.full((360, 640, 3), (55, 49, 43), np.uint8)
    cv2.line(img, (0, 270), (639, 270), (74, 70, 66), 2)
    for j, (label, (texture, src)) in enumerate(patch.items()):
        if (
            150 <= i < 165
            or (label == "B7" and 55 <= i < 95)
            or (label == "R7" and 105 <= i < 130)
        ):
            continue
        phase = 2.1 * t + 0.8 * j
        x = (162 + 304 * j) + 57 * np.sin(phase)
        y = 184 + 22 * np.cos(1.2 * phase)
        size = 15 + 3 * np.sin(2 * phase)
        width = size * (0.74 + 0.26 * np.cos(phase))
        skew = 3 * np.sin(phase)
        dst = np.float32(
            [
                [x - width + skew, y - size],
                [x - width - skew, y + size],
                [x + width - skew, y + size],
                [x + width + skew, y - size],
            ]
        )
        H = cv2.getPerspectiveTransform(src, dst)
        cv2.warpPerspective(
            texture, H, (640, 360), dst=img, borderMode=cv2.BORDER_TRANSPARENT
        )
        gt[label] = dst
    if 25 <= i < 48:
        img = cv2.filter2D(img, -1, np.ones((1, 5), np.float32) / 5)
    if 95 <= i < 130:
        img = cv2.convertScaleAbs(img, alpha=0.6)
    return img, gt


def evaluate(rows):
    total = matched = extra = stale = 0
    errors = []
    for ds, gt in rows:
        total += len(gt)
        remaining = dict(gt)
        for d in ds:
            label = d["label"]
            if label not in gt:
                stale += 1
            if label in remaining:
                err = np.linalg.norm(
                    np.subtract(d["corners"], remaining[label]), axis=1
                )
                if err.mean() <= 8:
                    matched += 1
                    errors.extend(err.tolist())
                    remaining.pop(label)
                    continue
            extra += 1
    return {
        "expected": total,
        "matched": matched,
        "unmatched_predictions": extra,
        "absent_label_predictions": stale,
        "mean_corner_error_px": round(float(np.mean(errors)), 3) if errors else None,
        "p95_corner_error_px": round(float(np.percentile(errors, 95)), 3)
        if errors
        else None,
    }


def run(root, dest, models):
    patch = patches(root)
    dest.mkdir(parents=True, exist_ok=True)
    metrics = {}
    for model in models:
        detector = Detector(model)
        rows = []
        frames = []
        for i in range(180):
            im, gt = frame(i, patch)
            ds = detector(im)
            rows.append((ds, gt))
            frames.append(
                {
                    "index": i,
                    "detections": ds,
                    "gt": {k: v.tolist() for k, v in gt.items()},
                }
            )
        metrics[model] = evaluate(rows)
        metrics[model]["red_only"] = evaluate(rows[55:95])
        metrics[model]["blue_only"] = evaluate(rows[105:130])
        metrics[model]["empty"] = evaluate(rows[150:165])
        print(model, metrics[model], flush=True)
        (dest / f"simulation_{model}.json").write_text(json.dumps(frames))
    (dest / "simulation.json").write_text(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--models", nargs="+", default=["wide", "side"], choices=MODELS)
    p.add_argument("--dest", type=Path, default=BASE / "results")
    args = p.parse_args()
    run(args.root, args.dest, args.models)
