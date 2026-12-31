"""Compare offline IRs. Labels from filenames indicate presence only, not box truth."""

import argparse
import csv
import time

import cv2
import numpy as np

from detector import BASE, MODELS, Detector


def perturb(im, variant):
    if variant == "original":
        return im
    if variant == "blur":
        return cv2.filter2D(im, -1, np.ones((1, 7), np.float32) / 7)
    if variant == "dim":
        return cv2.convertScaleAbs(im, alpha=0.48)
    if variant == "jpeg":
        return cv2.imdecode(
            cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, 25])[1], 1
        )
    if variant == "small":
        return cv2.resize(
            cv2.resize(im, (384, 216), interpolation=cv2.INTER_AREA), (640, 360)
        )
    raise ValueError(variant)


def report(labels, detections, latencies):
    top1 = seen = extras = multi = 0
    for label, ds in zip(labels, detections):
        tags = [d["label"] for d in ds]
        top1 += int(bool(tags) and tags[0] == label)
        seen += int(label in tags)
        extras += int(any(t != label for t in tags))
        multi += int(tags.count(label) >= 2)
    return {
        "n": len(labels),
        "top1": top1,
        "seen": seen,
        "other": extras,
        "multi": multi,
        "p50_ms": round(float(np.median(latencies)), 2),
        "p95_ms": round(float(np.percentile(latencies, 95)), 2),
    }


def run(images, dest, models=MODELS, center=False):
    dest.parent.mkdir(exist_ok=True, parents=True)
    labels = [label for label, _ in images]
    with dest.open("w", newline="", encoding="utf-8") as file:
        writer = None
        for model in models:
            detect = Detector(model, center=center)
            for _ in range(4):
                detect(images[0][1])
            for variant in ("original", "blur", "dim", "jpeg", "small"):
                results, latencies = [], []
                for _, img in images:
                    im = perturb(img, variant)
                    t = time.perf_counter_ns()
                    results.append(detect(im))
                    latencies.append((time.perf_counter_ns() - t) / 1e6)
                row = dict(
                    model=model, variant=variant, **report(labels, results, latencies)
                )
                if writer is None:
                    writer = csv.DictWriter(file, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                file.flush()
                print(*row.values(), flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--samples", type=type(BASE), default=BASE / "models/samples")
    p.add_argument("--dest", type=type(BASE), default=BASE / "results/bench.csv")
    p.add_argument("--models", nargs="+", choices=MODELS, default=MODELS)
    p.add_argument("--center", action="store_true")
    args = p.parse_args()
    items = [
        (path.name.split("_")[0], cv2.imread(str(path))[:360])
        for path in sorted(args.samples.glob("*.jpg"))
    ]
    if not items:
        p.error("No samples found")
    run(items, args.dest, args.models, args.center)
