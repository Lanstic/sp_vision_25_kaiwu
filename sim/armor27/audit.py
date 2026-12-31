"""Alternate two detectors on identical decoded frames. No reference labels enter inference."""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from bench import report
from detector import BASE, LABELS, Detector
from measure import media


def dual_stats(rows):
    dual = np.asarray([len(ds) >= 2 for ds in rows], dtype=np.int8)
    return {
        "dual": int(dual.sum()),
        "transitions": int(np.abs(np.diff(dual)).sum()),
        "one_frame_changes": int(
            np.sum((dual[:-2] != dual[1:-1]) & (dual[2:] != dual[1:-1]))
        ),
    }


def pair(args):
    cap, (w, h), fps = media(args.video)
    expected = int(cap.get(7))
    stride = max(1, round(fps / args.fps))
    models = [Detector(k, threads=args.threads) for k in ("wide", "adaptive")]
    for det in models:
        for _ in range(3):
            det(np.zeros((360, 640, 3), np.uint8))
    items = [[], []]
    idx = -1
    try:
        while cap.grab():
            idx += 1
            if idx % stride:
                continue
            ok, img = cap.retrieve()
            if not ok:
                raise OSError(f"Bad frame {idx}")
            i = len(items[0])
            for j in (i % 2, 1 - i % 2):
                det = models[j]
                t = time.perf_counter_ns()
                ds = det(img)
                elapsed = (time.perf_counter_ns() - t) / 1e6
                items[j].append(
                    {
                        "index": idx,
                        "t": round(idx / fps, 6),
                        "ms": round(elapsed, 3),
                        "detections": ds,
                        "mode": det.last_mode,
                    }
                )
            if args.limit and i + 1 >= args.limit:
                break
    finally:
        cap.release()
    n = len(items[0])
    if not n or (not args.limit and idx + 1 < expected - 1):
        raise OSError(f"Truncated clip {idx + 1}/{expected}")
    args.dest.mkdir(parents=True, exist_ok=True)
    for det, frames in zip(models, items, strict=True):
        ds = [f["detections"] for f in frames]
        times = [f["ms"] for f in frames]
        result = dual_stats(ds)
        result.update(
            {
                "frames_with_box": sum(bool(row) for row in ds),
                "modes": dict(Counter(f["mode"] for f in frames)),
                "p50_ms": round(float(np.median(times)), 2),
                "p95_ms": round(float(np.percentile(times, 95)), 2),
                "n": n,
            }
        )
        if args.label:
            result.update(report([args.label] * n, ds, times))
        data = {
            "source": args.video.name,
            "width": w,
            "height": h,
            "fps": fps,
            "stride": stride,
            "expected": args.label,
            "order": ["TL", "BL", "BR", "TR"],
            "model": det.model,
            "team": "all",
            "threshold": 0.7,
            "center": False,
            "threads": args.threads,
            "frames": frames,
            "result": result,
        }
        path = args.dest / f"{args.video.stem}_{det.model}.json"
        path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf8")
        print(path.name, result, flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", type=Path)
    p.add_argument("--dest", type=Path, default=BASE / "results/audit")
    p.add_argument("--fps", type=float, default=30)
    p.add_argument("--label", choices=LABELS)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    if args.fps <= 0 or args.threads < 1 or (args.limit is not None and args.limit < 1):
        p.error("Use positive fps, threads and limit")
    pair(args)
