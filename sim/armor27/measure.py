"""Score local video frames; detections use source pixel coordinates. No camera IO."""

import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

from bench import report
from detector import BASE, LABELS, MODELS, Detector


def media(path):
    if not path.is_file():
        raise FileNotFoundError(path)
    cap = cv2.VideoCapture(str(path.resolve()), cv2.CAP_FFMPEG)
    if not cap.isOpened():
        raise OSError(f"Cannot decode {path}")
    shape = [int(cap.get(i)) for i in (3, 4)]
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not 0 < fps < 1000 or not all(shape):
        raise ValueError("Invalid video metadata")
    return cap, shape, fps


def measure(path, output, det, args):
    cap, size, fps = media(path)
    stride = max(1, round(fps / args.fps))
    raw_n = int(cap.get(7))
    start = time.monotonic()
    data = {
        "source": path.name,
        "width": size[0],
        "height": size[1],
        "fps": fps,
        "stride": stride,
        "model": det.model,
        "threshold": args.threshold,
        "center": args.center,
        "team": args.team,
        "ignore_pip": args.ignore_pip,
        "expected": args.label,
        "order": ["TL", "BL", "BR", "TR"],
        "frames": [],
    }
    frames = data["frames"]
    det(np.zeros((360, 640, 3), np.uint8))
    frame = -1
    while cap.grab():
        frame += 1
        if frame % stride:
            continue
        ok, im = cap.retrieve()
        if not ok:
            raise RuntimeError(f"Decode failed at frame {frame}")
        if args.ignore_pip:
            im[: round(size[1] * 0.57), round(size[0] * 0.66) :] = 0
        t = time.perf_counter()
        ds = det(im, args.threshold, args.team)
        ms = (time.perf_counter() - t) * 1000
        frames.append(
            {
                "index": frame,
                "t": round(frame / fps, 6),
                "detections": ds,
                "ms": round(ms, 3),
            }
        )
        if len(frames) % 100 == 0:
            print(
                path.name,
                frame,
                raw_n,
                round(time.monotonic() - start, 1),
                "s",
                flush=True,
            )
        if args.limit and len(frames) >= args.limit:
            break
    cap.release()
    if not frames or (not args.limit and raw_n > 0 and frame + 1 < raw_n - 1):
        raise RuntimeError(f"Truncated input {frame + 1}/{raw_n}")
    times = [f["ms"] for f in frames]
    result = {
        "n": len(frames),
        "frames_with_box": sum(bool(f["detections"]) for f in frames),
        "p50_ms": round(float(np.median(times)), 2),
        "p95_ms": round(float(np.percentile(times, 95)), 2),
        "elapsed_s": round(time.monotonic() - start, 2),
    }
    if args.label:
        result.update(
            report([args.label] * len(frames), [f["detections"] for f in frames], times)
        )
    data["result"] = result
    output.parent.mkdir(exist_ok=True, parents=True)
    temp = output.with_suffix(".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf8")
    temp.replace(output)
    print(output.name, result, flush=True)


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", type=Path, nargs="+")
    p.add_argument("--dest", type=Path, default=BASE / "results")
    p.add_argument("--model", choices=MODELS, default="side")
    p.add_argument(
        "--label",
        choices=LABELS,
        help="Optional known clip label, used only after inference",
    )
    p.add_argument("--team", choices=["B", "R", "all"], default="all")
    p.add_argument("--threshold", type=float)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--center", action="store_true")
    p.add_argument(
        "--ignore-pip",
        action="store_true",
        help="Mask upper right 34%% x 57%% of reference video",
    )
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    if args.fps <= 0 or (args.limit is not None and args.limit <= 0):
        p.error("fps and limit must be positive")
    return args


if __name__ == "__main__":
    cv2.setNumThreads(1)
    args = parse()
    detect = Detector(args.model, threads=args.threads, center=args.center)
    for path in args.video:
        measure(path, args.dest / f"{path.stem}_{args.model}.json", detect, args)
