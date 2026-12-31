"""Score local video frames; detections use source pixel coordinates. No camera IO."""

import argparse
import json
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

from detector import BASE, LABELS, MODELS, Detector


def media(path, decode_threads=0):
    if not path.is_file():
        raise FileNotFoundError(path)
    params = [cv2.CAP_PROP_N_THREADS, decode_threads] if decode_threads else []
    cap = cv2.VideoCapture(str(path.resolve()), cv2.CAP_FFMPEG, params)
    if not cap.isOpened():
        raise OSError(f"Cannot decode {path}")
    shape = [int(cap.get(i)) for i in (3, 4)]
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not 0 < fps < 1000 or not all(shape):
        cap.release()
        raise ValueError("Invalid video metadata")
    return cap, shape, fps


class FrameSummary:
    """Fixed memory, 0.01 ms bins up to 10 s, independent of the clip length."""

    def __init__(self, label):
        self.label = label
        self.n = self.boxes = self.overflow = 0
        self.seen = self.other = self.top1 = self.multi = 0
        self.bins = np.zeros(1000001, np.int64)
        self.modes = {}

    def add(self, ds, ms, mode):
        self.n += 1
        self.modes[mode] = self.modes.get(mode, 0) + 1
        tags = [d["label"] for d in ds]
        self.boxes += bool(tags)
        if self.label:
            self.seen += self.label in tags
            self.top1 += bool(tags) and tags[0] == self.label
            self.other += any(t != self.label for t in tags)
            self.multi += tags.count(self.label) >= 2
        k = round(ms * 100)
        self.overflow += k >= self.bins.size
        self.bins[min(k, self.bins.size - 1)] += 1

    def finish(self):
        if self.n == 0:
            raise ValueError("No frames processed")
        bins = np.cumsum(self.bins)

        def percentile(p):
            k = (self.n - 1) * p
            a, b = np.searchsorted(bins, [int(k) + 1, int(np.ceil(k)) + 1])
            return round(float(a + (b - a) * (k - int(k))) / 100, 2)

        result = {
            "n": self.n,
            "frames_with_box": self.boxes,
            "p50_ms": percentile(0.50),
            "p95_ms": percentile(0.95),
            "over_10s": self.overflow,
            "modes": self.modes,
        }
        if self.label:
            result.update(
                top1=self.top1, seen=self.seen, other=self.other, multi=self.multi
            )
        return result


def measure(path, output, det, args):
    output.parent.mkdir(exist_ok=True, parents=True)
    temp = None
    cap, size, fps = media(path, args.decode_threads)
    stride = max(1, round(fps / args.fps))
    raw_n = int(cap.get(7))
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
        "decode_threads": args.decode_threads,
        "threads": args.threads,
    }
    summary = FrameSummary(args.label)
    frame = -1
    start = time.monotonic()
    try:
        det(np.zeros((360, 640, 3), np.uint8))
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf8", dir=output.parent, suffix=".tmp", delete=False
        ) as writer:
            temp = Path(writer.name)
            writer.write(json.dumps(data, ensure_ascii=False)[:-1] + ',"frames":[')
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
                record = {
                    "index": frame,
                    "t": round(frame / fps, 6),
                    "detections": ds,
                    "ms": round(ms, 3),
                    "mode": det.last_mode,
                }
                if summary.n:
                    writer.write(",\n")
                writer.write(json.dumps(record, separators=(",", ":"), allow_nan=False))
                summary.add(ds, ms, det.last_mode)
                if summary.n % 100 == 0:
                    print(
                        path.name,
                        frame,
                        raw_n,
                        round(time.monotonic() - start, 1),
                        "s",
                        flush=True,
                    )
                if args.limit and summary.n >= args.limit:
                    break
            if not summary.n or (
                raw_n > 0
                and frame + 1 < raw_n - 1
                and (not args.limit or summary.n < args.limit)
            ):
                raise RuntimeError(f"Truncated input {frame + 1}/{raw_n}")
            result = summary.finish()
            result["elapsed_s"] = round(time.monotonic() - start, 2)
            writer.write('],"result":' + json.dumps(result) + "}")
        temp.replace(output)
    finally:
        cap.release()
        if temp is not None:
            temp.unlink(missing_ok=True)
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
    p.add_argument(
        "--decode-threads",
        type=int,
        default=2,
        help="FFmpeg decoder threads, 0 = automatic",
    )
    p.add_argument("--center", action="store_true")
    p.add_argument(
        "--ignore-pip",
        action="store_true",
        help="Mask upper right 34%% x 57%% of reference video",
    )
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    if (
        args.fps <= 0
        or args.threads < 1
        or args.decode_threads < 0
        or (args.limit is not None and args.limit <= 0)
    ):
        p.error(
            "fps, threads and limit must be positive. decode-threads must be nonnegative"
        )
    return args


if __name__ == "__main__":
    cv2.setNumThreads(1)
    args = parse()
    detect = Detector(args.model, threads=args.threads, center=args.center)
    for path in args.video:
        measure(path, args.dest / f"{path.stem}_{args.model}.json", detect, args)
