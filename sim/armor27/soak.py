"""Profile a separate measure.py process. Requires psutil for working-set sampling."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

from detector import BASE, MODELS


def run(args):
    import psutil

    args.dest.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(BASE / "measure.py"),
        str(args.video),
        "--model",
        args.model,
        "--threads",
        str(args.threads),
        "--decode-threads",
        str(args.decode_threads),
        "--dest",
        str(args.dest),
    ]
    if args.label:
        cmd.extend(["--label", args.label])
    samples = []
    psutil.cpu_percent()
    start = time.perf_counter()
    with subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf8",
        env={**os.environ, "PYTHONUTF8": "1"},
    ) as process:
        watcher = psutil.Process(process.pid)
        for line in process.stdout:
            if not line.startswith(args.video.name + " "):
                print(line.strip(), flush=True)
                continue
            try:
                count = int(line.split()[-4]) + 1
                m = watcher.memory_info()
            except psutil.NoSuchProcess:
                continue
            samples.append(
                {
                    "source_frames": count,
                    "wall_s": round(time.perf_counter() - start, 3),
                    "rss_mib": round(m.rss / 1048576, 2),
                    "host_cpu_percent": psutil.cpu_percent(),
                }
            )
        if process.wait():
            raise RuntimeError("measure.py failed")
    path = args.dest / f"{args.video.stem}_{args.model}.json"
    data = json.loads(path.read_text(encoding="utf8"))
    ms = [f["ms"] for f in data["frames"]]
    windows = []
    for i in range(0, len(ms), args.window):
        group = np.asarray(ms[i : i + args.window])
        windows.append(
            {
                "first": i,
                "n": len(group),
                "p50_p95_max": np.percentile(group, [50, 95, 100]).round(2).tolist(),
                "over_100ms": int((group > 100).sum()),
            }
        )
    report = {"samples": samples, "windows": windows, "result": data["result"]}
    path.with_suffix(".profile.json").write_text(json.dumps(report, indent=2))
    print(
        "RSS, first / last",
        [(s["source_frames"], s["rss_mib"]) for s in (samples[:1] + samples[-1:])],
    )
    for window in windows:
        print(window)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", type=Path)
    p.add_argument("--label")
    p.add_argument("--model", default="adaptive", choices=MODELS)
    p.add_argument("--dest", type=Path, default=BASE / "results/profile")
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--decode-threads", type=int, default=2)
    p.add_argument("--window", type=int, default=450)
    args = p.parse_args()
    if args.threads <= 0 or args.window <= 0 or args.decode_threads < 0:
        p.error("Positive threads and window required")
    run(args)
