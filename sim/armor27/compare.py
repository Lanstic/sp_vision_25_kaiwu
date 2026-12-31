"""Paired timings and consistency checks on identical images with alternating order."""

import json

import cv2
import numpy as np

from bench import perturb
from detector import BASE, Detector


def diff(a, b):
    if len(a) != len(b):
        return None
    remain = b.copy()
    drift = [0.0]
    for d in a:
        valid = [r for r in remain if r["label"] == d["label"]]
        if not valid:
            return None

        def error(r, d=d):
            return np.linalg.norm(np.subtract(d["corners"], r["corners"]), axis=1).max()

        best = min(valid, key=error)
        drift.append(float(error(best)))
        remain.remove(best)
    return max(drift)


if __name__ == "__main__":
    import time

    cv2.setNumThreads(1)
    paths = sorted((BASE / "models/samples").glob("*.jpg"))
    models = [Detector("side"), Detector("wide")]
    times = [[], []]
    distances = []
    changes = []
    for m in models:
        for _ in range(6):
            m(np.zeros((360, 640, 3), np.uint8))
    for version in ("original", "blur", "dim", "jpeg", "small"):
        for i, path in enumerate(paths):
            im = perturb(cv2.imread(str(path))[:360], version)
            ds = {}
            for j in (i % 2, 1 - i % 2):
                t = time.perf_counter()
                ds[j] = models[j](im)
                times[j].append((time.perf_counter() - t) * 1000)
            d = diff(ds[0], ds[1])
            if d is None:
                changes.append([version, path.name])
            else:
                distances.append(d)
    result = {
        "n": len(times[0]),
        "side_ms_p50_p95": np.percentile(times[0], [50, 95]).round(2).tolist(),
        "wide_ms_p50_p95": np.percentile(times[1], [50, 95]).round(2).tolist(),
        "disagreements": changes,
        "max_drift_px": round(max(distances), 3),
    }
    (BASE / "results").mkdir(exist_ok=True)
    (BASE / "results/paired.json").write_text(json.dumps(result, indent=2))
    print(result)
