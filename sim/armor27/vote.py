"""Optional causal label vote. Never generates corners or boxes on an empty frame."""

import argparse
import json
from pathlib import Path

import numpy as np


def overlap(a, b):
    pa, pb = np.asarray(a["corners"]), np.asarray(b["corners"])
    lo = np.maximum(pa.min(0), pb.min(0))
    hi = np.minimum(pa.max(0), pb.max(0))
    inter = np.maximum(hi - lo, 0).prod()
    return inter / max(1.0, np.ptp(pa, 0).prod() + np.ptp(pb, 0).prod() - inter)


class Vote:
    """Only accept unique matches in each direction and use raw history."""

    def __init__(self):
        self.previous = []

    def step(self, ds):
        matches = []
        for d in ds:
            matches.append(
                [
                    j
                    for j, (old, _) in enumerate(self.previous)
                    if d["label"][0] == old["label"][0] and overlap(d, old) >= 0.4
                ]
            )
        current = []
        output = []
        for d, ids in zip(ds, matches):
            item = dict(d)
            former = None
            if len(ids) == 1 and sum(ids[0] in m for m in matches) == 1:
                old, older_label = self.previous[ids[0]]
                former = old["label"]
                if older_label == former and former != d["label"]:
                    item.update(raw_label=d["label"], label=former)
            current.append((d, former))
            output.append(item)
        self.previous = current
        return output


def apply(frames):
    v = Vote()
    return [dict(f, detections=v.step(f["detections"])) for f in frames]


if __name__ == "__main__":
    from bench import report
    from simulate import evaluate

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("measurement", nargs="+", type=Path)
    for path in p.parse_args().measurement:
        data = json.loads(path.read_text(encoding="utf8"))
        if isinstance(data, list):
            frames = apply(data)
            data = frames
            print(path.name, evaluate([(f["detections"], f["gt"]) for f in frames]))
        else:
            frames = apply(data["frames"])
            data["frames"] = frames
            data["vote"] = True
            label = data.get("expected")
            if label:
                data["result"].update(
                    report(
                        [label] * len(frames),
                        [f["detections"] for f in frames],
                        [f["ms"] for f in frames],
                    )
                )
        print("changed", sum("raw_label" in d for f in frames for d in f["detections"]))
        path.with_name(path.stem + "_vote.json").write_text(
            json.dumps(data, ensure_ascii=False), encoding="utf8"
        )
