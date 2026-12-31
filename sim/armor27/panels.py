"""Display-only continuity. A slot never produces a measurement."""

import itertools
from dataclasses import dataclass

import cv2
import numpy as np


def area(d):
    return cv2.contourArea(np.float32(d["corners"]))


@dataclass
class Panel:
    detection: dict
    center: np.ndarray
    height: float
    zoom: float
    age: int = 1

    @classmethod
    def create(cls, d):
        pts = np.asarray(d["corners"])
        w, h = np.maximum(np.ptp(pts, 0), 1)
        return cls(d, (pts.min(0) + pts.max(0)) * 0.5, h, min(185 / w, 173 / h))


def cost(old, new):
    if not old or old.detection["label"] != new.detection["label"]:
        return None
    ratio = old.height / new.height
    delta = np.linalg.norm(old.center - new.center) / max(old.height, new.height)
    if delta > 0.95 or ratio < 0.55 or ratio > 1.8:
        return None
    return float(delta + abs(np.log(ratio)) * 0.15)


class Panels:
    """Maintain two fixed viewports. Only live, consecutive observations can be linked."""

    def __init__(self):
        self.previous = [None, None]

    def step(self, ds):
        entries = [Panel.create(d) for d in sorted(ds, key=area, reverse=True)[:2]]
        pairs = []
        for slots in itertools.permutations((0, 1), len(entries)):
            links = [
                cost(self.previous[k], p) for p, k in zip(entries, slots, strict=True)
            ]
            pairs.append((sum(3.0 if v is None else v for v in links), slots, links))
        _, assignment, links = min(pairs)
        active = [None, None]
        for p, slot, link in zip(entries, assignment, links, strict=True):
            prev = self.previous[slot]
            if link is not None:
                p.age = prev.age + 1
                # Smooth the crop scale only. Original polygon coordinates stay intact.
                p.zoom = min(p.zoom * 1.13, prev.zoom * 0.74 + p.zoom * 0.26)
            active[slot] = p
        self.previous = active
        return active


def consistency(frames):
    """Count swaps when both panels stay visible, and scale change for matched views."""
    views = Panels()
    by_area = [None, None]
    prev = [None, None]
    raw_jumps = []
    filtered_jumps = []
    n = old_swaps = new_swaps = 0
    for f in frames:
        active = views.step(f["detections"])
        current = sorted([p for p in active if p], key=lambda p: -area(p.detection))
        if len(current) == 2 and all(by_area):
            links = [cost(old, p) for old, p in zip(prev, active, strict=True)]
            if all(v is not None for v in links):
                n += 1
                old_swaps += int(
                    (by_area[0].center[0] < by_area[1].center[0])
                    != (current[0].center[0] < current[1].center[0])
                )
                new_swaps += int(
                    (prev[0].center[0] < prev[1].center[0])
                    != (active[0].center[0] < active[1].center[0])
                )
        for old, p in zip(prev, active, strict=True):
            if p and p.age > 1:
                raw_jumps.append(
                    abs(
                        np.log(
                            Panel.create(p.detection).zoom
                            / Panel.create(old.detection).zoom
                        )
                    )
                )
                filtered_jumps.append(abs(np.log(p.zoom / old.zoom)))
        prev = active
        by_area = current if len(current) == 2 else [None, None]
    return {
        "consecutive_pairs": n,
        "area_order_reversals": old_swaps,
        "panel_reversals": new_swaps,
        "mean_log_zoom_step": [
            round(float(np.mean(s)), 5) if s else None
            for s in [raw_jumps, filtered_jumps]
        ],
    }
