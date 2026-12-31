"""Adaptive offline inference on the current frame, with full-frame fallback."""

import cv2
import numpy as np

TILE = (256, 192)


def proposals(image):
    b, g, r = cv2.split(image)
    energy = cv2.min(cv2.subtract(cv2.max(b, r), g), cv2.absdiff(b, r))
    mask = cv2.threshold(energy, 42, 255, cv2.THRESH_BINARY)[1]
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if len(cs) > 220:
        return None
    boxes = []
    for c in cs:
        x, y, w, h = cv2.boundingRect(c)
        if h < 5 or w < 2 or w * h < 20 or w > 2 * h:
            continue
        patch = energy[y : y + h, x : x + w]
        if cv2.countNonZero(cv2.threshold(patch, 88, 255, 0)[1]) >= 4:
            boxes.append((x, y, x + w, y + h))
    return boxes


def tile_origin(boxes):
    if not boxes:
        return None
    rect = np.array(boxes)
    lo = rect[:, :2].min(0)
    hi = rect[:, 2:].max(0)
    if np.any(hi - lo > np.array(TILE) - 112):
        return None
    return tuple(
        map(
            int,
            np.clip(
                ((hi + lo - TILE + 8) // 16) * 8, 0, (640 - TILE[0], 384 - TILE[1])
            ),
        )
    )


def plan(boxes):
    """Group close proposals. Unbounded clutter runs the full image only once."""
    if not boxes or len(boxes) > 24:
        return []
    one = tile_origin(boxes)
    if one is not None:
        return [one]
    groups = []
    for box in sorted(boxes):
        for group in groups:
            if tile_origin([*group, box]) is not None:
                group.append(box)
                break
        else:
            if len(groups) >= 3 or tile_origin([box]) is None:
                return []
            groups.append([box])
    return [tile_origin(g) for g in groups]


def ownership(origins, idx, points):
    """Assign overlaps to the tile with the most padding, with deterministic ties."""
    center = points.mean(0)
    margins = []
    for x, y in origins:
        tw, th = TILE
        u, v = center - [x, y]
        margins.append(
            min(
                u if x else tw,
                v if y else th,
                tw - u if x + tw < 640 else tw,
                th - v if y + th < 384 else th,
            )
        )
    return margins[idx] >= 40 and idx == int(np.argmax(margins))


def infer(req, img, offset, ratio, shape, threshold, team):
    from detector import decode

    out = req.infer([np.ascontiguousarray(img)], share_inputs=True, share_outputs=True)[
        0
    ][0]
    return decode(out, offset, ratio, shape, threshold, team)


def review_box(boxes, ds, offset, ratio):
    # An oblique border is much thinner than its face-on neighbor.
    if len(ds) != 1 or ds[0]["score"] < 0.80:
        return None
    pts = np.float32(ds[0]["corners"]) * ratio + offset
    u, v = pts.mean(0)
    height = np.ptp(pts[:, 1])
    choices = []
    for x, y, r, b in boxes or ():
        h = b - y
        w = r - x
        cx, cy = (x + r) / 2, (y + b) / 2
        if (
            0.13 * h <= w <= 0.85 * h
            and 0.65 * height < h < 1.38 * height
            and 1.05 * height < abs(cx - u) < 5.5 * height
            and abs(cy - v) < 0.75 * height
        ):
            choices.append((cx, cy, h))
    return choices[0] if len(choices) == 1 else None


def detect(det, buf, offset, ratio, shape, threshold, team):
    boxes = proposals(buf[0])
    origins = plan(boxes)
    ds = []
    mode = "full"
    for i, xy in enumerate(origins):
        x, y = xy
        tw, th = TILE
        tile = buf[:, y : y + th, x : x + tw]
        found = infer(
            det.small, tile, offset - np.float32(xy), ratio, shape, threshold, team
        )
        ds.extend(
            d
            for d in found
            if ownership(origins, i, np.float32(d["corners"]) * ratio + offset)
        )
    if not ds:
        ds = infer(det.req, buf, offset, ratio, shape, threshold, team)
        if origins:
            mode = "fallback"
    else:
        ds.sort(key=lambda d: -d["score"])
        mode = f"tile{len(origins)}"
    candidate = review_box(boxes, ds, offset, ratio)
    if candidate:
        cx, cy, h = candidate
        tw, th = TILE
        x = int(np.clip(round(cx) - tw // 4, 0, 640 - tw // 2))
        y = int(np.clip(round(cy) - th // 4, 0, 384 - th // 2))
        zoom = cv2.resize(buf[0, y : y + th // 2, x : x + tw // 2], TILE)[None]
        # Map the zoomed pixel centers back using OpenCV's half-pixel convention.
        shift = 2 * (offset - np.float32([x, y])) + 0.5
        extra = infer(det.small, zoom, shift, ratio * 2, shape, threshold, team)
        mode += "+check"
        for d in extra:
            q = np.float32(d["corners"]) * ratio + offset
            if (
                d["label"] == ds[0]["label"]
                and np.linalg.norm(q.mean(0) - [cx, cy]) < 0.3 * h
                and 0.65 * h < np.ptp(q[:, 1]) < 1.3 * h
                and np.ptp(q[:, 0]) < h
            ):
                ds.append({**d, "review": True})
                break
    return ds, mode
