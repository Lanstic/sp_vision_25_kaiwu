"""Render a synchronized measurement comparison on the same clean source frames."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from measure import media
from panels import Panels
from render import GOLD, INK, LINE, MINT, MUTED, PANEL, WHITE, draw, encode, rect, txt


def viewport(frames, shape):
    # Choose one fixed crop for the entire clip. Never feed it into the detector.
    w, h = shape
    pts = [d["corners"] for f in frames for d in f["detections"]]
    if not pts:
        return np.array([0.0, 0.0]), min(766 / w, 388 / h)
    pts = np.asarray(pts).reshape(-1, 2)
    lo, hi = pts.min(0), pts.max(0)
    width = min(w, max(w * 0.34, (hi[0] - lo[0]) * 1.6, (hi[1] - lo[1]) * 3.1))
    height = width * 388 / 766
    center = (lo + hi) * 0.5
    center[1] -= height * 0.12
    offset = np.clip(
        center - [width / 2, height / 2], 0, [w - width, max(0, h - height)]
    )
    return offset, 766 / width


def backdrop(old, new, title):
    img = np.full((900, 1600, 3), INK, np.uint8)
    txt(img, 26, 38, "RM 2027", 32, MINT, True, True)
    txt(img, 201, 38, "同帧对照", 26, WHITE, True)
    txt(img, 390, 39, title, 21, MUTED)
    resolution = (
        "4K 原片"
        if (old["width"], old["height"]) == (3840, 2160)
        else f"{old['width']}×{old['height']}"
    )
    txt(img, 1260, 39, f"离线视觉    /    CPU  ·  {resolution}", 18, MUTED)
    for x, tag, desc, c in [
        (24, "A", "整帧识别", MUTED),
        (810, "B", "自适应区域 + 侧板复核", MINT),
    ]:
        rect(img, x, 78, 766, 51, PANEL)
        rect(img, x, 78, 4, 51, c)
        txt(img, x + 20, 103, tag, 23, c, True, True)
        txt(img, x + 57, 103, desc, 21, WHITE, True)
        rect(img, x, 518, 766, 3, c)
    for x in (24, 412):
        rect(img, x, 544, 378, 251, PANEL)
    rect(img, 810, 544, 766, 251, PANEL)
    txt(img, 832, 575, "全片统计", 20, WHITE, True)
    for x, label in [(1010, "双板帧"), (1194, "中位耗时"), (1392, "P95 耗时")]:
        txt(img, x, 575, label, 17, MUTED)
    for y, m, c in [(622, old, WHITE), (665, new, MINT)]:
        r = m["result"]
        txt(img, 832, y, m["model"].upper(), 20, c, True, True)
        txt(img, 1010, y, str(r["dual"]), 23, c, True, True)
        txt(img, 1194, y, f"{r['p50_ms']:.1f} ms", 21, c, True, True)
        txt(img, 1392, y, f"{r['p95_ms']:.1f} ms", 21, c, True, True)
    txt(img, 832, 712, "每帧推理耗时", 15, MUTED)
    scale = max(1, max(f["ms"] for d in (old, new) for f in d["frames"]))
    for d, c in [(old, MUTED), (new, MINT)]:
        pts = np.array(
            [
                (
                    1000 + i * 551 / max(1, len(d["frames"]) - 1),
                    778 - 81 * f["ms"] / scale,
                )
                for i, f in enumerate(d["frames"])
            ],
            np.int32,
        )
        cv2.polylines(img, [pts], False, c, 1, cv2.LINE_AA)
    for i, (a, b) in enumerate(zip(old["frames"], new["frames"], strict=True)):
        lo, hi = [int(1552 * j / len(new["frames"])) for j in (i, i + 1)]
        delta = len(b["detections"]) - len(a["detections"])
        rect(
            img,
            24 + lo,
            818,
            max(1, hi - lo),
            9,
            GOLD if delta > 0 else LINE if delta == 0 else (65, 65, 245),
        )
    txt(img, 610, 862, "黄色为新版多检出板的帧    /    仅显示当前帧观测", 17, MUTED)
    return img


def detail(img, src, p, k):
    x = 24 + 388 * k
    txt(img, x + 14, 568, f"B / {k + 1:02d}", 17, MUTED, True, True)
    if p is None:
        txt(img, x + 108, 669, "本帧无对应装甲板", 18, MUTED)
        return
    d = p.detection
    txt(img, x + 104, 568, d["label"], 21, MINT, True, True)
    txt(img, x + 155, 568, f"{d['score']:.3f}", 17, WHITE, True, True)
    if d.get("review"):
        txt(img, x + 274, 568, "复核通过", 17, GOLD, True)
    scale = p.zoom * 0.72
    cx, cy = p.center
    warp = np.float64([[scale, 0, 179 - scale * cx], [0, scale, 97 - scale * cy]])
    crop = cv2.warpAffine(src, warp, (358, 194), flags=cv2.INTER_CUBIC, borderValue=INK)
    draw(crop, (np.asarray(d["corners"]) - p.center) * scale + [179, 97], True)
    img[590:784, x + 10 : x + 368] = crop


def make(src, old_path, new_path, dest, title):
    a, b = [json.loads(p.read_text(encoding="utf8")) for p in (old_path, new_path)]
    if (a["model"], b["model"]) != ("wide", "adaptive") or not a["frames"]:
        raise ValueError("Expected wide and adaptive logs from audit.py")
    if dest.resolve() == src.resolve():
        raise ValueError("Choose an output distinct from the input video")
    cap, shape, fps = media(src)
    for obj in (a, b):
        if (
            shape != [obj["width"], obj["height"]]
            or abs(obj["fps"] - fps) > 0.01
            or obj["source"] != src.name
            or obj["stride"] != a["stride"]
        ):
            raise ValueError("Mismatched video and logs")
    if [f["index"] for f in a["frames"]] != [f["index"] for f in b["frames"]]:
        raise ValueError("Comparison requires the exact same frame indices")
    base = backdrop(a, b, title)
    dest.parent.mkdir(exist_ok=True, parents=True)
    origin, scale = viewport(a["frames"] + b["frames"], shape)
    warp = np.float64([[scale, 0, -scale * origin[0]], [0, scale, -scale * origin[1]]])
    preview = next(
        (
            i
            for i, f in enumerate(b["frames"])
            if any(d.get("review") for d in f["detections"])
        ),
        0,
    )
    proc = encode(dest, fps / a["stride"])
    panels = Panels()
    count = len(a["frames"])
    index = -1
    try:
        for i, (left, right) in enumerate(zip(a["frames"], b["frames"], strict=True)):
            while index < left["index"]:
                if not cap.grab():
                    raise OSError("Unexpected EOF")
                index += 1
            ok, frame = cap.retrieve()
            if not ok:
                raise OSError(f"Bad frame {index}")
            out = base.copy()
            scene = cv2.warpAffine(frame, warp, (766, 388), flags=cv2.INTER_LINEAR)
            for x, f in [(24, left), (810, right)]:
                view = scene.copy()
                ds = f["detections"]
                txt(out, x + 508, 103, f"{len(ds)} 块", 19, WHITE, True)
                txt(out, x + 617, 103, f"{f['ms']:6.1f} ms", 21, WHITE, True, True)
                for d in ds:
                    pts = (np.asarray(d["corners"]) - origin) * scale
                    draw(view, pts)
                    l, t = np.clip(pts.min(0).astype(int) - [0, 31], [0, 0], [661, 361])
                    shade = GOLD if d.get("review") else MINT
                    rect(view, l, t, 102, 26, INK)
                    txt(
                        view,
                        l + 7,
                        t + 13,
                        f"{d['label']} {d['score']:.2f}",
                        18,
                        shade,
                        True,
                        True,
                    )
                out[129:517, x : x + 766] = view
            for k, panel in enumerate(panels.step(right["detections"])):
                detail(out, frame, panel, k)
            rect(out, 24 + int(1551 * i / max(1, count - 1)), 812, 3, 21, WHITE)
            rect(out, 1000 + int(551 * i / max(1, count - 1)), 696, 1, 84, WHITE)
            txt(
                out,
                24,
                862,
                f"{right['t']:05.2f} s    /    {i + 1:03d} of {count:03d}",
                21,
                WHITE,
                True,
                True,
            )
            txt(out, 1342, 862, f"SRC   {index:05d}", 18, MUTED, True, True)
            if i == preview:
                cv2.imwrite(
                    str(dest.with_suffix(".jpg")), out, [cv2.IMWRITE_JPEG_QUALITY, 96]
                )
            proc.stdin.write(out.tobytes())
    finally:
        cap.release()
        proc.stdin.close()
        if proc.wait():
            raise OSError("Video encoding failed")


if __name__ == "__main__":
    cv2.setNumThreads(1)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--title", default="同一素材   /   相同时间戳")
    args = parser.parse_args()
    make(args.video, args.old, args.new, args.output, args.title)
