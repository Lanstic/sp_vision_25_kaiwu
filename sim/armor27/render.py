"""H.264 visual report with full view, independent high-resolution crops and a count timeline."""

import argparse
import json
import subprocess
from functools import lru_cache
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from measure import media
from panels import Panels, area

INK = (27, 20, 14)
PANEL = (42, 32, 23)
WHITE = (249, 246, 238)
MUTED = (184, 165, 143)
MINT = (192, 235, 106)
LINE = (75, 56, 40)
BLUE = (255, 175, 75)
RED = (96, 100, 255)
GOLD = (98, 213, 251)
SIZE = (1600, 900)


@lru_cache(48)
def font(size, bold, mono):
    files = (
        ["consolab.ttf" if bold else "consola.ttf"]
        if mono
        else ["msyhbd.ttc" if bold else "msyh.ttc"]
    )
    files.extend(
        ["/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", "DejaVuSans.ttf"]
    )
    for f in files:
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    raise OSError("Install Microsoft YaHei or Noto Sans CJK")


@lru_cache(512)
def glyph(s, sz, bold, mono):
    f = font(sz, bold, mono)
    l, t, r, b = f.getbbox(s)
    alpha = Image.new("L", (r - l + 2, b - t + 2))
    ImageDraw.Draw(alpha).text((1 - l, 1 - t), s, font=f, fill=255)
    return np.asarray(alpha, dtype=np.float32)[:, :, None] / 255


def txt(dst, x, y, s, sz=20, col=WHITE, bold=False, mono=False):
    alpha = glyph(str(s), sz, bold, mono)
    h, w = alpha.shape[:2]
    y -= h // 2
    if x < 0 or x + w > dst.shape[1] or y < 0 or y + h > dst.shape[0]:
        raise ValueError(f"text outside canvas {x=} {y=} {s}")
    a = dst[y : y + h, x : x + w]
    a[:] = a * (1 - alpha) + np.asarray(col, np.float32) * alpha


def rect(im, x, y, w, h, color):
    im[y : y + h, x : x + w] = color


def draw(im, points, detail=False):
    q = np.rint(points).astype(np.int32)
    cv2.polylines(im, [q], True, INK, 4, cv2.LINE_AA)
    cv2.polylines(im, [q], True, MINT, 2, cv2.LINE_AA)
    for i, pt in enumerate(q):
        cv2.circle(im, pt, 6 if detail else 3, INK, -1, cv2.LINE_AA)
        cv2.circle(
            im, pt, 4 if detail else 2, GOLD if i == 0 else WHITE, -1, cv2.LINE_AA
        )
        if detail:
            s = ("0 TL", "1 BL", "2 BR", "3 TR")[i]
            x = int(np.clip(pt[0] + (5 if i >= 2 else -49), 0, im.shape[1] - 46))
            y = int(np.clip(pt[1] + (-19 if i in (0, 3) else 19), 12, im.shape[0] - 12))
            rect(im, x, y - 11, 46, 22, INK)
            txt(im, x + 4, y, s, 16, GOLD if i == 0 else WHITE, True, True)


def color(d):
    return BLUE if d["label"][0] == "B" else RED


def details(out, src, d, k, panel=None):
    y = 90 + 348 * k
    rect(out, 1228, y, 348, 336, PANEL)
    txt(out, 1246, y + 24, f"0{k + 1}", 18, MUTED, True, True)
    if not d:
        txt(out, 1287, y + 24, "当前帧无检测", 17, MUTED)
        cv2.line(out, (1250, y + 48), (1554, y + 48), LINE)
        for x in (1385, 1400, 1415):
            cv2.circle(out, (x, y + 184), 3, LINE, -1)
        return
    pts = np.array(d["corners"])
    a, b = pts.min(0), pts.max(0)
    cx, cy = panel.center if panel else (a + b) / 2
    zoom = panel.zoom if panel else min(185 / (b - a)[0], 173 / (b - a)[1])
    txt(out, 1287, y + 24, d["label"], 26, color(d), True, True)
    txt(out, 1346, y + 24, f"{d['score']:.3f}", 20, WHITE, True, True)
    txt(
        out,
        1454,
        y + 24,
        f"{round(b[0] - a[0])}×{round(b[1] - a[1])}",
        17,
        MUTED,
        False,
        True,
    )
    m = np.float64([[zoom, 0, 162 - zoom * cx], [0, zoom, 138 - zoom * cy]])
    crop = cv2.warpAffine(src, m, (324, 276), flags=cv2.INTER_CUBIC, borderValue=INK)
    draw(crop, (pts - [cx, cy]) * zoom + [162, 138], True)
    if d.get("review"):
        rect(crop, 0, 0, 82, 24, INK)
        txt(crop, 6, 12, "二次确认", 16, GOLD, True)
    out[y + 48 : y + 324, 1240:1564] = crop


def template(info, title):
    out = np.full((900, 1600, 3), INK, np.uint8)
    rect(out, 24, 26, 7, 35, MINT)
    txt(out, 47, 42, "RM 2027", 32, WHITE, True, True)
    txt(out, 204, 42, "装甲板回放", 26, WHITE, True)
    txt(out, 389, 42, title, 22, MUTED)
    txt(out, 1050, 42, info["model"].upper() + "  /  CPU", 18, MUTED, True, True)
    txt(out, 1240, 42, "本帧检出", 19, MUTED)
    txt(out, 24, 792, "装甲板数量", 17, MUTED)
    for i, (label, c) in enumerate([("0", LINE), ("1", BLUE), ("2+", MINT)]):
        rect(out, 164 + 65 * i, 787, 10, 10, c)
        txt(out, 182 + 65 * i, 792, label, 16, WHITE, False, True)
    txt(out, 805, 792, "角点顺序", 17, MUTED)
    txt(out, 898, 792, "TL   BL   BR   TR", 18, WHITE, True, True)
    txt(out, 1229, 792, "局部放大", 18, WHITE, True)
    txt(out, 1335, 792, "原片像素  /  宽 × 高", 16, MUTED)
    frames = info["frames"]
    for i, f in enumerate(frames):
        cnt = len(f["detections"])
        x = 24 + int(i * 1552 / len(frames))
        x2 = 24 + int((i + 1) * 1552 / len(frames))
        rect(out, x, 821, max(1, x2 - x), 10, [LINE, BLUE, MINT][min(cnt, 2)])
    return out


def compose(src, info, base, i, panels=None):
    out = base.copy()
    frames = info["frames"]
    f = frames[i]
    ds = sorted(f["detections"], key=area, reverse=True)
    h, w = src.shape[:2]
    scale = min(1184 / w, 666 / h)
    sw, sh = round(w * scale), round(h * scale)
    dx, dy = 24 + (1184 - sw) // 2, 99 + (666 - sh) // 2
    scene = cv2.resize(src, (sw, sh), interpolation=cv2.INTER_LINEAR)
    for d in ds:
        q = np.asarray(d["corners"]) * [sw / w, sh / h]
        draw(scene, q)
        x, y = np.rint(q.min(0)).astype(int)
        x = max(0, min(sw - 50, x))
        y = min(sh - 26, max(0, y - 31))
        rect(scene, x, y, 46, 25, INK)
        rect(scene, x, y, 4, 25, color(d))
        if sw >= 50 and sh >= 26:
            txt(scene, x + 11, y + 12, d["label"], 19, color(d), True, True)
    out[dy : dy + sh, dx : dx + sw] = scene
    for k in range(2):
        if panels is None:
            details(out, src, ds[k] if k < len(ds) else None, k)
        else:
            p = panels[k]
            details(out, src, p.detection if p else None, k, p)
    txt(out, 1344, 42, str(len(ds)), 28, MINT, True, True)
    txt(out, 1410, 42, f"{f['ms']:6.1f} ms", 22, WHITE, True, True)
    x = 24 + int((i + 0.5) / len(frames) * 1552)
    rect(out, x - 1, 815, 3, 22, WHITE)
    txt(
        out,
        24,
        862,
        f"{f['t']:06.2f} s  /  {len(frames) * info['stride'] / info['fps']:06.2f} s",
        19,
        WHITE,
        True,
        True,
    )
    txt(out, 338, 862, f"SRC  {f['index']:05d}     {w} x {h}", 18, MUTED, False, True)
    note = (
        "编号投票     /     分数为原始检测值"
        if info.get("vote")
        else "单帧独立识别     /     无历史补框"
    )
    txt(out, 870, 862, note, 17, MUTED)
    txt(out, 1365, 862, f"{i + 1:05d}   /   {len(frames):05d}", 19, WHITE, True, True)
    return out


def encode(output, fps):
    return subprocess.Popen(
        [
            imageio_ffmpeg.get_ffmpeg_exe(),
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-s",
            "1600x900",
            "-pix_fmt",
            "bgr24",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "3",
            "-preset",
            "veryfast",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output),
        ],
        stdin=subprocess.PIPE,
    )


def render(path, measurement, dest, title, poster=False, stable=True):
    if path.resolve() == dest.resolve():
        raise ValueError("Choose an output distinct from the input video")
    info = json.loads(measurement.read_text(encoding="utf8"))
    cap, shape, fps = media(path)
    if (
        shape != [info["width"], info["height"]]
        or path.name != info["source"]
        or abs(fps - info["fps"]) > 0.01
    ):
        raise ValueError("Measurement and video do not match")
    dest.parent.mkdir(exist_ok=True, parents=True)
    base = template(info, title)
    views = Panels() if stable else None
    idx = -1
    proc = None
    preview = next(
        (i for i, f in enumerate(info["frames"]) if len(f["detections"]) > 1), 0
    )
    try:
        if not poster:
            proc = encode(dest, fps / info["stride"])
        for i, f in enumerate(info["frames"]):
            while idx < f["index"]:
                if not cap.grab():
                    raise OSError(f"Missing source frame {idx + 1}")
                idx += 1
            panels = views.step(f["detections"]) if views else None
            if poster and i != preview:
                continue
            ok, im = cap.retrieve()
            if not ok:
                raise OSError(f"Failed at {idx}")
            out = compose(im, info, base, i, panels)
            if i == preview:
                cv2.imwrite(
                    str(dest.with_suffix(".jpg")), out, [cv2.IMWRITE_JPEG_QUALITY, 96]
                )
                if poster:
                    return
            proc.stdin.write(out.tobytes())
    finally:
        cap.release()
        if proc:
            proc.stdin.close()
            if proc.wait():
                raise RuntimeError("H.264 encoding failed")
    print(dest, flush=True)


if __name__ == "__main__":
    cv2.setNumThreads(1)
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("json", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--title", default="离线视觉测试")
    p.add_argument("--poster", action="store_true")
    p.add_argument(
        "--area-order",
        action="store_true",
        help="Use the original per-frame panel order",
    )
    a = p.parse_args()
    render(a.source, a.json, a.output, a.title, a.poster, not a.area_order)
