"""Visualize the controlled 180-frame test with both raw and voted numbers."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from detector import BASE
from render import (
    GOLD,
    INK,
    LINE,
    MINT,
    MUTED,
    PANEL,
    WHITE,
    color,
    draw,
    encode,
    rect,
    txt,
)
from simulate import frame, patches
from vote import apply


def movie(root, log):
    raw = json.loads(log.read_text())
    voted = apply(raw)
    patch = patches(root)
    dest = log.with_name("red_blue.mp4")
    out = encode(dest, 30)
    try:
        for i, f in enumerate(voted):
            src, gt = frame(i, patch)
            raw_ds = raw[i]["detections"]
            ds = f["detections"]
            view = np.full((900, 1600, 3), INK, np.uint8)
            txt(view, 32, 48, "RM 2027", 34, MINT, True, True)
            txt(view, 219, 48, "红蓝混合仿真", 29, WHITE, True)
            txt(view, 1120, 48, "人工标角   /   受控消失   /   独立检测", 22, MUTED)
            scene = cv2.resize(src, (1216, 684), interpolation=cv2.INTER_CUBIC)
            for pts in gt.values():
                cv2.polylines(
                    scene,
                    [np.rint(pts * 1.9).astype(np.int32)],
                    True,
                    GOLD,
                    1,
                    cv2.LINE_AA,
                )
            for d in ds:
                q = np.array(d["corners"]) * 1.9
                draw(scene, q)
                x, y = q.min(0).astype(int)
                txt(scene, x, y - 21, d["label"], 25, color(d), True, True)
            view[100:784, 32:1248] = scene
            rect(view, 1268, 100, 300, 684, PANEL)
            stage = (
                "双板消失"
                if not gt
                else "红板独显"
                if len(gt) == 1 and "R7" in gt
                else "蓝板独显"
                if len(gt) == 1
                else "运动模糊"
                if 25 <= i < 48
                else "红蓝同屏"
            )
            txt(view, 1294, 145, stage, 27, WHITE, True)
            for j, (title, labels) in enumerate(
                [
                    ("设定编号", gt),
                    ("单帧输出", [d["label"] for d in raw_ds]),
                    ("投票后编号", [d["label"] for d in ds]),
                ]
            ):
                y = 241 + j * 125
                txt(view, 1294, y, title, 20, MUTED)
                txt(
                    view,
                    1294,
                    y + 49,
                    "   ".join(sorted(labels)) or "--",
                    34,
                    MINT if j == 2 else WHITE,
                    True,
                    True,
                )
            rect(view, 1294, 618, 246, 1, LINE)
            txt(view, 1294, 667, "累计改号", 18, MUTED)
            txt(
                view,
                1294,
                723,
                str(
                    sum(
                        "raw_label" in d
                        for row in voted[: i + 1]
                        for d in row["detections"]
                    )
                ),
                34,
                GOLD,
                True,
                True,
            )
            rect(view, 32, 805, 1536, 6, LINE)
            rect(view, 32, 805, int(1536 * (i + 1) / len(raw)), 6, MINT)
            txt(
                view,
                32,
                853,
                f"{i + 1:03d} / {len(raw)}     {i / 30:.2f} s",
                21,
                WHITE,
                True,
                True,
            )
            txt(
                view,
                900,
                853,
                "黄线为设定角点     /     绿线为检测结果     /     无历史补框",
                21,
                MUTED,
            )
            if i == 3:
                cv2.imwrite(str(dest.with_suffix(".jpg")), view)
            out.stdin.write(view.tobytes())
    finally:
        out.stdin.close()
        if out.wait():
            raise OSError("Encoding failed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--log", type=Path, default=BASE / "results/simulation_wide.json")
    args = p.parse_args()
    cv2.setNumThreads(1)
    movie(args.root, args.log)
