"""Offline RM2027 image coordinates. All detections are independent measurements."""

from pathlib import Path

import cv2
import numpy as np
import openvino as ov

BASE = Path(__file__).resolve().parent
LABELS = ("B1", "B3", "B4", "B7", "R1", "R3", "R4", "R7")
MODELS = ("legacy", "v1", "side", "n16", "n8", "s16", "s8", "wide", "adaptive")


def weights(model, assets):
    if model in ("wide", "adaptive"):
        model = "side"
    if model == "legacy":
        return assets / "yolov5.xml"
    if model in ("v1", "side"):
        return assets / ("armor_2027_side.xml" if model == "side" else "armor_2027.xml")
    if model not in MODELS:
        raise ValueError(model)
    return assets / f"{model}.xml"


def compact_ir(net, width=640, height=384):
    """Crop both axes of the stride-4 grid, keeping the original row pitch."""
    if not (0 < width <= 640 and 0 < height <= 640 and width % 8 == height % 8 == 0):
        raise ValueError("IR dimensions must be multiples of 8 up to 640")
    indices = (
        np.arange(160 * 160).reshape(160, 160)[: height // 4, : width // 4].ravel()
    )
    changed = 0
    for op in net.get_ops():
        if op.get_type_name() != "Constant":
            continue
        shape = list(op.output(0).shape)
        if shape not in ([25600, 8], [1, 25600, 1]):
            continue
        a = op.get_data()
        if shape == [25600, 8] and not np.array_equal(a[160, :2], [2, 6]):
            raise ValueError("Unrecognized center grid")
        trimmed = np.take(a, indices, axis=shape.index(25600))
        op.output(0).replace(ov.opset13.constant(trimmed).output(0))
        changed += 1
    if changed != 2:
        raise ValueError("Unexpected side model revision")
    net.get_parameters()[0].set_partial_shape(ov.PartialShape([1, 3, height, width]))
    net.validate_nodes_and_infer_types()
    if list(net.output().shape) != [1, len(indices), 22]:
        raise ValueError("Unexpected compact output")
    return net


def letterbox(im, center=False, height=640):
    h, w = im.shape[:2]
    scale = min(640 / w, height / h)
    nh, nw = max(1, round(h * scale)), max(1, round(w * scale))
    x, y = ((640 - nw) // 2, (height - nh) // 2) if center else (0, 0)
    buf = np.full((1, height, 640, 3), 114 if center else 0, np.uint8)
    cv2.resize(im, (nw, nh), dst=buf[0, y : y + nh, x : x + nw])
    return buf, np.array([x, y], np.float32), np.array([nw / w, nh / h], np.float32)


def decode(out, offset, ratio, shape, threshold, team="all"):
    # Both model families deliver TL, BL, BR, TR. Keep this order for export.
    if out.shape == (24, 8400):
        preds = out.T
        scores = preds[:, 4:12].max(axis=1)
        keep = scores >= threshold
        pred = preds[keep]
        tags = [LABELS[i] for i in pred[:, 4:12].argmax(axis=1)]
        pts = pred[:, 12:].reshape(-1, 4, 3)[:, :, :2]
        scores = scores[keep]
    elif out.shape[1] == 22:
        pred = out[out[:, 8] >= np.log(threshold / (1 - threshold))]
        colors = pred[:, 9:13].argmax(axis=1)
        numbers = pred[:, 13:22].argmax(axis=1)
        tags = [
            "BR"[c] + str(n or 7) if c < 2 and n < 7 else ""
            for c, n in zip(colors, numbers)
        ]
        scores = 1 / (1 + np.exp(-np.clip(pred[:, 8], -60, 60)))
        pts = pred[:, :8].reshape(-1, 4, 2)
    else:
        raise ValueError(f"Unknown IR layout {out.shape}")
    h, w = shape[:2]
    pts = (pts - offset) / ratio
    boxes, items = [], []
    for label, score, points in zip(tags, scores, pts):
        if label not in LABELS or (team != "all" and label[0] != team):
            continue
        if not np.isfinite(points).all() or not np.isfinite(score):
            continue
        a, b = points.min(0), points.max(0)
        if np.any(a < 0) or b[0] >= w or b[1] >= h or min(b - a) < 2:
            continue
        if (
            not cv2.isContourConvex(points)
            or cv2.contourArea(points, oriented=True) >= -4
        ):
            continue
        boxes.append(
            [*np.floor(a).astype(int).tolist(), *np.ceil(b - a).astype(int).tolist()]
        )
        items.append(
            {
                "label": label,
                "score": round(float(score), 5),
                "corners": points.astype(float).round(2).tolist(),
            }
        )
    if not items:
        return []
    indices = cv2.dnn.NMSBoxes(boxes, [d["score"] for d in items], 0.0, 0.35)
    return [items[int(i)] for i in np.asarray(indices).ravel()]


def tongji_order(points):
    """sp_vision_25 Armor.points uses TL, TR, BR, BL."""
    return [points[i] for i in (0, 3, 2, 1)]


class Detector:
    def __init__(self, model="s16", assets=BASE / "models", threads=4, center=False):
        self.model = model
        self.center = center
        path = weights(model, assets)
        if not path.is_file():
            raise FileNotFoundError(f"{path}: run prepare.py first")
        core = ov.Core()
        net = core.read_model(str(path))
        self.height = 384 if model in ("wide", "adaptive") else 640
        self.req = self.compile(core, net, 640, self.height, threads)
        if model == "adaptive":
            from adaptive import TILE

            self.small = self.compile(core, core.read_model(str(path)), *TILE, threads)
        self.last_mode = "full"

    @staticmethod
    def compile(core, net, width, height, threads):
        prep = ov.preprocess.PrePostProcessor(
            compact_ir(net, width, height) if (width, height) != (640, 640) else net
        )
        inp = prep.input()
        inp.tensor().set_element_type(ov.Type.u8).set_shape(
            [1, height, width, 3]
        ).set_layout(ov.Layout("NHWC")).set_color_format(ov.preprocess.ColorFormat.BGR)
        inp.model().set_layout(ov.Layout("NCHW"))
        inp.preprocess().convert_element_type(ov.Type.f32).convert_color(
            ov.preprocess.ColorFormat.RGB
        ).scale(255.0)
        return core.compile_model(
            prep.build(),
            "CPU",
            {"INFERENCE_NUM_THREADS": threads, "PERFORMANCE_HINT": "LATENCY"},
        ).create_infer_request()

    def __call__(self, im, threshold=None, team="all"):
        threshold = (
            (
                0.7
                if self.model in ("legacy", "v1", "side", "wide", "adaptive")
                else 0.35
            )
            if threshold is None
            else threshold
        )
        if not 0 < threshold < 1:
            raise ValueError("threshold must be in (0,1)")
        buf, offset, ratio = letterbox(im, self.center, self.height)
        if self.model == "adaptive":
            from adaptive import detect

            ds, self.last_mode = detect(
                self, buf, offset, ratio, im.shape, threshold, team
            )
            return ds
        out = self.req.infer([buf], share_inputs=True, share_outputs=True)[0][0]
        return decode(out, offset, ratio, im.shape, threshold, team)
