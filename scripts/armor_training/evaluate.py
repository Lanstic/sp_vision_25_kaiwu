"""Evaluate the IR using the image layout, score and NMS rules of the C++ parser."""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import openvino as ov
from armor_paths import DATA_ROOT, MODEL_PATH


class Inference:
    def __init__(self, model):
        core = ov.Core()
        prep = ov.preprocess.PrePostProcessor(core.read_model(str(model)))
        inp = prep.input()
        inp.tensor().set_element_type(ov.Type.u8).set_shape([1, 640, 640, 3]).set_layout(
            ov.Layout("NHWC")
        ).set_color_format(ov.preprocess.ColorFormat.BGR)
        inp.model().set_layout(ov.Layout("NCHW"))
        inp.preprocess().convert_element_type(ov.Type.f32).convert_color(
            ov.preprocess.ColorFormat.RGB
        ).scale(255.0)
        self.run = core.compile_model(
            prep.build(), "CPU", {"INFERENCE_NUM_THREADS": 6}
        ).create_infer_request()

    def __call__(self, bgr):
        h, w = bgr.shape[:2]
        scale = 640.0 / max(h, w)
        img = np.zeros((1, 640, 640, 3), dtype=np.uint8)
        H, W = int(h * scale), int(w * scale)
        img[0, :H, :W] = cv2.resize(bgr, (W, H))
        out = self.run.infer([img], share_outputs=True)[0][0]
        rows = out[out[:, 8] > np.log(0.7 / 0.3)]
        if not len(rows):
            return []
        scores = 1.0 / (1 + np.exp(-rows[:, 8]))
        points = rows[:, :8].reshape(-1, 4, 2) / scale
        boxes = np.hstack([points.min(1), np.ptp(points, axis=1)]).astype(int)
        results = []
        for i in cv2.dnn.NMSBoxes(boxes.tolist(), scores.tolist(), 0.7, 0.3):
            num = int(rows[i, 13:22].argmax())
            if num in (7, 8):  # base or not_armor rejected for small armor in YOLOV5
                continue
            results.append(
                {
                    "red": int(rows[i, 9:13].argmax()),
                    "number": num or 7,
                    "score": float(scores[i]),
                    "points": points[i].tolist(),
                }
            )
        return results


def overlap(a, b):
    a, b = np.asarray(a), np.asarray(b)
    mins = np.maximum(a.min(0), b.min(0))
    maxs = np.minimum(a.max(0), b.max(0))
    area = np.maximum(maxs - mins, 0).prod()
    return area / (np.ptp(a, axis=0).prod() + np.ptp(b, axis=0).prod() - area)


def summarize(samples):
    total, labeled, predicted, matches, correct, hits, classified = 0, 0, 0, 0, 0, 0, 0
    dual_frames, both_detected = 0, 0
    errors = []
    for row, detections in samples:
        total += 1
        remaining = list(row["points"])
        labeled += len(remaining)
        predicted += len(detections)
        frame_correct = 0
        for j, det in enumerate(detections):
            right = det["red"] == row["red"] and det["number"] == row["number"]
            if j == 0 and right:
                classified += 1
            if not remaining:
                continue
            ious = [overlap(det["points"], q) for q in remaining]
            if max(ious) < 0.5:
                continue
            target = remaining.pop(int(np.argmax(ious)))
            errors.extend(np.linalg.norm(np.asarray(det["points"]) - target, axis=1).tolist())
            matches += 1
            frame_correct += int(right)
        correct += frame_correct
        hits += int(frame_correct > 0)
        if len(row["points"]) == 2:
            dual_frames += 1
            both_detected += int(frame_correct == 2)
    return {
        "frames": total,
        "labeled": labeled,
        "predicted": predicted,
        "matched": matches,
        "correct": correct,
        "top1_frames": classified,
        "localized_frames": hits,
        "dual_frames": dual_frames,
        "both_detected": both_detected,
        "precision": round(correct / max(predicted, 1), 5),
        "recall": round(correct / max(labeled, 1), 5),
        "mean_corner_px": round(float(np.mean(errors)), 3) if errors else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DATA_ROOT)
    parser.add_argument("--model", type=Path, default=MODEL_PATH)
    parser.add_argument(
        "--image", type=Path, help="Print detections for a single image without labels"
    )
    parser.add_argument("--split", choices=["val", "test"], default="test")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    detector = Inference(args.model)
    if args.image:
        frame = cv2.imread(str(args.image))
        if frame is None:
            parser.error(f"Cannot read {args.image}")
        print(json.dumps(detector(frame), indent=2))
        return
    groups = defaultdict(list)
    stem = args.root / f"{args.model.stem}_{args.split}"
    with (args.root / "labels.jsonl").open() as labels, stem.with_suffix(".jsonl").open("w") as out:
        for row in map(json.loads, labels):
            if row["split"] != args.split:
                continue
            detections = detector(cv2.imread(str(args.root / row["path"])))
            clip = row["path"].split("/")[1]
            groups[clip].append((row, detections))
            groups["all"].append((row, detections))
            print(json.dumps({"path": row["path"], "detections": detections}), file=out)
    if not groups:
        raise ValueError("No frames")
    metrics = {key: summarize(rows) for key, rows in groups.items()}
    stem.with_suffix(".json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(metrics["all"])


if __name__ == "__main__":
    main()
