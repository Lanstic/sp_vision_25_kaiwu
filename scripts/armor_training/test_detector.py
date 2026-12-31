"""Fast interface and regression checks, no GPU or source videos required."""

import json
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch
from armor_paths import MODEL_PATH
from evaluate import Inference, summarize
from label import annotate
from model import Deploy, grid
from train import load_split, loss

ROOT = Path(__file__).resolve().parents[2]
MODEL = ROOT / MODEL_PATH
SPIN_FRAME = ROOT / "build/new_armor/frame_466_input.png"


class DetectorTests(unittest.TestCase):
    def test_parser_layout(self):
        logits = torch.zeros(1, 15, 160, 160)
        logits[:, 8] = -8
        logits[:, 8, 10, 10] = 6
        logits[:, 8, 10, 11] = 3
        logits[0, :8, 10, 10] = torch.tensor([-1, -1, -1, 1, 1, 1, 1, -1])
        logits[:, 9, 10, 10] = 5  # blue
        logits[:, 14, 10, 10] = 5  # 7
        output = Deploy(torch.nn.Identity())(logits)
        self.assertEqual(tuple(output.shape), (1, 25600, 22))
        selected = output[0, output[0, :, 8] > 0]
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0, :8].tolist(), [26, 26, 26, 58, 58, 58, 58, 26])
        self.assertEqual(selected[0, 9:13].argmax().item(), 0)
        self.assertEqual(selected[0, 13:].argmax().item(), 0)

    def test_empty_slot_is_background(self):
        # One real plate outside this crop, one unused slot. Neither is at the origin.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cv2.imwrite(str(root / "frame.jpg"), np.zeros((720, 1280, 3), np.uint8))
            row = {
                "path": "frame.jpg",
                "split": "val",
                "red": 0,
                "number": 7,
                "points": [[[100, 100], [100, 140], [140, 140], [140, 100]]],
            }
            (root / "labels.jsonl").write_text(json.dumps(row))
            _, points, labels = load_split(root, "val", torch.device("cpu"))
        pred = torch.zeros(1, 15, 4, 4)
        pred[:, 8] = -10
        terms = loss(pred, points, labels, grid(16, "cpu"))
        self.assertLess(terms.sum().item(), 1e-6)

    def test_match_is_one_to_one(self):
        q = [[5, 5], [5, 15], [15, 15], [15, 5]]
        row = {"red": 1, "number": 4, "points": [q]}
        det = {**row, "points": q}
        result = summarize([(row, [det, det])])
        self.assertEqual(result["correct"], 1)
        self.assertEqual(result["precision"], 0.5)

    def test_pair_requires_two_correct_matches(self):
        left = np.array([[5, 5], [5, 15], [15, 15], [15, 5]])
        right = left + [35, 0]
        row = {"red": 0, "number": 7, "points": [left, right]}
        a, b = ({**row, "points": q} for q in (left, right))
        result = summarize([(row, [a, a]), (row, [a, {**b, "number": 1}]), (row, [b, a])])
        self.assertEqual(result["localized_frames"], 3)
        self.assertEqual(result["dual_frames"], 3)
        self.assertEqual(result["both_detected"], 1)

    def test_partial_side_requires_nearby_plate(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "40" / "frame.png"
            path.parent.mkdir()
            img = np.zeros((720, 1280, 3), np.uint8)
            # The body of the robot hides the vertical edge on the left.
            side = np.int32([[680, 420], [710, 413], [718, 463], [688, 470]])
            cv2.polylines(img, [side], False, (255, 0, 0), 2)
            cv2.imwrite(str(path), img)
            self.assertEqual(annotate(path, False), [])
            cv2.rectangle(img, (500, 420), (554, 470), (255, 0, 0), 2)
            cv2.imwrite(str(path), img)
            boxes = annotate(path, False)
            self.assertEqual(len(boxes), 2)
            np.testing.assert_allclose(boxes[1], side[[0, 3, 2, 1]], atol=2)

    def test_ir_on_black_frame(self):
        self.assertEqual(Inference(MODEL)(np.zeros((540, 720, 3), np.uint8)), [])

    @unittest.skipUnless(SPIN_FRAME.is_file(), "Requires the spin replay sample from the bundle")
    def test_blue7_spin_side_plate(self):
        image = cv2.imread(str(SPIN_FRAME))
        self.assertEqual(image.shape, (360, 640, 3))
        detections = Inference(MODEL)(image)
        self.assertEqual(len(detections), 2)
        centers = []
        for det in detections:
            self.assertEqual((det["red"], det["number"]), (0, 7))
            self.assertGreaterEqual(det["score"], 0.7)
            centers.append(np.mean(det["points"], axis=0).tolist())
        np.testing.assert_allclose(sorted(centers), [[256, 233], [347, 230]], atol=5)


if __name__ == "__main__":
    unittest.main()
