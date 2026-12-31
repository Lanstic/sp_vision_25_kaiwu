import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from adaptive import detect, ownership, plan, proposals, review_box
from detector import BASE, Detector
from measure import FrameSummary, measure
from panels import Panels, consistency


def marker(x, label="B7", width=16, y=200):
    return {
        "label": label,
        "score": 0.95,
        "corners": [[x, y], [x, y + 20], [x + width, y + 20], [x + width, y]],
    }


class TileTests(unittest.TestCase):
    def test_multi_team_and_bounds(self):
        buf = np.zeros((384, 640, 3), np.uint8)
        self.assertFalse(plan(proposals(buf)))
        buf[0:20, 0:20, 0] = 220
        buf[360:380, 610:630, 2] = 200
        self.assertEqual(plan(proposals(buf)), [(0, 0), (384, 192)])
        self.assertFalse(plan([(0, 0, 230, 204)]))
        self.assertFalse(
            plan(
                [
                    (0, 0, 12, 13),
                    (303, 20, 322, 42),
                    (130, 161, 144, 180),
                    (620, 330, 631, 351),
                ]
            )
        )

    def test_boundary_owned_once(self):
        origins = [(0, 64), (104, 64)]
        for center in range(120, 230):
            pts = np.float32(marker(center, y=130)["corners"])
            self.assertEqual(sum(ownership(origins, i, pts) for i in range(2)), 1)

    def test_check_requires_one_candidate(self):
        matches = [marker(300)]
        box = (240, 200, 248, 221)
        self.assertIsNotNone(review_box([box], matches, 0, 1))
        self.assertIsNone(review_box([box, box], matches, 0, 1))
        self.assertIsNone(review_box([box], matches * 2, 0, 1))
        self.assertIsNone(review_box([(240, 120, 246, 139)], matches, 0, 1))

    def test_reject_wrong_id_and_color(self):
        det = SimpleNamespace(req="full", small="small")
        buf = np.zeros((1, 384, 640, 3), np.uint8)
        args = (det, buf, np.zeros(2), np.ones(2), (384, 640), 0.7, "all")
        with patch("adaptive.proposals", return_value=[(240, 200, 248, 221)]):
            for name, count in [("R7", 1), ("B1", 1), ("B7", 2)]:
                with patch(
                    "adaptive.infer",
                    side_effect=[[marker(300)], [marker(240, name, width=7)]],
                ):
                    ds, mode = detect(*args)
                    self.assertEqual(len(ds), count)
                    self.assertIn("+check", mode)
            with patch("adaptive.infer", side_effect=[[], []]):
                self.assertEqual(detect(*args), ([], "fallback"))

    @unittest.skipUnless(
        (BASE / "models/armor_2027_side.bin").is_file(), "prepare IRs first"
    )
    def test_color_filter_and_double_measurement(self):
        import cv2

        m = Detector("adaptive")
        im = cv2.imread(str(next((BASE / "models/samples").glob("B1*.jpg"))))[:360]
        ds = m(im)
        self.assertTrue(ds)
        self.assertEqual(ds[0]["label"], "B1")
        self.assertTrue(all(d["label"].startswith("R") for d in m(im, team="R")))
        self.assertEqual(m(np.zeros_like(im)), [])


class DisplayTests(unittest.TestCase):
    def test_no_swap_or_ghost(self):
        views = Panels()
        a, b = marker(100, width=20), marker(180, width=14)
        first = views.step([a, b])
        self.assertEqual(first[0].detection, a)
        c, d = marker(103, width=12), marker(183, width=22)
        second = views.step([d, c])
        self.assertEqual(second[0].detection, c)
        self.assertEqual(second[0].age, 2)
        self.assertIsNone(views.step([d])[0])
        self.assertEqual(views.step([]), [None, None])
        self.assertEqual(views.step([d])[0].age, 1)
        self.assertEqual(views.step([marker(184, "R7")])[0].age, 1)
        v = consistency([{"detections": [a, b]}, {"detections": [c, d]}])
        self.assertEqual((v["area_order_reversals"], v["panel_reversals"]), (1, 0))

    def test_percentiles_and_counters(self):
        stats = FrameSummary("B7")
        for i in range(100):
            stats.add([marker(10), marker(30)] if i == 0 else [], i, "full")
        r = stats.finish()
        self.assertEqual((r["top1"], r["seen"], r["multi"]), (1, 1, 1))
        self.assertEqual((r["p50_ms"], r["p95_ms"]), (49.5, 94.05))
        self.assertEqual(r["modes"], {"full": 100})

    def test_failed_stream_keeps_previous_output(self):
        args = SimpleNamespace(
            fps=30,
            center=False,
            team="all",
            threshold=None,
            ignore_pip=False,
            threads=4,
            decode_threads=2,
            label="B7",
            limit=None,
        )
        with (
            tempfile.TemporaryDirectory() as root,
            patch("measure.media") as media,
            patch("measure.print"),
        ):
            cap = unittest.mock.Mock()
            media.return_value = cap, [640, 360], 30
            cap.get.return_value = 2
            cap.grab.side_effect = [True, True, True, True, False]
            cap.retrieve.side_effect = [
                (True, None),
                (False, None),
                (True, None),
                (True, None),
            ]
            det = unittest.mock.Mock(
                return_value=[marker(10)], model="wide", last_mode="full"
            )
            out = Path(root) / "test.json"
            out.write_text("{}")
            with self.assertRaises(RuntimeError):
                measure(Path("source.mp4"), out, det, args)
            self.assertEqual(out.read_text(), "{}")
            self.assertFalse(out.with_suffix(".tmp").exists())
            cap.release.assert_called_once()
            measure(Path("source.mp4"), out, det, args)
            data = json.loads(out.read_text())
            self.assertEqual(data["result"]["seen"], 2)
            self.assertEqual(len(data["frames"]), 2)
