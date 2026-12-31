import unittest

import numpy as np

from compare import diff
from detector import BASE, Detector, decode, letterbox, tongji_order
from simulate import evaluate
from vote import Vote


class ReplayTest(unittest.TestCase):
    def setUp(self):
        self.p = np.float32([[20, 40], [20, 60], [40, 60], [40, 40]])
        self.zero = np.zeros(2, np.float32)
        self.one = np.ones(2, np.float32)
        self.rows = np.zeros((2, 22), np.float32)
        self.rows[:, 8] = 6.0
        self.rows[0, 9] = 1
        self.rows[1, 10] = 1
        self.rows[:, 13] = 1
        self.rows[0, :8] = self.p.ravel()
        self.rows[1, :8] = (self.p + 100).ravel()

    def parse(self, team="all"):
        return decode(self.rows, self.zero, self.one, (360, 640), 0.7, team)

    def test_color_and_loss(self):
        self.assertEqual(sorted(d["label"] for d in self.parse()), ["B7", "R7"])
        self.assertEqual([d["label"] for d in self.parse("R")], ["R7"])
        self.assertEqual([d["label"] for d in self.parse("B")], ["B7"])
        self.rows[0, 8] = -9
        self.assertEqual([d["label"] for d in self.parse()], ["R7"])
        self.rows[1, 8] = -9
        self.assertFalse(self.parse())

    def test_points_and_layout(self):
        a = self.parse("B")[0]["corners"]
        np.testing.assert_equal(tongji_order(a), self.p[[0, 3, 2, 1]])
        pose = np.zeros((24, 8400), np.float32)
        pose[7, 0] = 0.9
        pose[12:, 0] = np.c_[self.p, np.ones(4)].ravel()
        ds = decode(pose, self.zero, self.one, (360, 640), 0.35)
        self.assertEqual(ds[0]["corners"], a)
        self.assertEqual(ds[0]["label"], "B7")

    def test_invalid_or_duplicate(self):
        self.rows[1] = self.rows[0]
        self.assertEqual(len(self.parse()), 1)
        self.rows[0, :8] = self.p[[1, 0, 2, 3]].ravel()
        self.rows[1, 0] = np.nan
        self.assertEqual(self.parse(), [])

    def test_scale(self):
        for shape in [(720, 1280), (900, 360), (333, 729)]:
            for center in (False, True):
                b, o, r = letterbox(np.zeros((*shape, 3), np.uint8), center, 384)
                self.assertEqual(b.shape, (1, 384, 640, 3))
                np.testing.assert_allclose((self.p * r + o - o) / r, self.p, atol=1e-4)

    def test_empty_truth(self):
        self.assertEqual(
            evaluate([([], {}), (self.parse("B"), {})])["absent_label_predictions"], 1
        )
        self.assertEqual(evaluate([(self.parse("B"), {"B7": self.p})])["matched"], 1)
        self.assertIsNone(diff(self.parse("B"), self.parse("R")))
        self.assertEqual(diff(self.parse(), self.parse()[::-1]), 0)

    def test_vote_resets(self):
        v = Vote()
        a = self.parse("B")[0]
        b = dict(a, label="B3")
        v.step([a])
        v.step([a])
        self.assertEqual(v.step([b])[0]["label"], "B7")
        self.assertEqual(v.step([b])[0]["label"], "B3")
        self.assertEqual(v.step([]), [])
        self.assertEqual(v.step([a]), [a])
        v.step([a])
        red = dict(a, label="R7")
        self.assertEqual(v.step([red]), [red])
        v.step([red])
        self.assertEqual(v.step([a]), [a])
        v.step([a])
        self.assertEqual(v.step([b, b]), [b, b])

    @unittest.skipUnless(
        (BASE / "models/armor_2027_side.bin").is_file(), "prepare models first"
    )
    def test_ir(self):
        import cv2

        im = cv2.imread(str(next((BASE / "models/samples").glob("B1*.jpg"))))[:360]
        a = Detector("side")(im)
        b = Detector("wide")(im)
        self.assertTrue(a)
        self.assertEqual(a[0]["label"], "B1")
        self.assertLess(diff(a, b), 1)


if __name__ == "__main__":
    unittest.main()
