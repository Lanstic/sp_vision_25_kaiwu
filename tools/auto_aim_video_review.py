"""Offline review of RoboMaster armor plates in external test footage.

Requires Python, NumPy, OpenCV and FFmpeg (for H.264 and original audio).
Uses the repository's tiny_resnet armor-number classifier. The reference
point and offsets are in image coordinates and do not represent gimbal aim.
"""

import argparse
import csv
import json
import math
import shutil
import subprocess
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


LABELS = ("1", "2", "3", "4", "5", "sentry", "outpost", "base", "none")
WHITE = (235, 242, 246)
MUTED = (157, 177, 190)
CYAN = (245, 221, 50)
GREEN = (105, 235, 116)
YELLOW = (35, 215, 255)
PINK = (218, 99, 255)
RED = (85, 85, 255)
AIM = (90, 174, 255)
TRAIL = (155, 119, 188)
FLOW = (250, 175, 95)


def measure_flight_times(video_path, events_path):
    """Convert reviewed launch/board frame pairs to intervals using video PTS."""
    if not shutil.which("ffprobe"):
        raise RuntimeError("Install FFprobe alongside FFmpeg to calibrate from video")
    result = subprocess.run([
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_frames",
        "-show_entries", "frame=best_effort_timestamp_time", "-of", "json", str(video_path),
    ], check=True, capture_output=True, text=True)
    timestamps = [float(frame["best_effort_timestamp_time"])
                  for frame in json.loads(result.stdout)["frames"]]
    intervals = []
    seen = set()
    with events_path.open(newline="", encoding="utf-8-sig") as file:
        rows = csv.DictReader(file)
        for row in rows:
            launch, arrival = int(row["launch_frame"]), int(row["board_frame"])
            if not 0 <= launch < arrival < len(timestamps):
                raise ValueError(f"Invalid flight frame pair: {launch}, {arrival}")
            if (launch, arrival) in seen:
                raise ValueError(f"Duplicate flight frame pair: {launch}, {arrival}")
            seen.add((launch, arrival))
            duration = 1000 * (timestamps[arrival] - timestamps[launch])
            if not math.isfinite(duration) or duration <= 0:
                raise ValueError(f"Invalid video time interval: {launch}, {arrival}")
            intervals.append(duration)
    if not intervals:
        raise ValueError("Flight calibration CSV has no measured frame pairs")
    return np.array(intervals)


def point(xy):
    return tuple(np.rint(xy).astype(int))


@dataclass
class Lightbar:
    center: np.ndarray
    top: np.ndarray
    bottom: np.ndarray
    length: float
    box: np.ndarray
    brightness: float


@dataclass
class Armor:
    digit_box: tuple
    label: str
    confidence: float
    left: Lightbar | None
    right: Lightbar | None
    center: np.ndarray
    quad: np.ndarray | None

    @property
    def bar_count(self):
        return int(self.left is not None) + int(self.right is not None)

    @property
    def digit_center(self):
        x, y, w, h = self.digit_box
        return np.array((x + w / 2, y + h / 2))


@dataclass
class FlowEstimate:
    displacement: np.ndarray
    previous_points: np.ndarray
    current_points: np.ndarray


def estimate_plate_flow(previous, current, prior_armor, armor, origin):
    """Estimate one-frame digit-center displacement using sparse pyramidal LK."""
    x, y, w, h = prior_armor.digit_box
    current_x, current_y, current_w, current_h = armor.digit_box
    x, y = x - origin[0], y - origin[1]
    current_x, current_y = current_x - origin[0], current_y - origin[1]
    mask = np.zeros(previous.shape, np.uint8)
    mask[max(0, y - 2):min(previous.shape[0], y + h + 2),
         max(0, x - 2):min(previous.shape[1], x + w + 2)] = 255
    features = cv2.goodFeaturesToTrack(previous, maxCorners=26, qualityLevel=0.012,
                                       minDistance=3, mask=mask, blockSize=3)
    if features is None or len(features) < 4:
        return None

    # Initialize the LK search from the current frame's detected displacement.
    detected_delta = (armor.digit_center - prior_armor.digit_center).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
    options = dict(winSize=(21, 21), maxLevel=2, criteria=criteria,
                   flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    next_points, forward_status, _ = cv2.calcOpticalFlowPyrLK(
        previous, current, features, features + detected_delta, **options)
    if next_points is None:
        return None
    returned, backward_status, _ = cv2.calcOpticalFlowPyrLK(
        current, previous, next_points, features.copy(), **options)
    if returned is None:
        return None

    before = features.reshape(-1, 2)
    after = next_points.reshape(-1, 2)
    backward_error = np.linalg.norm(returned.reshape(-1, 2) - before, axis=1)
    good = ((forward_status.ravel() > 0) & (backward_status.ravel() > 0)
            & (backward_error < 1.25)
            & (after[:, 0] >= current_x - 5) & (after[:, 0] <= current_x + current_w + 5)
            & (after[:, 1] >= current_y - 5) & (after[:, 1] <= current_y + current_h + 5))
    before, after = before[good], after[good]
    if len(before) < 4:
        return None

    # A robust affine map allows the tracked digit to change apparent width and
    # height during rotation. If it is unreliable, use the median point motion.
    median = np.median(after - before, axis=0)
    displacement = median
    transform, inliers = cv2.estimateAffine2D(before, after, method=cv2.RANSAC,
                                             ransacReprojThreshold=1.5, maxIters=150, refineIters=5)
    if (transform is not None and inliers is not None and int(inliers.sum()) >= 4
            and 0.6 < np.linalg.det(transform[:, :2]) < 1.6):
        center = prior_armor.digit_center - origin
        affine_delta = transform[:, :2] @ center + transform[:, 2] - center
        if np.linalg.norm(affine_delta - median) < 4:
            displacement = affine_delta
    if np.linalg.norm(displacement - detected_delta) > 7:
        return None
    return FlowEstimate(displacement, before + origin, after + origin)


@dataclass
class PlateTrack:
    track_id: int
    label: str
    box_size: tuple
    observations: deque
    last_frame: int

    def observe(self, armor, frame_index, timestamp):
        if frame_index - self.last_frame > 2:
            self.observations.clear()
        self.observations.append((timestamp, armor.digit_center, armor.center.copy()))
        self.last_frame = frame_index
        self.box_size = armor.digit_box[2:]

    def velocity(self):
        # Fit the tracked digit center, which is consistent even when a LED is
        # occluded and the measured armor-center source changes.
        samples = list(self.observations)[-4:]
        if len(samples) < 2:
            return np.zeros(2)
        times = np.array([sample[0] for sample in samples])
        positions = np.array([sample[1] for sample in samples])
        if np.max(np.linalg.norm(positions - positions[-1], axis=1)) < 1.25:
            return np.zeros(2)
        times -= times.mean()
        return (times[:, None] * (positions - positions.mean(axis=0))).sum(axis=0) / (times @ times)

    def forecast(self, armor, horizon, velocity=None):
        if len(self.observations) < 3:
            return None
        return armor.center + (self.velocity() if velocity is None else velocity) * horizon


class PlateTracker:
    """Associate individual printed plates before estimating their motion."""

    def __init__(self, fps):
        self.fps = fps
        self.tracks = {}
        self.next_id = 0

    def update(self, armors, index):
        timestamp = index / self.fps
        self.tracks = {key: track for key, track in self.tracks.items()
                       if index - track.last_frame <= 3}
        matches = []
        for key, track in self.tracks.items():
            last_time, last_center, _ = track.observations[-1]
            estimate = last_center + track.velocity() * (timestamp - last_time)
            for detection_index, armor in enumerate(armors):
                if track.label != armor.label:
                    continue
                w, h = armor.digit_box[2:]
                distance = np.linalg.norm(estimate - armor.digit_center)
                gate = max(25, 0.55 * max(h, track.box_size[1])) + 10 * (index - track.last_frame)
                if distance <= gate:
                    size_penalty = 0.15 * abs(w - track.box_size[0]) + 0.1 * abs(h - track.box_size[1])
                    matches.append((distance + size_penalty, key, detection_index))

        # Greedy one-to-one association with the motion-compensated centers.
        matched_tracks = set()
        associations = {}
        for _, key, detection_index in sorted(matches):
            if key in matched_tracks or detection_index in associations:
                continue
            track = self.tracks[key]
            track.observe(armors[detection_index], index, timestamp)
            associations[detection_index] = track
            matched_tracks.add(key)

        for detection_index, armor in enumerate(armors):
            if detection_index in associations:
                continue
            track = PlateTrack(self.next_id, armor.label, armor.digit_box[2:],
                               deque(maxlen=max(4, round(self.fps * 0.65))), index)
            track.observe(armor, index, timestamp)
            self.tracks[track.track_id] = track
            associations[detection_index] = track
            self.next_id += 1
        return associations


class ArmorDetector:
    def __init__(self, model, target, confidence):
        self.net = cv2.dnn.readNetFromONNX(str(model))
        self.target = target
        self.confidence = confidence

    def classify(self, gray):
        # Match tasks/auto_aim/classifier.cpp preprocessing and class order.
        h, w = gray.shape
        scale = min(32 / h, 32 / w)
        nh, nw = max(1, int(h * scale)), max(1, int(w * scale))
        image = np.zeros((32, 32), np.uint8)
        image[:nh, :nw] = cv2.resize(gray, (nw, nh))
        self.net.setInput(cv2.dnn.blobFromImage(image, 1 / 255.0))
        logits = self.net.forward().ravel()
        probabilities = np.exp(logits - logits.max())
        probabilities /= probabilities.sum()
        index = int(probabilities.argmax())
        return LABELS[index], float(probabilities[index])

    @staticmethod
    def lightbars(image, offset):
        blue, green, red = cv2.split(image.astype(np.int16))
        red_mask = ((red >= 135) & (red - green >= 26) & (red - blue >= 22))
        mask = red_mask.astype(np.uint8) * 255
        nearby_red = cv2.dilate(mask, np.ones((9, 9), np.uint8)) > 0
        # Include the desaturated bright center of an overexposed red LED.
        white_core = (red >= 175) & (green >= 100) & (blue >= 75) & nearby_red
        mask = cv2.morphologyEx(mask | (white_core.astype(np.uint8) * 255),
                                cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        core_mask = ((red > 205) & (green > 95) & (blue > 65) & nearby_red).astype(np.uint8) * 255
        core_mask = cv2.morphologyEx(core_mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        core_contours, _ = cv2.findContours(core_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        bars = []
        # Prefer the bright LED cores: the surrounding red glow can merge with reflections.
        for contour in (*core_contours, *contours):
            if cv2.contourArea(contour) < 18:
                continue
            (x, y), (w, h), angle = cv2.minAreaRect(contour)
            length, width = max(w, h), min(w, h)
            if width < 2 or not 9 <= length <= 150 or not 1.4 <= length / width <= 18:
                continue
            direction = math.radians(angle + (90 if h > w else 0))
            axis = np.array((math.cos(direction), math.sin(direction)))
            if abs(axis[1]) < 0.72:
                continue
            if axis[1] < 0:
                axis = -axis
            center = np.array((x, y))
            if any(np.linalg.norm(center + offset - bar.center) < 0.35 * max(length, bar.length)
                   for bar in bars):
                continue
            xi, yi, wi, hi = cv2.boundingRect(contour)
            brightness = float(np.percentile(red[yi:yi + hi, xi:xi + wi], 90)) / 255
            bars.append(Lightbar(center + offset, center - axis * length / 2 + offset,
                                 center + axis * length / 2 + offset, length,
                                 cv2.boxPoints(((x, y), (w, h), angle)) + offset, brightness))
        return mask, bars

    @staticmethod
    def match_bars(box, bars):
        x, y, w, h = box
        center = np.array((x + w / 2, y + h / 2))
        left = []
        right = []
        for bar in bars:
            dx, dy = (bar.center - center) / h
            length_ratio = bar.length / h
            if not 0.23 <= abs(dx) <= 1.35 or abs(dy) > 0.44 or not 0.23 <= length_ratio <= 1.05:
                continue
            # Favor a bright, vertical lamp next to the digit's horizontal midpoint.
            expected_dx = w / (2 * h) + 0.22
            score = (abs(abs(dx) - expected_dx) + abs(dy) * 1.5
                     + abs(length_ratio - 0.58) * 0.5 - bar.brightness * 0.12)
            (left if dx < 0 else right).append((score, bar))
        lbar = min(left, key=lambda item: item[0])[1] if left else None
        rbar = min(right, key=lambda item: item[0])[1] if right else None
        if lbar is not None and rbar is not None:
            separation = rbar.center - lbar.center
            if (abs(separation[1]) > h * 0.38
                    or abs(lbar.length - rbar.length) > h * 0.42):
                if min(item[0] for item in left) < min(item[0] for item in right):
                    rbar = None
                else:
                    lbar = None
        return lbar, rbar

    def detect(self, frame, roi):
        x0, y0, rw, rh = roi
        image = frame[y0:y0 + rh, x0:x0 + rw]
        offset = np.array((x0, y0))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        mask, bars = self.lightbars(image, offset)
        blue, green, red = cv2.split(image.astype(np.int16))
        neutral = (abs(red - blue) < 55) & (abs(red - green) < 50)

        # Multiple intensity levels handle the two clips' large exposure changes.
        candidates = []
        for threshold in (35, 50, 65, 90, 115, 145, 180, 215):
            binary = ((gray > threshold) & neutral).astype(np.uint8) * 255
            contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                x, y, w, h = cv2.boundingRect(contour)
                if not (12 <= h <= 180 and 6 <= w <= 150 and 0.20 < w / h < 1.0):
                    continue
                if not 0.12 < cv2.contourArea(contour) / (w * h) < 0.86:
                    continue
                box = (x + x0, y + y0, w, h)
                left, right = self.match_bars(box, bars)
                if left is None and right is None:
                    continue
                pad = max(2, int(0.19 * h))
                patch = gray[max(0, y - pad):min(rh, y + h + pad),
                             max(0, x - pad):min(rw, x + w + pad)]
                label, confidence = self.classify(patch)
                if confidence < self.confidence or label == "none":
                    continue
                if self.target and label != self.target:
                    continue
                center = np.array((box[0] + w / 2, box[1] + h / 2))
                quad = None
                if left is not None and right is not None:
                    quad = np.array((left.top, right.top, right.bottom, left.bottom))
                    if cv2.isContourConvex(quad.astype(np.float32)):
                        # The diagonal intersection is the projected quadrilateral center.
                        p, q = quad[0], quad[1]
                        u, v = quad[2] - p, quad[3] - q
                        cross = u[0] * v[1] - u[1] * v[0]
                        if abs(cross) > 1e-6:
                            delta = q - p
                            intersection = p + u * ((delta[0] * v[1] - delta[1] * v[0]) / cross)
                            if np.linalg.norm(intersection - center) <= 0.35 * h:
                                center = intersection
                            else:
                                quad = None
                    else:
                        quad = None
                candidates.append(Armor(box, label, confidence, left, right, center, quad))

        # Merge repeated contours of the same printed digit from different thresholds.
        candidates.sort(key=lambda a: a.confidence + 0.05 * a.bar_count
                        + 0.001 * min(a.digit_box[3], 100), reverse=True)
        distinct = []
        for armor in candidates:
            x, y, w, h = armor.digit_box
            if any(np.linalg.norm(np.array((x + w / 2, y + h / 2))
                                  - np.array((b.digit_box[0] + b.digit_box[2] / 2,
                                              b.digit_box[1] + b.digit_box[3] / 2)))
                   < 0.45 * min(h, b.digit_box[3]) for b in distinct):
                continue
            distinct.append(armor)
        return distinct, bars, mask


def text(frame, message, origin, color=WHITE, size=0.55, thickness=1):
    cv2.putText(frame, message, point(origin), cv2.FONT_HERSHEY_SIMPLEX,
                size, color, thickness, cv2.LINE_AA)


def panel(frame, x, y, w, h):
    h, w = min(h, frame.shape[0] - y), min(w, frame.shape[1] - x)
    region = frame[y:y + h, x:x + w]
    if region.size:
        cv2.addWeighted(region, 0.22, np.full_like(region, (23, 22, 19)), 0.78, 0, region)


def dashed_polygon(frame, corners, color):
    for start, end in zip(corners, np.roll(corners, -1, axis=0)):
        delta = end - start
        length = np.linalg.norm(delta)
        if length < 1:
            continue
        direction = delta / length
        for distance in np.arange(0, length, 10):
            cv2.line(frame, point(start + direction * distance),
                     point(start + direction * min(distance + 6, length)), color, 2, cv2.LINE_AA)


def render(frame, armors, bars, selected, mask, roi, reference, track,
           forecast, flow, prediction_ms, index, fps, total, detected_frames):
    height, width = frame.shape[:2]
    x, y, w, h = roi
    if roi != (0, 0, width, height):
        cv2.rectangle(frame, (x, y), (x + w - 1, y + h - 1), (100, 125, 137), 1, cv2.LINE_AA)
        text(frame, "SEARCH ROI", (x + 4, y - 7), MUTED, 0.42)

    for bar in bars:
        cv2.polylines(frame, [np.rint(bar.box).astype(np.int32)], True, CYAN, 1, cv2.LINE_AA)
        cv2.line(frame, point(bar.top), point(bar.bottom), CYAN, 1, cv2.LINE_AA)
    for armor in armors:
        x, y, w, h = armor.digit_box
        color = YELLOW if armor is selected else GREEN
        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 1, cv2.LINE_AA)
        if armor.quad is not None:
            cv2.polylines(frame, [np.rint(armor.quad).astype(np.int32)], True, color, 2, cv2.LINE_AA)
            for corner in armor.quad:
                cv2.circle(frame, point(corner), 3, WHITE, -1, cv2.LINE_AA)
            cv2.line(frame, point(armor.quad[0]), point(armor.quad[2]), color, 1, cv2.LINE_AA)
            cv2.line(frame, point(armor.quad[1]), point(armor.quad[3]), color, 1, cv2.LINE_AA)
        else:
            for bar in (armor.left, armor.right):
                if bar is not None:
                    cv2.line(frame, point(bar.center), point(armor.center), color, 1, cv2.LINE_AA)
        cv2.circle(frame, point(armor.center), 4, color, -1, cv2.LINE_AA)
        label = f"{armor.label}  {armor.confidence:.0%}"
        text(frame, label, (x, max(15, y - 8)), color, 0.48, 1)

    # Draw a fixed video-space reference, the current plate and a forecast in distinct colors.
    ref = point(reference)
    cv2.drawMarker(frame, ref, WHITE, cv2.MARKER_CROSS, 38, 2, cv2.LINE_AA)
    cv2.circle(frame, ref, 13, WHITE, 1, cv2.LINE_AA)
    if selected is not None:
        history = [sample[2] for sample in track.observations]
        for previous, current in zip(history, history[1:]):
            cv2.line(frame, point(previous), point(current), TRAIL, 1, cv2.LINE_AA)
        if flow is not None:
            # Display a few of the accepted feature tracks as one-frame vectors.
            step = max(1, len(flow.current_points) // 8)
            for previous, current in zip(flow.previous_points[::step], flow.current_points[::step]):
                cv2.line(frame, point(previous), point(current), FLOW, 1, cv2.LINE_AA)
                cv2.circle(frame, point(current), 2, FLOW, -1, cv2.LINE_AA)
        measured = point(selected.center)
        cv2.circle(frame, measured, 7, YELLOW, 1, cv2.LINE_AA)
        target = measured
        if forecast is not None:
            target = point(forecast)
            displacement = forecast - selected.center
            if selected.quad is not None:
                corners = selected.quad
            else:
                x, y, w, h = selected.digit_box
                corners = np.array(((x, y), (x + w, y), (x + w, y + h), (x, y + h)))
            dashed_polygon(frame, corners + displacement, PINK)
            if measured != target:
                cv2.arrowedLine(frame, measured, target, PINK, 2, cv2.LINE_AA, tipLength=0.20)
            cv2.drawMarker(frame, target, PINK, cv2.MARKER_CROSS, 18, 2, cv2.LINE_AA)
            cv2.circle(frame, target, 11, PINK, 2, cv2.LINE_AA)
            prediction_label = f"PRED +{prediction_ms:.1f}ms"
            label_anchor = (max(5, min(width - 132, target[0] + 13)),
                            max(15, min(height - 82, target[1] + 29)))
            text(frame, prediction_label, label_anchor, PINK, 0.5, 1)

        bend = (target[0], ref[1])
        cv2.line(frame, ref, bend, CYAN, 1, cv2.LINE_AA)
        cv2.line(frame, bend, target, CYAN, 1, cv2.LINE_AA)
        if target != ref:
            cv2.arrowedLine(frame, ref, target, AIM, 2, cv2.LINE_AA, tipLength=0.12)

    panel(frame, 12, 12, min(423, width - 24), 184)
    text(frame, "ARMOR / CENTER PREDICTION", (24, 36), WHITE, 0.68, 2)
    text(frame, f"{index + 1:04d}/{total:04d}  {index / fps:05.2f}s  |  {len(armors)} detected",
         (24, 61), MUTED)
    if selected is not None:
        dx, dy = selected.center - reference
        mode = "QUAD CENTER" if selected.quad is not None else "DIGIT CENTER"
        text(frame, f"WIDEST {selected.label}  /  w {selected.digit_box[2]}px  /  ID {track.track_id}",
             (24, 85), YELLOW)
        text(frame, f"{mode}  dx {dx:+.1f}  dy {dy:+.1f} px", (24, 106), WHITE, 0.49)
        motion = f"LK {len(flow.current_points)} pts" if flow is not None else "CENTER FIT"
        text(frame, f"CONF {selected.confidence:.1%}  |  {selected.bar_count} LED  |  {motion}",
             (24, 126), FLOW if flow is not None else MUTED, 0.47)
        if forecast is not None:
            pred_dx, pred_dy = forecast - reference
            lead = np.linalg.norm(forecast - selected.center)
            text(frame, f"PRED +{prediction_ms:.1f}ms  dx {pred_dx:+.1f}  dy {pred_dy:+.1f} px",
                 (24, 150), PINK, 0.53, 1)
            text(frame, f"LEAD {lead:.1f}px  |  REF OFFSET {math.hypot(pred_dx, pred_dy):.1f}px",
                 (24, 176), AIM, 0.51, 2)
        else:
            text(frame, "PREDICTION WARMUP / MEASURED CENTER", (24, 155), MUTED, 0.47)
    else:
        text(frame, "TARGET NOT DETECTED", (24, 94), RED, 0.64, 2)
        text(frame, "PREDICTION UNAVAILABLE", (24, 132), MUTED)

    inset_w = min(238, width // 4)
    inset_h = min(112, max(35, int(inset_w * mask.shape[0] / mask.shape[1])))
    inset_x = width - inset_w - 24
    panel(frame, inset_x - 10, 12, inset_w + 20, inset_h + 43)
    text(frame, f"RED LED MASK / {len(bars)} candidates", (inset_x, 32), MUTED, 0.42)
    preview = cv2.cvtColor(cv2.resize(mask, (inset_w, inset_h)), cv2.COLOR_GRAY2BGR)
    frame[40:40 + inset_h, inset_x:inset_x + inset_w] = preview

    panel(frame, 12, height - 75, width - 24, 63)
    text(frame, "EXTERNAL CAMERA  |  GIMBAL AIM / HIT DATA UNAVAILABLE", (24, height - 52), WHITE, 0.51)
    text(frame, f"Detection coverage {detected_frames / (index + 1):.1%}  |  White: image reference",
         (24, height - 30), MUTED, 0.47)
    text(frame, "Green: detected  Yellow: measured  Pink: forecast  Blue: LK  Orange: aim ref",
         (width * 0.51, height - 30), WHITE, 0.43)
    cv2.line(frame, (24, height - 17), (width - 24, height - 17), (75, 80, 85), 2)
    cv2.line(frame, (24, height - 17), (int(24 + (width - 48) * (index + 1) / max(total, 1)), height - 17),
             CYAN, 2)


def process(args):
    video = cv2.VideoCapture(str(args.input))
    if not video.isOpened():
        raise RuntimeError(f"Cannot open video: {args.input}")
    fps = float(video.get(cv2.CAP_PROP_FPS))
    width = int(video.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or width <= 0 or height <= 0:
        raise RuntimeError("Input has no valid video dimensions or frame rate")
    roi = tuple(args.roi or (0, 0, width, height))
    x, y, w, h = roi
    if min(x, y) < 0 or min(w, h) <= 0 or x + w > width or y + h > height:
        raise ValueError("ROI must fit inside the input video")
    reference = np.array(args.reference or (width / 2, height / 2), dtype=float)
    if not (0 <= reference[0] < width and 0 <= reference[1] < height):
        raise ValueError("Reference must fit inside the input video")
    if not math.isfinite(args.prediction_ms) or args.prediction_ms <= 0:
        raise ValueError("Prediction time must be positive")
    if not shutil.which("ffmpeg"):
        raise RuntimeError("Install FFmpeg and put it on PATH")
    if args.input.resolve() == args.output.resolve():
        raise ValueError("Choose an output different from the input")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    csv_path = args.output.with_suffix(".csv")
    if csv_path.resolve() == args.input.resolve():
        raise ValueError("CSV would overwrite the input")
    detector = ArmorDetector(args.model, args.target, args.confidence)
    ffmpeg = subprocess.Popen([
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{width}x{height}",
        "-r", str(fps), "-i", "pipe:0", "-i", str(args.input),
        "-map", "0:v:0", "-map", "1:a:0?", "-c:v", "libx264", "-preset", "fast",
        "-crf", "19", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "128k",
        "-movflags", "+faststart", str(args.output),
    ], stdin=subprocess.PIPE)
    tracker = PlateTracker(fps)
    previous_gray = None
    previous_armors = {}
    origin = np.array((x, y))
    detected = 0
    predicted = 0
    flow_predictions = 0
    index = 0
    errors = []
    two_bar_frames = 0
    try:
        with csv_path.open("w", newline="", encoding="utf-8-sig") as csv_file:
            table = csv.writer(csv_file)
            table.writerow(("frame", "time_s", "detected_count", "selected_label", "confidence",
                            "lightbars", "center_source", "center_x", "center_y", "ref_x", "ref_y",
                            "dx_px", "dy_px", "offset_px", "track_id", "selected_width_px",
                            "prediction_ms", "prediction_ready", "velocity_x_px_s", "velocity_y_px_s",
                            "predicted_x", "predicted_y", "predicted_dx_px", "predicted_dy_px",
                            "predicted_offset_px", "lead_px", "motion_estimator", "flow_points",
                            "centerfit_vx_px_s", "centerfit_vy_px_s"))
            while True:
                success, frame = video.read()
                if not success:
                    break
                armors, bars, mask = detector.detect(frame, roi)
                tracks = tracker.update(armors, index)
                gray = (cv2.cvtColor(frame[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY)
                        if args.motion_estimator == "lk" else None)
                # The widest visible digit is generally the most frontal plate here.
                selected_index = max(range(len(armors)), key=lambda i: armors[i].digit_box[2]) if armors else None
                selected = armors[selected_index] if selected_index is not None else None
                track = tracks[selected_index] if selected_index is not None else None
                forecast = None
                flow = None
                prediction_row = ("", "", args.prediction_ms, 0, "", "", "", "", "", "", "", "")
                motion_row = ("", "", "", "")
                if selected is not None:
                    detected += 1
                    two_bar_frames += selected.quad is not None
                    dx, dy = selected.center - reference
                    error = math.hypot(dx, dy)
                    errors.append(error)
                    row = (selected.label, f"{selected.confidence:.5f}", selected.bar_count,
                           "quad" if selected.quad is not None else "digit",
                           f"{selected.center[0]:.2f}", f"{selected.center[1]:.2f}")
                    offsets = (f"{dx:.2f}", f"{dy:.2f}", f"{error:.2f}")
                    centerfit_velocity = track.velocity()
                    velocity = centerfit_velocity
                    if (gray is not None and previous_gray is not None
                            and track.track_id in previous_armors and len(track.observations) >= 3):
                        flow = estimate_plate_flow(previous_gray, gray, previous_armors[track.track_id],
                                                   selected, origin)
                        if flow is not None:
                            velocity = flow.displacement * fps
                    forecast = track.forecast(selected, args.prediction_ms / 1000, velocity)
                    prediction_fields = (track.track_id, selected.digit_box[2], args.prediction_ms)
                    if forecast is not None:
                        predicted += 1
                        flow_predictions += flow is not None
                        vx, vy = velocity
                        pred_dx, pred_dy = forecast - reference
                        lead = np.linalg.norm(forecast - selected.center)
                        prediction_row = (*prediction_fields, 1, f"{vx:.2f}", f"{vy:.2f}",
                                          f"{forecast[0]:.2f}", f"{forecast[1]:.2f}",
                                          f"{pred_dx:.2f}", f"{pred_dy:.2f}",
                                          f"{math.hypot(pred_dx, pred_dy):.2f}", f"{lead:.2f}")
                        motion_row = ("lk" if flow is not None else "centroid",
                                      len(flow.current_points) if flow is not None else 0,
                                      f"{centerfit_velocity[0]:.2f}", f"{centerfit_velocity[1]:.2f}")
                    else:
                        prediction_row = (*prediction_fields, 0, "", "", "", "", "", "", "", "")
                else:
                    row, offsets = ("", "", "", "", "", ""), ("", "", "")
                table.writerow((index, f"{index / fps:.6f}", len(armors), *row,
                                *reference, *offsets, *prediction_row, *motion_row))
                previous_gray = gray
                previous_armors = {tracked.track_id: armors[k] for k, tracked in tracks.items()}
                render(frame, armors, bars, selected, mask, roi, reference, track,
                       forecast, flow, args.prediction_ms, index, fps, total, detected)
                ffmpeg.stdin.write(frame.tobytes())
                index += 1
                if index % 150 == 0:
                    print(f"{args.input.name}: {index}/{total} frames", flush=True)
    finally:
        video.release()
        ffmpeg.stdin.close()
        result = ffmpeg.wait()
    if result != 0 or index == 0:
        raise RuntimeError(f"Video rendering failed (FFmpeg exit {result})")
    print(f"{args.output}: {index} frames, {detected} detected ({detected / index:.1%}), "
          f"{two_bar_frames} quadrilateral centers, {predicted} predicted centers, "
          f"{flow_predictions} using LK")
    if errors:
        print(f"Image offset mean {np.mean(errors):.1f}px, P95 {np.percentile(errors, 95):.1f}px")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Source video")
    parser.add_argument("--output", "-o", required=True, type=Path, help="Annotated MP4 path")
    parser.add_argument("--model", type=Path,
                        default=Path(__file__).resolve().parents[1] / "assets/tiny_resnet.onnx")
    parser.add_argument("--roi", nargs=4, type=int, metavar=("X", "Y", "W", "H"))
    parser.add_argument("--reference", nargs=2, type=float, metavar=("X", "Y"),
                        help="Image-space reference point; defaults to the frame center")
    parser.add_argument("--target", choices=LABELS[:-1], help="Optional known test plate label")
    parser.add_argument("--confidence", type=float, default=0.80)
    parser.add_argument("--motion-estimator", choices=("lk", "centroid"), default="lk",
                        help="Motion estimation: quality-gated LK with centroid fallback, or centroid fit only")
    parser.add_argument("--prediction-ms", type=float,
                        help="Manually supplied image-space prediction time in milliseconds")
    parser.add_argument("--calibration-video", type=Path,
                        help="Video showing flight from the launcher to the armor board")
    parser.add_argument("--flight-events", type=Path,
                        help="CSV with reviewed zero-based launch_frame and board_frame pairs")
    args = parser.parse_args()
    if args.calibration_video is not None or args.flight_events is not None:
        if args.calibration_video is None or args.flight_events is None or args.prediction_ms is not None:
            parser.error("Supply both --calibration-video and --flight-events, or use --prediction-ms alone")
        intervals = measure_flight_times(args.calibration_video, args.flight_events)
        args.prediction_ms = float(intervals.mean())
        print(f"Flight calibration: {len(intervals)} samples, mean {args.prediction_ms:.2f} ms, "
              f"range {intervals.min():.2f}–{intervals.max():.2f} ms", flush=True)
    elif args.prediction_ms is None:
        parser.error("Supply --calibration-video with --flight-events, or an explicit --prediction-ms")
    process(args)


if __name__ == "__main__":
    main()
