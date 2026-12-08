import math

import cv2
import numpy as np

from common import Pose


def _make_detector(dict_name):
    aruco = cv2.aruco
    dictionary = aruco.getPredefinedDictionary(getattr(aruco, dict_name))
    params = aruco.DetectorParameters()
    params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    if hasattr(aruco, "ArucoDetector"):
        det = aruco.ArucoDetector(dictionary, params)
        return lambda gray: det.detectMarkers(gray)
    return lambda gray: aruco.detectMarkers(gray, dictionary, parameters=params)


class Tracker:
    def __init__(self, s):
        self.s = s
        self._detect = _make_detector(s.ARUCO_DICT)
        self.H = None
        self.Hinv = None
        self.nadir = None
        self.cam_height = s.CAMERA_HEIGHT_MM
        self._samples = {i: [] for i in s.CORNER_IDS}
        self.lost_frames = 0

    def detect(self, frame):
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self._detect(gray)
        if ids is None:
            return {}
        return {int(i): c.reshape(4, 2).astype(np.float64) for i, c in zip(ids.ravel(), corners)}

    def corner_positions(self):
        s = self.s
        a, b, c, d = s.CORNER_IDS
        return {a: (0.0, 0.0), b: (s.PAPER_W, 0.0), c: (s.PAPER_W, s.PAPER_H), d: (0.0, s.PAPER_H)}

    def add_paper_sample(self, markers):
        seen = 0
        for i in self.s.CORNER_IDS:
            if i in markers:
                self._samples[i].append(markers[i].mean(axis=0))
                seen += 1
        return seen

    def paper_ready(self, min_samples=15):
        return all(len(v) >= min_samples for v in self._samples.values())

    def lock_paper(self, frame_shape):
        pos = self.corner_positions()
        img = np.array([np.median(self._samples[i], axis=0) for i in self.s.CORNER_IDS])
        pap = np.array([pos[i] for i in self.s.CORNER_IDS])
        self.H, _ = cv2.findHomography(img, pap)
        self.Hinv = np.linalg.inv(self.H)
        h, w = frame_shape[:2]
        self.nadir = self.to_paper([[w / 2.0, h / 2.0]])[0]
        self.cam_height = self.s.CAMERA_HEIGHT_MM
        self._locate_camera(img, pap, w, h)
        return self.H

    def _locate_camera(self, img, pap, w, h):
        hc = self.s.CAMERA_HEIGHT_MM
        if not hc or hc <= 0:
            return
        c = self.to_image([(self.s.PAPER_W / 2, self.s.PAPER_H / 2)])[0]
        d = self.to_image([(self.s.PAPER_W / 2 + 10, self.s.PAPER_H / 2),
                           (self.s.PAPER_W / 2, self.s.PAPER_H / 2 + 10)]) - c
        px_per_mm = math.sqrt(abs(d[0][0] * d[1][1] - d[0][1] * d[1][0])) / 10.0
        K = np.array([[px_per_mm * hc, 0, w / 2.0], [0, px_per_mm * hc, h / 2.0], [0, 0, 1]])
        obj = np.column_stack([pap, np.zeros(len(pap))]).astype(np.float64)
        ok, rvec, tvec = cv2.solvePnP(obj, img.astype(np.float64), K, None,
                                      flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            return
        R, _ = cv2.Rodrigues(rvec)
        C = (-R.T @ tvec).ravel()
        if C[2] < 0:
            return
        if 0.5 * hc < C[2] < 2.0 * hc:
            self.nadir = C[:2]
            self.cam_height = float(C[2])

    def to_paper(self, pts):
        pts = np.asarray(pts, np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.H).reshape(-1, 2)

    def to_image(self, pts):
        pts = np.asarray(pts, np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.Hinv).reshape(-1, 2)

    def marker_on_paper(self, markers):
        c = markers.get(self.s.ROBOT_ID)
        if c is None or self.H is None:
            return None
        p = self.to_paper(c)
        hc, hm = self.cam_height, self.s.MARKER_HEIGHT_MM
        if hc > hm > 0:
            p = self.nadir + (p - self.nadir) * (hc - hm) / hc
        tl, tr, br, bl = p
        up = (tl + tr) / 2 - (bl + br) / 2
        centre = p.mean(axis=0)
        return centre, math.atan2(up[1], up[0])

    def robot_pose(self, markers, t=0.0):
        m = self.marker_on_paper(markers)
        if m is None:
            self.lost_frames += 1
            return None
        self.lost_frames = 0
        centre, ang = m
        ox, oy = self.s.PEN_OFFSET_MM
        ca, sa = math.cos(ang), math.sin(ang)
        pen = centre + np.array([ca * ox - sa * oy, sa * ox + ca * oy])
        theta = ang + math.radians(self.s.HEADING_OFFSET_DEG)
        return Pose(float(pen[0]), float(pen[1]), theta, t)

    def visible_region(self, frame_shape, inset_px=12):
        h, w = frame_shape[:2]
        n = 10
        border = [(x, inset_px) for x in np.linspace(inset_px, w - inset_px, n)]
        border += [(w - inset_px, y) for y in np.linspace(inset_px, h - inset_px, n)]
        border += [(x, h - inset_px) for x in np.linspace(w - inset_px, inset_px, n)]
        border += [(inset_px, y) for y in np.linspace(h - inset_px, inset_px, n)]
        p = self.to_paper(border)
        hc, hm = self.cam_height, self.s.MARKER_HEIGHT_MM
        if hc > hm > 0:
            p = self.nadir + (p - self.nadir) * (hc - hm) / hc
        return p.astype(np.float32)

    def rectify(self, frame, px_per_mm=2.0, margin=30.0):
        s = self.s
        w = int((s.PAPER_W + 2 * margin) * px_per_mm)
        h = int((s.PAPER_H + 2 * margin) * px_per_mm)
        P = np.array([[px_per_mm, 0, margin * px_per_mm],
                      [0, -px_per_mm, (s.PAPER_H + margin) * px_per_mm],
                      [0, 0, 1]])
        return cv2.warpPerspective(frame, P @ self.H, (w, h)), P

    def draw_overlay(self, frame, strokes=None, pose=None, done_upto=None, markers=None):
        out = frame.copy()
        if markers:
            for i, c in markers.items():
                col = (0, 200, 255) if i == self.s.ROBOT_ID else (255, 150, 0)
                cv2.polylines(out, [c.astype(np.int32)], True, col, 2)
        if self.H is None:
            return out
        corners = self.to_image([(0, 0), (self.s.PAPER_W, 0),
                                 (self.s.PAPER_W, self.s.PAPER_H), (0, self.s.PAPER_H)])
        cv2.polylines(out, [corners.astype(np.int32)], True, (255, 150, 0), 1)
        if strokes:
            for k, st in enumerate(strokes):
                pts = self.to_image(st).astype(np.int32)
                col = (0, 180, 0) if done_upto is not None and k < done_upto else (0, 0, 255)
                cv2.polylines(out, [pts], False, col, 1, cv2.LINE_AA)
                cv2.circle(out, tuple(pts[0]), 3, col, -1)
        if pose is not None:
            p = self.to_image([pose.xy()])[0]
            q = self.to_image([(pose.x + 25 * math.cos(pose.theta),
                                pose.y + 25 * math.sin(pose.theta))])[0]
            cv2.circle(out, tuple(p.astype(int)), 4, (255, 0, 255), -1)
            cv2.arrowedLine(out, tuple(p.astype(int)), tuple(q.astype(int)), (255, 0, 255), 2)
        return out
