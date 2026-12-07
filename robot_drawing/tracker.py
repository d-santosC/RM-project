"""
Overhead-camera tracking with ArUco markers.

  * 4 corner markers -> homography H: image pixels -> paper millimetres.
    The camera is on a tripod, so H is measured once at the start (median of
    many frames) and then LOCKED. That way it doesn't matter if the robot later
    covers a corner marker.
  * 1 marker on the robot -> pen position (x, y) and heading theta on the paper.

Parallax: the robot marker is ~5 cm above the paper, so H (made for the paper
plane) puts it slightly too far from the point right below the camera. For a
camera looking (roughly) straight down, the fix is a scale towards that point
by (Hc - h) / Hc, where Hc is the camera height and h the marker height.
"""
import math

import cv2
import numpy as np

from common import Pose


def _make_detector(dict_name):
    aruco = cv2.aruco
    dictionary = aruco.getPredefinedDictionary(getattr(aruco, dict_name))
    params = aruco.DetectorParameters()
    params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    if hasattr(aruco, "ArucoDetector"):                       # OpenCV >= 4.7
        det = aruco.ArucoDetector(dictionary, params)
        return lambda gray: det.detectMarkers(gray)
    return lambda gray: aruco.detectMarkers(gray, dictionary, parameters=params)


class Tracker:
    def __init__(self, s):
        self.s = s
        self._detect = _make_detector(s.ARUCO_DICT)
        self.H = None          # image -> paper
        self.Hinv = None       # paper -> image
        self.nadir = None      # paper point right below the camera
        self.cam_height = s.CAMERA_HEIGHT_MM
        self._samples = {i: [] for i in s.CORNER_IDS}
        self.lost_frames = 0

    # ------------------------------------------------------------ detection
    def detect(self, frame):
        """{marker_id: 4x2 array of image corners (TL, TR, BR, BL)}"""
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self._detect(gray)
        if ids is None:
            return {}
        return {int(i): c.reshape(4, 2).astype(np.float64) for i, c in zip(ids.ravel(), corners)}

    # ------------------------------------------------------------ paper
    def corner_positions(self):
        s = self.s
        a, b, c, d = s.CORNER_IDS
        return {a: (0.0, 0.0), b: (s.PAPER_W, 0.0), c: (s.PAPER_W, s.PAPER_H), d: (0.0, s.PAPER_H)}

    def add_paper_sample(self, markers):
        """Collect corner marker centres; returns how many corners were seen."""
        seen = 0
        for i in self.s.CORNER_IDS:
            if i in markers:
                self._samples[i].append(markers[i].mean(axis=0))
                seen += 1
        return seen

    def paper_ready(self, min_samples=15):
        return all(len(v) >= min_samples for v in self._samples.values())

    def lock_paper(self, frame_shape):
        """Compute H from the median of the collected samples."""
        pos = self.corner_positions()
        img = np.array([np.median(self._samples[i], axis=0) for i in self.s.CORNER_IDS])
        pap = np.array([pos[i] for i in self.s.CORNER_IDS])
        self.H, _ = cv2.findHomography(img, pap)
        self.Hinv = np.linalg.inv(self.H)
        h, w = frame_shape[:2]
        self.nadir = self.to_paper([[w / 2.0, h / 2.0]])[0]      # fallback: image centre
        self.cam_height = self.s.CAMERA_HEIGHT_MM
        self._locate_camera(img, pap, w, h)
        return self.H

    def _locate_camera(self, img, pap, w, h):
        """Where exactly is the camera? (needed for the parallax of the high robot marker)
        A tilt of only 2 deg moves the point under the camera ~3 cm away from the
        image centre. The focal length comes from the image scale (px per mm on
        the paper) times the measured camera height, so no chessboard calibration
        is needed; then solvePnP on the 4 corner markers gives the camera position."""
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
        C = (-R.T @ tvec).ravel()                 # camera centre in paper coordinates
        if C[2] < 0:                              # mirrored solution: camera below the paper
            return
        if 0.5 * hc < C[2] < 2.0 * hc:            # sanity check
            self.nadir = C[:2]
            self.cam_height = float(C[2])

    def to_paper(self, pts):
        pts = np.asarray(pts, np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.H).reshape(-1, 2)

    def to_image(self, pts):
        pts = np.asarray(pts, np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.Hinv).reshape(-1, 2)

    # ------------------------------------------------------------ robot
    def marker_on_paper(self, markers):
        """Robot marker centre (x, y) and the angle of its 'up' direction, both
        in paper coordinates with the parallax correction. None if not seen."""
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
        """Polygon (paper mm) where the ROBOT marker centre can be and still be
        seen by the camera: image border mapped to the paper, with the same
        parallax correction as the marker."""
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

    # ------------------------------------------------------------ drawing
    def rectify(self, frame, px_per_mm=2.0, margin=30.0):
        """Top-down 'scan' of the paper (y up like the paper frame)."""
        s = self.s
        w = int((s.PAPER_W + 2 * margin) * px_per_mm)
        h = int((s.PAPER_H + 2 * margin) * px_per_mm)
        # paper mm -> rectified pixel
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
