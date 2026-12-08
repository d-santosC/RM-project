import json
import math
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import config

HERE = Path(__file__).resolve().parent
CALIBRATION_FILE = HERE / "calibration.json"

# position on the paper given by (x, y), orientation given by theta (radians), and time t (seconds)
@dataclass
class Pose:
    x: float
    y: float
    theta: float
    t: float = 0.0

    def xy(self):
        return (self.x, self.y)

# OpenCV renamed the function in version 4.7 (drawMarker → generateImageMarker)
# renaming the function here allows us to support both versions of OpenCV
def aruco_marker_image(dictionary, marker_id, side_px):
    import cv2
    if hasattr(cv2.aruco, "generateImageMarker"):
        return cv2.aruco.generateImageMarker(dictionary, marker_id, side_px)
    return cv2.aruco.drawMarker(dictionary, marker_id, side_px)


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def clamp(v, lo, hi):
    return max(lo, min(hi, v))

# load settings from config.py and optionally override with calibration.json
def load_settings(calibration=CALIBRATION_FILE):
    s = SimpleNamespace(**{k: getattr(config, k) for k in dir(config) if k.isupper()})
    path = Path(calibration) if calibration else None
    if path and path.exists():
        data = json.loads(path.read_text(encoding="utf-8"))
        for k, v in data.items():
            if k.isupper():
                setattr(s, k, tuple(v) if isinstance(v, list) else v)
        s._calibration_loaded = str(path)
    else:
        s._calibration_loaded = None
    return s
