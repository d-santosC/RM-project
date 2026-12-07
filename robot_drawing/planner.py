"""
M2 -> M3 bridge: take the strokes from vectorize.py (paths.json) and turn them
into a drawing plan on the paper.

  1. scale/centre the word inside the paper (Thymio needs big letters)
  2. drop points closer than MIN_POINT_SPACING (the robot can't follow 1 mm zig-zags)
  3. join strokes whose end/start touch (saves a pen swap)
  4. turn tiny strokes into dots (the dot of an "i")

A "stroke" is a list of (x, y) in paper mm: pen goes in at the first point,
follows the rest, pen comes out at the last point.
"""
import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "vectorize"))


def load_paths_json(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [[tuple(p) for p in s] for s in data["strokes"]]


def strokes_from_image(bgr, out_dir, epsilon=1.5):
    """Run the M2 vectorizer on an image (webcam capture or file)."""
    import vectorize  # ../vectorize/vectorize.py
    return vectorize.vectorize(bgr, width_mm=100.0, epsilon=epsilon, out_dir=str(out_dir))


def text_image(word, height_px=260):
    """Render a word in a handwriting-like font -> lets you test without a webcam."""
    font, scale, thick = cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 4.0, 9
    (tw, th), base = cv2.getTextSize(word, font, scale, thick)
    img = np.full((th + base + 80, tw + 80, 3), 255, np.uint8)
    cv2.putText(img, word, (40, th + 40), font, scale, (20, 20, 20), thick, cv2.LINE_AA)
    return img


def _length(s):
    return sum(math.dist(a, b) for a, b in zip(s, s[1:]))


def fit_to_paper(strokes, s):
    """Scale + translate so the word fits the paper (keeps aspect ratio)."""
    pts = np.array([p for st in strokes for p in st], float)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    size = np.maximum(hi - lo, 1e-6)
    avail_w = min(s.TEXT_MAX_WIDTH_MM, s.PAPER_W - 2 * s.TEXT_MARGIN_MM)
    avail_h = s.PAPER_H - 2 * s.TEXT_MARGIN_MM
    k = min(avail_w / size[0], avail_h / size[1])
    centre = np.array([s.PAPER_W / 2, s.PAPER_H / 2])
    off = centre - (lo + size / 2) * k
    return [[tuple(np.array(p) * k + off) for p in st] for st in strokes], k


def thin_points(st, spacing):
    if len(st) < 2:
        return st
    out = [st[0]]
    for p in st[1:-1]:
        if math.dist(p, out[-1]) >= spacing:
            out.append(p)
    if math.dist(st[-1], out[-1]) >= spacing * 0.5 or len(out) == 1:
        out.append(st[-1])
    else:
        out[-1] = st[-1]
    return out


def merge_touching(strokes, gap):
    out = []
    for st in strokes:
        if out and math.dist(out[-1][-1], st[0]) <= gap:
            out[-1] = out[-1] + st[1:]
        else:
            out.append(list(st))
    return out


def order_from(strokes, start):
    """Greedy nearest stroke (either direction) from the robot's start."""
    rest, pos, out = list(strokes), start, []
    while rest:
        options = [(math.dist(pos, st[0]), i, False) for i, st in enumerate(rest)]
        options += [(math.dist(pos, st[-1]), i, True) for i, st in enumerate(rest)]
        _, i, rev = min(options)
        st = rest.pop(i)
        st = st[::-1] if rev else st
        out.append(st)
        pos = st[-1]
    return out


def _build(strokes, s, start):
    strokes = order_from(strokes, start)
    strokes = merge_touching(strokes, s.MERGE_GAP_MM)
    plan = []
    for st in strokes:
        if _length(st) < s.MIN_STROKE_MM:
            if s.KEEP_DOTS:
                c = tuple(np.mean(st, axis=0))
                plan.append([c, c])
            continue
        plan.append([tuple(map(float, p)) for p in thin_points(st, s.MIN_POINT_SPACING)])
    return plan


def _pen_positions(plan, s):
    """Every point the pen will visit, including the approach points."""
    pts = [p for st in plan for p in st]
    for st in plan:
        j = next((j for j in range(1, len(st)) if math.dist(st[0], st[j]) >= 2.0), None)
        if j is not None:
            a = math.atan2(st[j][1] - st[0][1], st[j][0] - st[0][0])
            pts.append((st[0][0] - s.PRE_DIST * math.cos(a), st[0][1] - s.PRE_DIST * math.sin(a)))
    return pts


def fits_view(plan, s, visible, nadir=None):
    """Can the camera see the robot marker everywhere the pen will go?
    1. The marker is beside the pen and turns around it, so every pen position
       needs a free circle of radius r inside the camera view.
    2. Seen from the camera, the robot marker must never lie on top of a corner
       marker (they would merge and neither is detected). The marker is high
       (above the pen), so it appears pushed away from the point under the
       camera (nadir): that is taken into account for every heading.
    Returns (ok, worst margin in mm)."""
    off = math.hypot(*s.PEN_OFFSET_MM)
    r = off + s.ROBOT_MARKER_MM * 0.75 + 8.0
    poly = np.asarray(visible, np.float32).reshape(-1, 1, 2)
    pts = _pen_positions(plan, s)
    worst = min(cv2.pointPolygonTest(poly, (float(x), float(y)), True) for x, y in pts) - r
    if nadir is not None:
        hc, hm = s.CAMERA_HEIGHT_MM, s.MARKER_HEIGHT_MM
        k = hc / (hc - hm) if hc > hm > 0 else 1.0
        clear = 0.71 * (s.ROBOT_MARKER_MM + 12) + 0.71 * (s.CORNER_MARKER_MM + 12) + 4.0
        corners = [(0.0, 0.0), (s.PAPER_W, 0.0), (s.PAPER_W, s.PAPER_H), (0.0, s.PAPER_H)]
        nx, ny = nadir
        for x, y in pts:
            for a in np.linspace(0, 2 * math.pi, 24, endpoint=False):
                mx, my = x - off * math.cos(a), y - off * math.sin(a)       # marker centre
                sx, sy = nx + (mx - nx) * k, ny + (my - ny) * k             # where it is seen
                d = min(math.dist((sx, sy), c) for c in corners)
                worst = min(worst, d - clear)
    return worst >= 0, worst


def make_plan(strokes, s, start=(0.0, 0.0), visible=None, nadir=None):
    """visible: polygon (paper mm) the camera sees at the robot-marker height
    (Tracker.visible_region). If the robot would leave the picture somewhere,
    the word is made smaller until it doesn't."""
    fitted, k = fit_to_paper(strokes, s)
    plan = _build(fitted, s, start)
    if visible is None:
        return plan, k
    centre = np.mean([p for st in fitted for p in st], axis=0)
    f = 1.0
    ok, margin = fits_view(plan, s, visible, nadir)
    while not ok and f > 0.3:
        f *= 0.95
        shrunk = [[tuple(centre + (np.array(p) - centre) * f) for p in st] for st in fitted]
        plan = _build(shrunk, s, start)
        ok, margin = fits_view(plan, s, visible, nadir)
    if f < 1.0:
        print(f"WARNING: word reduced to {f * 100:.0f}% so the robot marker always stays visible "
              f"(inside the picture, never over a corner marker). To draw bigger: raise the "
              f"camera, frame more table around the paper, or move the corner markers apart.")
    if not ok:
        print(f"WARNING: the robot may still leave the camera view (short by {-margin:.0f} mm).")
    return plan, k * f


def describe(plan):
    draw = sum(_length(st) for st in plan)
    travel = sum(math.dist(a[-1], b[0]) for a, b in zip(plan, plan[1:]))
    return f"{len(plan)} strokes (= {len(plan)} pen swaps), draw {draw:.0f} mm, travel {travel:.0f} mm"
