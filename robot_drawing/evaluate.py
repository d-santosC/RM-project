"""
Validation of M3 (replaces "compare with odometry" from the proposal):

1. estimated path: pen positions measured by the overhead camera while drawing,
   compared with the planned strokes.
2. photo of the result: the final overhead frame is rectified with the paper
   homography (a top-down "scan"), the ink is segmented and compared with the
   plan -> this measures the REAL drawing on the paper, automatically.
3. (simulator only) the true pen trail.

Metrics (mm): mean / RMS / max distance of the drawn points to the planned
stroke, coverage = % of the planned stroke that has ink within 2 mm, and the
start error of each stroke (how well the robot came back after a pen swap).
"""
import json
import math

import cv2
import numpy as np


def _seg_dist(p, a, b):
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    if L2 < 1e-12:
        return math.dist(p, a)
    t = max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / L2))
    return math.dist(p, (ax + t * dx, ay + t * dy))


def dist_to_polyline(p, poly):
    if len(poly) == 1:
        return math.dist(p, poly[0])
    return min(_seg_dist(p, a, b) for a, b in zip(poly, poly[1:]))


def nearest_on_polyline(p, poly):
    best, bq = math.inf, poly[0]
    for (ax, ay), (bx, by) in zip(poly, poly[1:]):
        dx, dy = bx - ax, by - ay
        L2 = dx * dx + dy * dy
        t = 0.0 if L2 < 1e-12 else max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / L2))
        q = (ax + t * dx, ay + t * dy)
        d = math.dist(p, q)
        if d < best:
            best, bq = d, q
    return bq


def constant_shift(plan, drawn):
    """Average offset drawn - plan (a camera tilt / parallax residue shows up
    as a constant shift of the whole word, which doesn't change its shape)."""
    vecs = [np.subtract(p, nearest_on_polyline(p, P)) for P, D in zip(plan, drawn) if len(P) > 1
            for p in D]
    return np.mean(vecs, axis=0) if vecs else np.zeros(2)


def resample(poly, step=1.0):
    out = [poly[0]]
    for a, b in zip(poly, poly[1:]):
        n = max(1, int(math.dist(a, b) / step))
        out += [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n) for i in range(1, n + 1)]
    return out


def path_metrics(plan, drawn, tol=2.0):
    """plan, drawn: lists of strokes (lists of (x, y)), same order."""
    dists, cover_ok, cover_n, starts = [], 0, 0, []
    for P, D in zip(plan, drawn):
        if not D:
            continue
        dists += [dist_to_polyline(p, P) for p in D]
        starts.append(math.dist(D[0], P[0]))
        if len(D) >= 2:
            for q in resample(P, 1.0):
                cover_n += 1
                cover_ok += dist_to_polyline(q, D) <= tol
        else:
            cover_n += 1
            cover_ok += math.dist(D[0], P[0]) <= tol
    if not dists:
        return {}
    d = np.array(dists)
    shift = constant_shift(plan, drawn)
    shape = np.array([dist_to_polyline(tuple(np.subtract(p, shift)), P)
                      for P, D in zip(plan, drawn) for p in D])
    return {"constant_shift_mm": [round(float(v), 2) for v in shift],
            "shape_mean_mm": round(float(shape.mean()), 2),
            "shape_p95_mm": round(float(np.percentile(shape, 95)), 2),
            "mean_mm": round(float(d.mean()), 2), "rms_mm": round(float(np.sqrt((d ** 2).mean())), 2),
            "p95_mm": round(float(np.percentile(d, 95)), 2), "max_mm": round(float(d.max()), 2),
            "coverage_2mm_%": round(100.0 * cover_ok / max(cover_n, 1), 1),
            "start_error_mean_mm": round(float(np.mean(starts)), 2),
            "start_error_max_mm": round(float(np.max(starts)), 2),
            "strokes_drawn": len(starts), "strokes_planned": len(plan)}


def estimated_strokes(rows, n):
    out = [[] for _ in range(n)]
    for r in rows:
        if r["state"] == "DRAW" and r["x"] != "" and r["stroke"] < n:
            out[r["stroke"]].append((float(r["x"]), float(r["y"])))
    return out


def photo_metrics(tracker, frame, plan, out, px_per_mm=3.0, margin=30.0):
    s = tracker.s
    rect, P = tracker.rectify(frame, px_per_mm, margin)
    gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
    ink = cv2.adaptiveThreshold(cv2.GaussianBlur(gray, (5, 5), 0), 255,
                                cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 41, 12)
    to_px = lambda p: (P @ np.array([p[0], p[1], 1.0]))[:2]
    # only look inside the marker rectangle, without the markers themselves
    roi = np.zeros_like(ink)
    poly = np.array([to_px(p) for p in [(0, 0), (s.PAPER_W, 0), (s.PAPER_W, s.PAPER_H), (0, s.PAPER_H)]], np.int32)
    cv2.fillPoly(roi, [poly], 255)
    r = (s.CORNER_MARKER_MM / 2 + 12) * px_per_mm
    for c in poly:
        cv2.rectangle(roi, tuple((c - r).astype(int)), tuple((c + r).astype(int)), 0, -1)
    ink = cv2.bitwise_and(ink, roi)
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    plan_img = np.full_like(ink, 255)
    for st in plan:
        pts = np.array([to_px(p) for p in st], np.int32)
        cv2.polylines(plan_img, [pts], False, 0, 1)
        cv2.circle(plan_img, tuple(pts[0]), 0, 0, -1)
    d_plan = cv2.distanceTransform(plan_img, cv2.DIST_L2, 5) / px_per_mm
    d_ink = cv2.distanceTransform(255 - ink, cv2.DIST_L2, 5) / px_per_mm
    vals = d_plan[ink > 0]
    samples = [to_px(q) for st in plan for q in resample(st, 1.0)]
    h, w = ink.shape
    cov = [d_ink[int(round(y)), int(round(x))] <= 2.0 for x, y in samples if 0 <= x < w and 0 <= y < h]
    # picture: rectified photo + plan in green
    vis = rect.copy()
    for st in plan:
        pts = np.array([to_px(p) for p in st], np.int32)
        cv2.polylines(vis, [pts], False, (0, 200, 0), 1, cv2.LINE_AA)
    cv2.imwrite(str(out / "paper_rectified.png"), rect)
    cv2.imwrite(str(out / "paper_vs_plan.png"), vis)
    cv2.imwrite(str(out / "paper_ink_mask.png"), ink)
    if vals.size == 0:
        return {"ink_pixels": 0}
    return {"ink_mean_dist_to_plan_mm": round(float(vals.mean()), 2),
            "ink_p95_dist_to_plan_mm": round(float(np.percentile(vals, 95)), 2),
            "ink_within_2mm_%": round(100.0 * float((vals <= 2.0).mean()), 1),
            "plan_covered_by_ink_2mm_%": round(100.0 * float(np.mean(cov)) if cov else 0.0, 1)}


def draw_comparison(plan, est, true_trail, s, path, px_per_mm=3.0, margin=20.0):
    w = int((s.PAPER_W + 2 * margin) * px_per_mm)
    h = int((s.PAPER_H + 2 * margin) * px_per_mm)
    img = np.full((h, w, 3), 255, np.uint8)
    to_px = lambda p: (int(round((p[0] + margin) * px_per_mm)), int(round((s.PAPER_H + margin - p[1]) * px_per_mm)))
    for a, b in zip(plan, plan[1:]):
        cv2.line(img, to_px(a[-1]), to_px(b[0]), (210, 210, 210), 1, cv2.LINE_AA)   # pen-up moves
    for st in plan:
        cv2.polylines(img, [np.array([to_px(p) for p in st])], False, (160, 230, 160), 7, cv2.LINE_AA)
    for st in (true_trail or []):
        if len(st) > 1:
            cv2.polylines(img, [np.array([to_px(p) for p in st])], False, (40, 40, 220), 1, cv2.LINE_AA)
    for st in est:
        if len(st) > 1:
            cv2.polylines(img, [np.array([to_px(p) for p in st])], False, (200, 90, 0), 1, cv2.LINE_AA)
    legend = [("planned (2 mm wide band)", (120, 200, 120)), ("camera estimate", (200, 90, 0))]
    if true_trail:
        legend.append(("true pen (simulator)", (40, 40, 220)))
    for i, (txt, col) in enumerate(legend):
        cv2.putText(img, txt, (10, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
    cv2.imwrite(str(path), img)


def evaluate(plan, rows, tracker, final_frame, out, true_trail=None):
    est = estimated_strokes(rows, len(plan))
    res = {"camera_estimate": path_metrics(plan, est)}
    if true_trail:
        res["true_pen_simulator"] = path_metrics(plan, true_trail)
    if final_frame is not None:
        res["photo"] = photo_metrics(tracker, final_frame, plan, out)
    draw_comparison(plan, est, true_trail, tracker.s, out / "plan_vs_drawn.png")
    if rows:
        res["duration_s"] = rows[-1]["t"]
    (out / "metrics.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res
