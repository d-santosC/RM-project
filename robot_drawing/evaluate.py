import json
import math

import cv2
import numpy as np

'''
Distância de um ponto a um bocadinho de linha reta.
'''
# calculate the shortest distance from a point to one line segment
def _seg_dist(p, a, b):
    ax, ay = a
    bx, by = b
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    if L2 < 1e-12:
        return math.dist(p, a)
    t = max(0.0, min(1.0, ((p[0] - ax) * dx + (p[1] - ay) * dy) / L2))
    return math.dist(p, (ax + t * dx, ay + t * dy))

'''
Distância de um ponto a um traço inteiro (o bocadinho mais perto).
'''
# calculate the shortest distance from a point to an entire polyline
def dist_to_polyline(p, poly):
    if len(poly) == 1:
        return math.dist(p, poly[0])
    return min(_seg_dist(p, a, b) for a, b in zip(poly, poly[1:]))

'''
O ponto do traço mais perto.
'''
# find the closest point on a polyline to a given point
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

'''
Vê se o desenho todo ficou deslocado para o mesmo lado. 
Se ficou, a forma está certa, só está no sítio errado.
'''
# estimate the constant 2d offset between planned and observed paths
def constant_shift(plan, drawn):
    vecs = [np.subtract(p, nearest_on_polyline(p, P)) for P, D in zip(plan, drawn) if len(P) > 1
            for p in D]
    return np.mean(vecs, axis=0) if vecs else np.zeros(2)

'''
Põe pontos de 1 em 1 mm ao longo de um traço.
'''
# resample a polyline into evenly spaced points along every segment
def resample(poly, step=1.0):
    out = [poly[0]]
    for a, b in zip(poly, poly[1:]):
        n = max(1, int(math.dist(a, b) / step))
        out += [(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n) for i in range(1, n + 1)]
    return out

'''
Compara o caminho que a câmara viu com o plano: distância média, 
a pior, quanto do plano tem caminho a menos de 2 mm, e o 
erro no início de cada traço.
'''
# compare planned strokes with camera-estimated strokes and calculate accuracy metrics
def path_metrics(plan, drawn, tol=2.0):
    # for each stroke, measure observed points against the planned polyline
    dists, cover_ok, cover_n, starts = [], 0, 0, []
    for P, D in zip(plan, drawn):
        if not D:
            continue
        dists += [dist_to_polyline(p, P) for p in D]
        starts.append(math.dist(D[0], P[0]))
        
        # resample the planned stroke and test whether it is covered by
        # observed points within the tolerance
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
    
    # remove the mean position offset before evaluating shape accuracy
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

'''
Tira do registo as posições da caneta enquanto estava a desenhar.
'''
# extract camera-estimated drawing points from rows in the draw state
def estimated_strokes(rows, n):
    out = [[] for _ in range(n)]
    for r in rows:
        if r["state"] == "DRAW" and r["x"] != "" and r["stroke"] < n:
            out[r["stroke"]].append((float(r["x"]), float(r["y"])))
    return out

'''
Pega na foto final, endireita-a, encontra a tinta e compara a 
tinta com o plano. Mede o desenho verdadeiro no papel.
'''
# compare a final photograph with the planned strokes on a rectified paper view
def photo_metrics(tracker, frame, plan, out, px_per_mm=3.0, margin=30.0):
    
    # rectify the photograph and convert it to grayscale
    s = tracker.s
    rect, P = tracker.rectify(frame, px_per_mm, margin)
    gray = cv2.cvtColor(rect, cv2.COLOR_BGR2GRAY)
    
    # highlight dark ink pixels relative to the paper background
    ink = cv2.adaptiveThreshold(cv2.GaussianBlur(gray, (5, 5), 0), 255,
                                cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 41, 12)
    to_px = lambda p: (P @ np.array([p[0], p[1], 1.0]))[:2]
    
    # keep only ink inside the paper region
    roi = np.zeros_like(ink)
    poly = np.array([to_px(p) for p in [(0, 0), (s.PAPER_W, 0), (s.PAPER_W, s.PAPER_H), (0, s.PAPER_H)]], np.int32)
    cv2.fillPoly(roi, [poly], 255)
    
    # exclude corner-marker areas that could be mistaken for drawing ink
    r = (s.CORNER_MARKER_MM / 2 + 12) * px_per_mm
    for c in poly:
        cv2.rectangle(roi, tuple((c - r).astype(int)), tuple((c + r).astype(int)), 0, -1)
    ink = cv2.bitwise_and(ink, roi)
    ink = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    
    # rasterize the planned strokes as reference lines
    plan_img = np.full_like(ink, 255)
    for st in plan:
        pts = np.array([to_px(p) for p in st], np.int32)
        cv2.polylines(plan_img, [pts], False, 0, 1)
        cv2.circle(plan_img, tuple(pts[0]), 0, 0, -1)
        
    # calculate two-way pixel distances in millimeters:
    # ink-to-plan measures drawing accuracy, and plan-to-ink measures coverage
    d_plan = cv2.distanceTransform(plan_img, cv2.DIST_L2, 5) / px_per_mm
    d_ink = cv2.distanceTransform(255 - ink, cv2.DIST_L2, 5) / px_per_mm
    vals = d_plan[ink > 0]
    
    # resample planned strokes and check whether ink exists within 2 mm
    samples = [to_px(q) for st in plan for q in resample(st, 1.0)]
    h, w = ink.shape
    cov = [d_ink[int(round(y)), int(round(x))] <= 2.0 for x, y in samples if 0 <= x < w and 0 <= y < h]
    vis = rect.copy()
    for st in plan:
        pts = np.array([to_px(p) for p in st], np.int32)
        cv2.polylines(vis, [pts], False, (0, 200, 0), 1, cv2.LINE_AA)
        
    # save the rectified paper, planned overlay, and detected ink mask
    cv2.imwrite(str(out / "paper_rectified.png"), rect)
    cv2.imwrite(str(out / "paper_vs_plan.png"), vis)
    cv2.imwrite(str(out / "paper_ink_mask.png"), ink)
    if vals.size == 0:
        return {"ink_pixels": 0}
    return {"ink_mean_dist_to_plan_mm": round(float(vals.mean()), 2),
            "ink_p95_dist_to_plan_mm": round(float(np.percentile(vals, 95)), 2),
            "ink_within_2mm_%": round(100.0 * float((vals <= 2.0).mean()), 1),
            "plan_covered_by_ink_2mm_%": round(100.0 * float(np.mean(cov)) if cov else 0.0, 1)}

'''
Faz a imagem plan_vs_drawn.png (verde grosso = plano,
azul = o que a câmara viu, cinzento = viagens sem caneta).
'''
# draw planned and camera-estimated strokes side by side on one paper image
def draw_comparison(plan, est, s, path, px_per_mm=3.0, margin=20.0):
    
    # create a white paper-sized canvas and convert paper points to pixels
    w = int((s.PAPER_W + 2 * margin) * px_per_mm)
    h = int((s.PAPER_H + 2 * margin) * px_per_mm)
    img = np.full((h, w, 3), 255, np.uint8)
    to_px = lambda p: (int(round((p[0] + margin) * px_per_mm)), int(round((s.PAPER_H + margin - p[1]) * px_per_mm)))
    
    # draw travel links between strokes in gray
    for a, b in zip(plan, plan[1:]):
        cv2.line(img, to_px(a[-1]), to_px(b[0]), (210, 210, 210), 1, cv2.LINE_AA)
        
    # draw the planned strokes as a thick green band
    for st in plan:
        cv2.polylines(img, [np.array([to_px(p) for p in st])], False, (160, 230, 160), 7, cv2.LINE_AA)
        
    # overlay camera-estimated motion in orange
    for st in est:
        if len(st) > 1:
            cv2.polylines(img, [np.array([to_px(p) for p in st])], False, (200, 90, 0), 1, cv2.LINE_AA)
    legend = [("planned (2 mm wide band)", (120, 200, 120)), ("camera estimate", (200, 90, 0))]
    for i, (txt, col) in enumerate(legend):
        cv2.putText(img, txt, (10, 22 + 22 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.6, col, 2)
    cv2.imwrite(str(path), img)

'''
Faz tudo e grava metrics.json.
'''
# combine camera, photograph, duration, and image metrics into the final report
def evaluate(plan, rows, tracker, final_frame, out):
    
    # always include metrics based on the robot's camera-estimated positions
    est = estimated_strokes(rows, len(plan))
    res = {"camera_estimate": path_metrics(plan, est)}
    
    # add physical-paper measurements only when a final photograph is available
    if final_frame is not None:
        res["photo"] = photo_metrics(tracker, final_frame, plan, out)
        
    # create a visual overlay of planned and estimated strokes
    draw_comparison(plan, est, tracker.s, out / "plan_vs_drawn.png")
    
    # use the final log timestamp as the total recorded duration
    if rows:
        res["duration_s"] = rows[-1]["t"]
    (out / "metrics.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    return res
