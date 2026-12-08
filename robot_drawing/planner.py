import json
import math
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "vectorize"))

'''
Lê os traços do ficheiro paths.json feito pelo M2.
'''
def load_paths_json(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return [[tuple(p) for p in s] for s in data["strokes"]]

'''
Chama o vectorize.py do M2 para transformar uma foto em traços.
'''
def strokes_from_image(bgr, out_dir, epsilon=1.5):
    import vectorize
    return vectorize.vectorize(bgr, width_mm=100.0, epsilon=epsilon, out_dir=str(out_dir))

'''
Escreve um palavra com uma letra tipo manuscrita. Serve para testar
sem escrever à mão --text Ola
'''
def text_image(word, height_px=260):
    font, scale, thick = cv2.FONT_HERSHEY_SCRIPT_SIMPLEX, 4.0, 9
    (tw, th), base = cv2.getTextSize(word, font, scale, thick)
    img = np.full((th + base + 80, tw + 80, 3), 255, np.uint8)
    cv2.putText(img, word, (40, th + 40), font, scale, (20, 20, 20), thick, cv2.LINE_AA)
    return img

'''
Comprimento de um traço que soma aos bocadinhos.
'''
def _length(s):
    return sum(math.dist(a, b) for a, b in zip(s, s[1:]))

'''
Aumenta ou diminui a palavra sem esticar para caber no papel, até 
32 cm de largura e pôe-na no meio.
'''
def fit_to_paper(strokes, s):
    pts = np.array([p for st in strokes for p in st], float)
    lo, hi = pts.min(axis=0), pts.max(axis=0)
    size = np.maximum(hi - lo, 1e-6)
    avail_w = min(s.TEXT_MAX_WIDTH_MM, s.PAPER_W - 2 * s.TEXT_MARGIN_MM)
    avail_h = s.PAPER_H - 2 * s.TEXT_MARGIN_MM
    k = min(avail_w / size[0], avail_h / size[1])
    centre = np.array([s.PAPER_W / 2, s.PAPER_H / 2])
    off = centre - (lo + size / 2) * k
    return [[tuple(np.array(p) * k + off) for p in st] for st in strokes], k

'''
Tira os pontos muito juntos. Fica só com pontos com pelo menos 3 mm
entre eles. O primeiro e o último ficam sempre.
'''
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

'''
Se um traço acaba onde o seguinte começa menos de 2.5 mm, junta-os.
Assim há menos trocas de canetas.
'''
def merge_touching(strokes, gap):
    out = []
    for st in strokes:
        if out and math.dist(out[-1][-1], st[0]) <= gap:
            out[-1] = out[-1] + st[1:]
        else:
            out.append(list(st))
    return out

'''
Escolhe a ordem dos traços. A partir de onde está o robô, vai sempre
para o traço mais perto por qualuqer uma das pontas, e se for preciso 
desenha-o ao contrário. 
'''
def order_from(strokes, start):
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

'''
Faz tudo por ordem: ordenar, juntar, transformar traços minúsculos
em pontos o ponto do i e tirar pontos a mais.
'''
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

'''
Lista de todos os sítios por onde a caneta vai passar, incluindo os 
pontos de aproximação. 
'''
def _pen_positions(plan, s):
    pts = [p for st in plan for p in st]
    for st in plan:
        j = next((j for j in range(1, len(st)) if math.dist(st[0], st[j]) >= 2.0), None)
        if j is not None:
            a = math.atan2(st[j][1] - st[0][1], st[j][0] - st[0][0])
            pts.append((st[0][0] - s.PRE_DIST * math.cos(a), st[0][1] - s.PRE_DIST * math.sin(a)))
    return pts

'''
Confirma que a câmara vê sempre o marcador do robô: 
1 - o marcador nunca sai da imagem, seja qual for a direção do robô;
2 - visto pela câmara, o marcador do robô nunca fica por 
cima de um marcador de canto (colados, nenhum dos dois é reconhecido)
'''
def fits_view(plan, s, visible, nadir=None):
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
                mx, my = x - off * math.cos(a), y - off * math.sin(a)
                sx, sy = nx + (mx - nx) * k, ny + (my - ny) * k
                d = min(math.dist((sx, sy), c) for c in corners)
                worst = min(worst, d - clear)
    return worst >= 0, worst

'''
Faz o plano. Se o fits_view disser que não cabe, encolhe a palavra 5%
de cada vez (no máximo 30%) e avisa.
'''
def make_plan(strokes, s, start=(0.0, 0.0), visible=None, nadir=None):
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

'''
Escreve um resumo: quantos traços, quanto desenha e quanto viaja 
sem caneta.
'''
def describe(plan):
    draw = sum(_length(st) for st in plan)
    travel = sum(math.dist(a[-1], b[0]) for a, b in zip(plan, plan[1:]))
    return f"{len(plan)} strokes (= {len(plan)} pen swaps), draw {draw:.0f} mm, travel {travel:.0f} mm"
