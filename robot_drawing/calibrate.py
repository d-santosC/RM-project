import argparse
import json
import math
from pathlib import Path

import numpy as np

from common import CALIBRATION_FILE, load_settings, wrap
from session import Session, put_text

STRAIGHT_UNITS = 100
STRAIGHT_S = 3.0
SPIN_UNITS = 60

'''
Põe as rodas a uma velocidade fixa durante um tempo e anota a 
posição e o ângulo do marcador em cada foto.
'''
def record(ses, left, right, duration, label):
    tr, robot = ses.tracker, ses.robot
    samples = []
    robot.set_wheels(left, right)
    t0 = ses.now()
    while ses.now() - t0 < duration:
        t_cap, frame = ses.tick()
        markers = tr.detect(frame)
        m = tr.marker_on_paper(markers)
        if m is not None:
            samples.append((t_cap, m[0][0], m[0][1], m[1]))
        img = tr.draw_overlay(frame, markers=markers)
        put_text(img, [f"Calibration: {label}", "q = abort"])
        if ses.show(img) in (27, ord("q")):
            robot.stop()
            raise SystemExit("Aborted")
    robot.stop()
    t1 = ses.now()
    while ses.now() - t1 < 0.6:
        ses.show(ses.tick()[1])
    return t0, np.array(samples)

'''
Encontra o círculo que passa melhor por um monte de pontos.
'''
def fit_circle(x, y):
    A = np.column_stack([x, y, np.ones_like(x)])
    b = x ** 2 + y ** 2
    c = np.linalg.lstsq(A, b, rcond=None)[0]
    cx, cy = c[0] / 2, c[1] / 2
    return cx, cy, math.sqrt(c[2] + cx ** 2 + cy ** 2)

'''
Espera pelo ESPAÇO com o robô à vista.
'''
def wait_for_go(ses):
    if ses.headless:
        return
    print("Robot on the paper WITHOUT pen, 15 cm free around it. SPACE (or robot button) to start.")
    while True:
        _, frame = ses.tick()
        markers = ses.tracker.detect(frame)
        img = ses.tracker.draw_overlay(frame, markers=markers)
        ok = ses.tracker.marker_on_paper(markers) is not None
        put_text(img, ["Robot WITHOUT pen, 15 cm free around it",
                       "SPACE = start calibration" if ok else "Robot marker NOT visible"])
        k = ses.show(img)
        if (k == ord(" ") or ses.robot.button_pressed()) and ok:
            return
        if k in (27, ord("q")):
            raise SystemExit("Aborted")

'''
O robô faz dois movimentos:
1. anda em frente 3 s e volta. Daí sai a velocidade real 
(MM_S_PER_UNIT), se o marcador está torto (HEADING_OFFSET_DEG) 
e se as rodas são diferentes (o robô faz uma curvinha).
2. roda no sítio mais de uma volta, para um lado e para o outro.
O marcador faz um círculo à volta do ponto onde o robô roda, 
que é onde está a caneta. O centro do círculo dá o PEN_OFFSET_MM. 
A rapidez a rodar dá a WHEEL_BASE_MM. Os valores dependem uns dos outros,
por isso as contas repetem-se 4 vezes até acertarem. 
Grava tudo no calibration.json.
'''
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", required=True, help="index of the overhead camera")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--out", default=str(CALIBRATION_FILE))
    ap.add_argument("--thymio", help="name (or start of the id) of our Thymio, when several are on")
    args = ap.parse_args()

    s = load_settings(None)
    if args.thymio:
        s.THYMIO_NAME = args.thymio
    ses = Session(s, camera=args.camera, headless=args.headless)
    try:
        ses.lock_paper()
        wait_for_go(ses)

        t_cmd, fw = record(ses, STRAIGHT_UNITS, STRAIGHT_UNITS, STRAIGHT_S, "straight forward")
        record(ses, -STRAIGHT_UNITS, -STRAIGHT_UNITS, STRAIGHT_S, "back")
        moved = np.hypot(fw[:, 1] - fw[0, 1], fw[:, 2] - fw[0, 2])
        reaction = fw[np.argmax(moved > 1.0), 0] - t_cmd if (moved > 1.0).any() else float("nan")
        st = fw[fw[:, 0] >= fw[0, 0] + 0.5 + max(reaction, 0)]

        centres, rates = [], []
        for sign in (+1, -1):
            dur = 2 * math.pi * 1.15 / (2 * SPIN_UNITS * 0.3 / s.WHEEL_BASE_MM)
            dur = min(dur, 25.0)
            _, sp = record(ses, -sign * SPIN_UNITS, sign * SPIN_UNITS, dur,
                           "spinning " + ("left" if sign > 0 else "right"))
            sp = sp[sp[:, 0] >= sp[0, 0] + 0.5]
            cx, cy, r = fit_circle(sp[:, 1], sp[:, 2])
            offs = []
            for _, mx, my, a in sp:
                vx, vy = cx - mx, cy - my
                offs.append((math.cos(a) * vx + math.sin(a) * vy, -math.sin(a) * vx + math.cos(a) * vy))
            centres.append(np.mean(offs, axis=0))
            a_unw = np.unwrap(sp[:, 3])
            rates.append(abs(np.polyfit(sp[:, 0], a_unw, 1)[0]))
            print(f"  spin {'+' if sign > 0 else '-'}: circle radius {r:.1f} mm")
        icr = np.mean(centres, axis=0)

        pen = icr.copy()
        for _ in range(4):
            ca, sa = np.cos(st[:, 3]), np.sin(st[:, 3])
            px = st[:, 1] + ca * pen[0] - sa * pen[1]
            py = st[:, 2] + sa * pen[0] + ca * pen[1]
            dt = st[-1, 0] - st[0, 0]
            dx, dy = px[-1] - px[0], py[-1] - py[0]
            dist = math.hypot(dx, dy)
            speed = dist / dt
            mm_per_unit = speed / STRAIGHT_UNITS
            ang = np.unwrap(st[:, 3])
            heading_offset = wrap(math.atan2(dy, dx) - (ang[0] + ang[-1]) / 2)
            curvature = (ang[-1] - ang[0]) / dist
            wheel_base = 2 * SPIN_UNITS * mm_per_unit / np.mean(rates)
            lateral = wheel_base ** 2 * curvature / 4
            left = (math.cos(heading_offset + math.pi / 2), math.sin(heading_offset + math.pi / 2))
            pen = np.array([icr[0] - lateral * left[0], icr[1] - lateral * left[1]])
        pen = (float(pen[0]), float(pen[1]))

        cal = {"PEN_OFFSET_MM": [round(pen[0], 2), round(pen[1], 2)],
               "HEADING_OFFSET_DEG": round(math.degrees(heading_offset), 2),
               "MM_S_PER_UNIT": round(mm_per_unit, 4),
               "WHEEL_BASE_MM": round(float(wheel_base), 1)}
        Path(args.out).write_text(json.dumps(cal, indent=1), encoding="utf-8")

        print("\n=== calibration ===")
        print(f"pen offset (marker frame): {cal['PEN_OFFSET_MM']} mm   (config.py: {list(s.PEN_OFFSET_MM)})")
        print(f"heading offset: {cal['HEADING_OFFSET_DEG']} deg   (config.py: {s.HEADING_OFFSET_DEG})")
        print(f"speed: {speed:.1f} mm/s at {STRAIGHT_UNITS} units -> MM_S_PER_UNIT = {mm_per_unit:.4f}"
              f"   (config.py: {s.MM_S_PER_UNIT})")
        print(f"wheel base: {wheel_base:.1f} mm   (config.py: {s.WHEEL_BASE_MM})")
        drift = curvature * 1000
        print(f"wheel mismatch: drifts {math.degrees(drift):+.1f} deg per metre open-loop "
              f"(the camera loop corrects this)")
        print(f"reaction delay (command -> movement seen): {reaction * 1000:.0f} ms "
              f"(includes camera latency + motor start)")
        print("saved to", args.out)
    finally:
        ses.close()


if __name__ == "__main__":
    main()
