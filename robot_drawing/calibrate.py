"""
Calibrate the robot marker + motors with the overhead camera (2 minutes, no pen).

Put the Thymio on the paper (no pen), with ~15 cm free around it, run:
    python calibrate.py --camera 1          (real)
    python calibrate.py --sim               (simulated)
    (in Webots: controllerArgs "calibrate" of the OVERHEAD robot)

The robot does two open-loop moves:
  1. straight forward then back -> direction of motion vs. marker angle gives
     HEADING_OFFSET_DEG; distance / time gives MM_S_PER_UNIT; the slight curve
     tells how different the two wheels are.
  2. spin in place one full turn -> the marker centre draws a circle around the
     rotation centre = where the pen is (the central hole). That gives
     PEN_OFFSET_MM; the turning rate gives WHEEL_BASE_MM.
Results go to calibration.json (run.py loads it automatically).
"""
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


def record(ses, left, right, duration, label):
    """Drive with fixed wheel speeds and record (t, centre, marker angle)."""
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
    # let it settle (still recording, not used)
    t1 = ses.now()
    while ses.now() - t1 < 0.6:
        ses.show(ses.tick()[1])
    return t0, np.array(samples)


def fit_circle(x, y):
    """Algebraic least-squares circle: returns centre (cx, cy), radius."""
    A = np.column_stack([x, y, np.ones_like(x)])
    b = x ** 2 + y ** 2
    c = np.linalg.lstsq(A, b, rcond=None)[0]
    cx, cy = c[0] / 2, c[1] / 2
    return cx, cy, math.sqrt(c[2] + cx ** 2 + cy ** 2)


def wait_for_go(ses, auto):
    if auto or ses.headless:
        return
    print("Robot on the paper WITHOUT pen, 15 cm free around it. SPACE (or robot button) to start.")
    while True:
        t_cap, frame = ses.tick()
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


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--sim", action="store_true")
    g.add_argument("--webots", action="store_true")
    g.add_argument("--camera", help="index of the overhead camera")
    ap.add_argument("--headless", action="store_true")
    ap.add_argument("--auto", action="store_true", help="don't wait for SPACE")
    ap.add_argument("--out", help="default: calibration.json (calibration_sim.json with --sim)")
    args = ap.parse_args()
    if args.out is None:
        args.out = str(CALIBRATION_FILE.with_name("calibration_sim.json") if args.sim else
                       CALIBRATION_FILE.with_name("calibration_webots.json") if args.webots else
                       CALIBRATION_FILE)

    s = load_settings(None)                       # start from config.py values
    ses = Session(s, sim=args.sim, webots=args.webots, camera=args.camera, headless=args.headless)
    try:
        ses.lock_paper()
        wait_for_go(ses, args.auto)

        # ---------------- 1) straight line
        t_cmd, fw = record(ses, STRAIGHT_UNITS, STRAIGHT_UNITS, STRAIGHT_S, "straight forward")
        record(ses, -STRAIGHT_UNITS, -STRAIGHT_UNITS, STRAIGHT_S, "back")
        moved = np.hypot(fw[:, 1] - fw[0, 1], fw[:, 2] - fw[0, 2])
        reaction = fw[np.argmax(moved > 1.0), 0] - t_cmd if (moved > 1.0).any() else float("nan")
        # steady part: skip the first 0.5 s (motor ramp + camera delay)
        st = fw[fw[:, 0] >= fw[0, 0] + 0.5 + max(reaction, 0)]

        # ---------------- 2) spin in place (both directions, averaged)
        mm_per_unit = s.MM_S_PER_UNIT
        centres, rates = [], []
        for sign in (+1, -1):
            dur = 2 * math.pi * 1.15 / (2 * SPIN_UNITS * 0.3 / s.WHEEL_BASE_MM)   # > 1 turn
            dur = min(dur, 25.0)
            _, sp = record(ses, -sign * SPIN_UNITS, sign * SPIN_UNITS, dur,
                           "spinning " + ("left" if sign > 0 else "right"))
            sp = sp[sp[:, 0] >= sp[0, 0] + 0.5]
            cx, cy, r = fit_circle(sp[:, 1], sp[:, 2])
            # rotation centre in the marker frame, for every sample, averaged
            offs = []
            for _, mx, my, a in sp:
                vx, vy = cx - mx, cy - my
                offs.append((math.cos(a) * vx + math.sin(a) * vy, -math.sin(a) * vx + math.cos(a) * vy))
            centres.append(np.mean(offs, axis=0))
            a_unw = np.unwrap(sp[:, 3])
            rates.append(abs(np.polyfit(sp[:, 0], a_unw, 1)[0]))
            print(f"  spin {'+' if sign > 0 else '-'}: circle radius {r:.1f} mm")
        icr = np.mean(centres, axis=0)

        # ---------------- combine (a few iterations, the values depend on each other)
        pen = icr.copy()
        for _ in range(4):
            # straight run measured at the pen point (the marker point swings when curving)
            ca, sa = np.cos(st[:, 3]), np.sin(st[:, 3])
            px = st[:, 1] + ca * pen[0] - sa * pen[1]
            py = st[:, 2] + sa * pen[0] + ca * pen[1]
            dt = st[-1, 0] - st[0, 0]
            dx, dy = px[-1] - px[0], py[-1] - py[0]
            dist = math.hypot(dx, dy)
            speed = dist / dt
            mm_per_unit = speed / STRAIGHT_UNITS
            ang = np.unwrap(st[:, 3])
            # chord direction of an arc = average of start and end heading
            heading_offset = wrap(math.atan2(dy, dx) - (ang[0] + ang[-1]) / 2)
            curvature = (ang[-1] - ang[0]) / dist          # rad per mm (left = +)
            wheel_base = 2 * SPIN_UNITS * mm_per_unit / np.mean(rates)
            # unequal wheels shift the spin centre sideways by B^2 * curvature / 4;
            # undo it so the offset points to the axle centre (= the pen hole)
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
        if hasattr(ses.world, "T"):
            T = ses.world.T
            a = math.radians(-T.marker_rot_deg)
            px, py = -T.marker_pos[0], -T.marker_pos[1]
            true_off = (math.cos(-a) * px - math.sin(-a) * py, math.sin(-a) * px + math.cos(-a) * py)
            print(f"[sim truth] pen offset ({true_off[0]:.2f}, {true_off[1]:.2f}), heading "
                  f"{T.marker_rot_deg} deg, MM_S_PER_UNIT ~{T.mm_s_per_unit * sum(T.wheel_gain) / 2:.4f}, "
                  f"wheel base {T.wheel_base}")
        print("saved to", args.out)
    finally:
        ses.close()


if __name__ == "__main__":
    main()
