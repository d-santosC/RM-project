"""
Test the overhead tracking WITHOUT the robot.

Print markers_a4.pdf, tape the 4 corner markers on the table/paper, stick the
robot marker (ID 10) on a piece of cardboard and move it by hand:

    python track_test.py --camera 1        (the Canon; try 0, 1, 2...)
    python track_test.py --sim             (simulated; drive with w/a/s/d, x = stop)

Shows the pen position (x, y in mm) and heading, draws the trail on a
rectified top view of the paper ("scan"). Good checks:
  * put the marker at the 4 corners of an A4 sheet placed on the paper and
    compare the numbers with a ruler  -> homography / scale OK?
  * rotate the marker in place          -> heading follows, position steady?
  * watch the "jitter" value            -> noise of the pose with the marker still

Keys: c = clear trail, r = re-measure the paper, p = save screenshots, q = quit
"""
import argparse
import math
import time
from collections import deque

import cv2
import numpy as np

from common import load_settings
from session import Session, put_text
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--sim", action="store_true")
    g.add_argument("--webots", action="store_true")
    g.add_argument("--camera", help="overhead camera index (or a video file)")
    ap.add_argument("--no-calibration", action="store_true")
    args = ap.parse_args()

    here = Path(__file__).resolve().parent
    cal = here / ("calibration_sim.json" if args.sim else
                  "calibration_webots.json" if args.webots else "calibration.json")
    s = load_settings(None if args.no_calibration else cal)
    ses = Session(s, sim=args.sim, webots=args.webots, camera=args.camera, no_robot=True)
    tr = ses.tracker
    trail, recent = [], deque(maxlen=30)
    t_last, fps = time.monotonic(), 0.0
    try:
        ses.lock_paper()
        while True:
            t_cap, frame = ses.tick()
            markers = tr.detect(frame)
            pose = tr.robot_pose(markers, t_cap)
            now = time.monotonic()
            fps = 0.9 * fps + 0.1 / max(now - t_last, 1e-3)
            t_last = now

            img = tr.draw_overlay(frame, markers=markers, pose=pose)
            lines = [f"corners seen: {sum(i in markers for i in s.CORNER_IDS)}/4   fps {fps:4.1f}"]
            if pose:
                trail.append(pose.xy())
                recent.append(pose.xy())
                jit = np.std(np.array(recent), axis=0).max() if len(recent) > 5 else 0
                lines.append(f"pen x={pose.x:7.1f} mm  y={pose.y:7.1f} mm  "
                             f"heading={math.degrees(pose.theta):6.1f} deg  jitter={jit:4.2f} mm")
            else:
                lines.append("robot marker (ID %d) not visible" % s.ROBOT_ID)
            put_text(img, lines)

            scan, P = tr.rectify(frame, px_per_mm=1.5)
            pts = [(P @ np.array([x, y, 1.0]))[:2] for x, y in trail]
            if len(pts) > 1:
                cv2.polylines(scan, [np.array(pts, np.int32)], False, (0, 0, 255), 2)
            # 50 mm grid to judge the scale
            for gx in np.arange(0, s.PAPER_W + 1, 50):
                a, b = P @ [gx, 0, 1], P @ [gx, s.PAPER_H, 1]
                cv2.line(scan, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (200, 200, 0), 1)
            for gy in np.arange(0, s.PAPER_H + 1, 50):
                a, b = P @ [0, gy, 1], P @ [s.PAPER_W, gy, 1]
                cv2.line(scan, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (200, 200, 0), 1)
            cv2.imshow("top view (50 mm grid)", scan)

            key = ses.show(img)
            if key in (27, ord("q")):
                break
            if key == ord("c"):
                trail.clear()
            if key == ord("p"):
                cv2.imwrite("track_test_camera.png", img)
                cv2.imwrite("track_test_topview.png", scan)
                print("saved track_test_camera.png / track_test_topview.png")
            if key == ord("r"):
                tr._samples = {i: [] for i in s.CORNER_IDS}
                ses.lock_paper()
            if ses.world:           # drive the simulated robot by hand
                wheels = {ord("w"): (80, 80), ord("s"): (-80, -80), ord("a"): (-40, 40),
                          ord("d"): (40, -40), ord("x"): (0, 0)}
                if key in wheels:
                    ses.robot.set_wheels(*wheels[key])
    finally:
        ses.close()


if __name__ == "__main__":
    main()
