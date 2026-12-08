import argparse
import math
import time
from collections import deque

import cv2
import numpy as np

from common import CALIBRATION_FILE, load_settings
from session import Session, put_text

'''
Testa a câmara sem o robô. Mexes o marcador à mão e vês a posição 
em mm, o ângulo, o tremer (jitter) e o rasto numa vista de cima 
com uma grelha de 5 em 5 cm.
'''
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", required=True, help="overhead camera index (or a video file)")
    ap.add_argument("--no-calibration", action="store_true")
    args = ap.parse_args()

    s = load_settings(None if args.no_calibration else CALIBRATION_FILE)
    ses = Session(s, camera=args.camera, no_robot=True)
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
    finally:
        ses.close()


if __name__ == "__main__":
    main()
