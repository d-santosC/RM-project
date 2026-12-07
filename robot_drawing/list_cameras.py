"""
List the cameras: number, NAME, and whether each one gives a picture.

    python list_cameras.py           # all cameras
    python list_cameras.py 1         # only camera 1

Windows has two camera systems that number the cameras DIFFERENTLY:
DSHOW (DirectShow, the default of this project) and MSMF. "--camera 1" means
DSHOW camera 1; "--camera msmf:1" would be MSMF camera 1 (maybe another one!).
You can also choose by name: --camera EOS
Names need:  pip install pygrabber
Each camera that gives a picture opens a preview: any key = next.
"""
import os
import sys

import cv2

from session import BACKENDS, camera_names, probe_camera


def preview(cap, title):
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        cv2.putText(frame, title + "   any key = next", (20, 40),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("list_cameras", frame)
        if cv2.waitKey(1) != -1:
            break


def check(index, backend_name, label):
    cap, frame = probe_camera(index, BACKENDS[backend_name], wait_s=6.0)
    if cap is None:
        return ["opens but BLACK" if frame is not None else "does not open"]
    h, w = frame.shape[:2]
    preview(cap, f"{label} -> {w}x{h}")
    cap.release()
    return [f"OK picture {w}x{h}"]


def main():
    only = [int(a) for a in sys.argv[1:]]
    names = camera_names()
    if os.name == "nt" and not names:
        print("(install pygrabber to see the camera names:  pip install pygrabber)")
    systems = ["dshow", "msmf"] if os.name == "nt" else ["any"]
    any_picture = False
    for be in systems:
        print(f"\n=== {be.upper()}" + ("   (use: --camera N)" if be == "dshow" else
                                       f"   (use: --camera {be}:N, numbering may differ!)"))
        for i in (only or range(6)):
            name = names[i] if be == "dshow" and i < len(names) else ""
            label = f"{be.upper()} {i}" + (f' "{name}"' if name else "")
            res = check(i, be, label)
            if all("does not open" in r for r in res):
                continue
            any_picture |= any("OK" in r for r in res)
            print(f"  camera {i}" + (f'  "{name}"' if name else ""))
            for r in res:
                print("     " + r)
    cv2.destroyAllWindows()
    if not any_picture:
        print("\nNo camera gives a picture. Is another program using them?")
    print("\nCanon black? Close EOS Utility AND its launcher (tray icon near the clock -> Exit), "
          "camera in movie mode, then test in the Windows Camera app first.")


if __name__ == "__main__":
    main()
