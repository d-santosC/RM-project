"""Setup shared by run.py, calibrate.py and track_test.py: camera, robot, paper."""
import os
import time

# MSMF (a Windows camera backend) can take ~20 s to open without this
os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

from robot import RobotBase, ThymioRobot  # noqa: E402
from tracker import Tracker  # noqa: E402


class DryRunRobot(RobotBase):
    """No robot: commands are only shown on screen."""
    def __init__(self, s):
        super().__init__(s)
        self.wheels = (0, 0)

    def set_wheels(self, left, right):
        self.wheels = (left, right)


BACKENDS = {"dshow": getattr(cv2, "CAP_DSHOW", 700), "msmf": getattr(cv2, "CAP_MSMF", 1400),
            "any": cv2.CAP_ANY}


def _backends():
    if os.name == "nt":
        return [("DSHOW", BACKENDS["dshow"]), ("MSMF", BACKENDS["msmf"])]
    return [("ANY", cv2.CAP_ANY)]


def camera_names():
    """Camera names in DirectShow order (= the index used by --camera N).
    Windows only, needs  pip install pygrabber ; [] if not available."""
    if os.name != "nt":
        return []
    try:
        from pygrabber.dshow_graph import FilterGraph
        return list(FilterGraph().get_input_devices())
    except Exception:
        return []


def parse_camera(spec):
    """'1' -> DSHOW camera 1 | 'msmf:1' -> MSMF camera 1 | 'EOS' -> the DSHOW camera
    whose name contains 'EOS' | a file that exists -> replay that video.
    NOTE: DSHOW and MSMF number the cameras DIFFERENTLY, so the backend is never
    switched automatically (it could silently open another camera)."""
    spec = str(spec)
    if os.path.exists(spec):
        return "file", None, spec
    default = "dshow" if os.name == "nt" else "any"
    if ":" in spec and spec.split(":", 1)[0].lower() in BACKENDS:
        be, idx = spec.split(":", 1)
        return be.lower(), int(idx), None
    if spec.isdigit():
        return default, int(spec), None
    names = camera_names()
    for i, n in enumerate(names):
        if spec.lower() in n.lower():
            return default, i, n
    raise SystemExit(f"No camera named '{spec}'. Cameras: {names or 'unknown (pip install pygrabber)'}")


def frame_is_black(frame):
    return frame is None or (frame.mean() < 8 and frame.std() < 6)


def _read_until_picture(cap, wait_s, verbose=False):
    frame, t0, said = None, time.monotonic(), 0
    while time.monotonic() - t0 < wait_s:      # virtual cameras can take seconds to start
        ok, f = cap.read()
        if ok:
            frame = f
            if not frame_is_black(f):
                return True, f
        waited = time.monotonic() - t0
        if verbose and waited - said >= 5:
            said = int(waited)
            print(f"  ... still waiting for a picture ({said} s of {wait_s:.0f} s)")
        time.sleep(0.03)
    return False, frame


def probe_camera(index, backend, wait_s=10.0, want=(1280, 720), verbose=False):
    """Open a camera ONCE, without touching its settings, and wait for a real
    picture. Only if the default is small (e.g. 640x480 webcams) try `want`,
    and go back if that makes it black. Virtual cameras (EOS Webcam Utility)
    can go black when the size is changed or the device is reopened quickly.
    Returns (cap, frame) or (None, last_frame)."""
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        return None, None
    ok, frame = _read_until_picture(cap, wait_s, verbose)
    if not ok:
        cap.release()
        return None, frame
    h, w = frame.shape[:2]
    if want and w < want[0]:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, want[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, want[1])
        ok2, f2 = _read_until_picture(cap, 3.0)
        if ok2:
            frame = f2
        else:                                   # bigger size not supported: undo
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            ok3, f3 = _read_until_picture(cap, 3.0)
            if not ok3:
                cap.release()
                return None, f3
            frame = f3
    return cap, frame


class Camera:
    def __init__(self, spec, wait_s=45.0, tries=2):
        """spec: camera number, 'msmf:N', part of the camera's name, or a video file."""
        kind, index, name = parse_camera(spec)
        self.is_file = kind == "file"
        if self.is_file:
            self.cap = cv2.VideoCapture(name)
            if not self.cap.isOpened():
                raise SystemExit(f"Could not open video {name}")
            return
        if name is None:
            names = camera_names()
            name = names[index] if kind == "dshow" and index < len(names) else ""
        label = f"camera {index} via {kind.upper()}" + (f' "{name}"' if name else "")
        self.cap, frame = None, None
        for attempt in range(1, tries + 1):
            print(f"Opening {label} (attempt {attempt}/{tries}, waiting up to {wait_s:.0f} s)...")
            self.cap, frame = probe_camera(index, BACKENDS[kind], wait_s=wait_s, verbose=True)
            if self.cap is not None:
                break
            time.sleep(2.0)                      # let the driver settle before reopening
        if self.cap is None:
            what = "does not open" if frame is None else "opens but sends only BLACK frames"
            raise SystemExit(
                f"{label} {what}.\n"
                "  - Canon: the Canon program (EOS Webcam Utility) must be OPEN and showing the live picture.\n"
                "    Close EOS Utility. Then test in the Windows Camera app.\n"
                "  - Run  python list_cameras.py  to see every camera with its name.\n"
                "  - See GUIA_MONTAGEM_FISICA.md, 'Problemas'.")
        h, w = frame.shape[:2]
        print(f"Using {label}: {w}x{h}")
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)     # less latency, if supported

    def read(self):
        ok, frame = self.cap.read()
        if not ok:
            raise SystemExit("End of video" if self.is_file else "Camera stopped sending frames")
        if self.is_file:
            time.sleep(1 / 30)        # play the file at ~real speed
        return time.monotonic(), frame

    def release(self):
        self.cap.release()


class Session:
    """Everything that differs between simulated and real runs, behind one API:
         tick()  -> (t_capture, frame)      now()   show(img) -> key"""

    def __init__(self, s, sim=False, camera=None, no_robot=False, headless=False,
                 video_path=None, video_every=3, webots=False):
        self.s = s
        self.world = None
        self.cam = None
        self.headless = headless
        self.mirror = False          # set if the camera sends a mirrored picture
        self.video_path = video_path
        self.video_every = video_every
        self._video = None
        self._n = 0
        if sim:
            from sim import SimRobot, SimWorld
            self.world = SimWorld(s)
            self.robot = SimRobot(s, self.world)
        elif webots:
            from webots_world import WebotsRobot, WebotsWorld
            self.world = WebotsWorld(s)
            self.robot = WebotsRobot(s, self.world)
        else:
            self.cam = Camera(camera, wait_s=getattr(s, "CAMERA_WAIT_S", 45.0))
            self.robot = DryRunRobot(s) if no_robot else ThymioRobot(s)
        self.tracker = Tracker(s)

    def tick(self):
        if self.world:
            self.world.step()
            return self.world.latest_frame()
        t, frame = self.cam.read()
        if self.mirror:
            frame = cv2.flip(frame, 1)
        return t, frame

    def now(self):
        return self.world.t if self.world else time.monotonic()

    def latency(self, t_cap):
        return self.now() - t_cap if self.world else self.s.CAMERA_LATENCY_S

    def show(self, img, wait=1):
        self._n += 1
        if self.video_path and self.video_every and self._n % self.video_every == 0:
            if self._video is None:
                h, w = img.shape[:2]
                fps = 30.0 / self.video_every if self.world else 10.0
                self._video = cv2.VideoWriter(str(self.video_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                              fps, (w, h))
            self._video.write(img)
        if self.headless:
            return 255
        cv2.imshow("M3", img)
        return cv2.waitKey(wait) & 0xFF

    def lock_paper(self, timeout=60):
        """Watch the 4 corner markers for a while, then fix the homography.
        With a window open it waits as long as needed (adjust the camera while
        watching the picture); headless it gives up after `timeout` s."""
        print("Looking for the 4 corner markers (keep them uncovered)...")
        tr, s = self.tracker, self.s
        t0 = time.monotonic()
        frame, hinted, mirror_checked = None, False, False
        while not tr.paper_ready():
            _, frame = self.tick()
            markers = tr.detect(frame)
            # a mirrored camera (common in webcam software) hides every marker
            if not self.world and not mirror_checked and not markers:
                flipped = tr.detect(cv2.flip(frame, 1))
                if flipped:
                    self.mirror = True
                    print("The camera picture is MIRRORED: flipping it back automatically "
                          "(or turn mirroring off in EOS Webcam Utility).")
                    frame = cv2.flip(frame, 1)
                    markers = flipped
                mirror_checked = time.monotonic() - t0 > 3      # keep checking for 3 s
            n = tr.add_paper_sample(markers)
            seen = sorted(markers)
            dbg = tr.draw_overlay(frame, markers=markers)
            put_text(dbg, [f"Paper calibration: {n}/4 corner markers visible (need IDs {list(s.CORNER_IDS)})",
                           f"IDs seen now: {seen if seen else 'none'}" + ("   [mirror fixed]" if self.mirror else ""),
                           "Adjust camera/markers until 4/4.  q = quit"])
            if self.show(dbg) in (27, ord("q")):
                raise SystemExit("Cancelled")
            waited = time.monotonic() - t0
            if not self.world and waited > 10 and not hinted:
                hinted = True
                cv2.imwrite("camera_debug.png", frame)
                print(f"Still looking: IDs seen {seen if seen else 'none'}. Saved camera_debug.png "
                      "(what the camera sees). Tips: all 4 markers inside the picture, in focus, "
                      "no glare, white border around each one, printed at 100%.")
            if not self.world and self.headless and waited > timeout:
                raise SystemExit("Corner markers not found (see camera_debug.png).")
        tr.lock_paper(frame.shape)
        print("Paper locked. Point under the camera =", np.round(tr.nadir, 1), "mm")
        return frame

    def close(self):
        try:
            self.robot.close()
        finally:
            if self._video is not None:
                self._video.release()
            if self.cam:
                self.cam.release()
            if not self.headless:
                cv2.destroyAllWindows()
            if hasattr(self.world, "finish"):
                self.world.finish()


def put_text(img, lines, y0=28):
    """White text on a dark banner (readable over any background)."""
    h = 26 * len(lines) + 10
    top = max(0, y0 - 22)
    band = img[top:top + h]
    band[:] = (band * 0.35).astype(band.dtype)
    for i, line in enumerate(lines):
        cv2.putText(img, line, (12, y0 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (255, 255, 255), 1, cv2.LINE_AA)
