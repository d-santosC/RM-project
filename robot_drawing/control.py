"""
Closed-loop control using the camera pose (no odometry).

SegmentFollower: drives the pen along one straight segment A -> B.
  * if the heading error is big (> ROTATE_START_DEG) it stops and turns in
    place. The pen is in the Thymio's central hole (on the wheel axis), so
    turning in place doesn't draw anything -> sharp letter corners.
  * otherwise it drives forward and steers towards the line:
        theta_ref = segment_angle - atan(K_CROSS * cross_track_error)
        w = K_HEADING * (theta_ref - theta)
    i.e. it corrects both the direction and the sideways offset.

Executor: the state machine for a whole word, with the manual pen swaps:
  WAIT_START -> for every stroke:
      TRAVEL (pen OUT, to a point PRE_DIST before the start) -> APPROACH (drive
      straight in along the first segment, so it arrives already aligned)
      -> ALIGN -> WAIT_PEN_DOWN (user puts pen in, presses)
      -> DRAW -> WAIT_PEN_UP (user takes pen out, presses)
  -> DONE
"""
import math

from common import Pose, clamp, wrap


def predict(pose, v, w, dt):
    """Move the pose forward by dt with the last command (latency compensation)."""
    if pose is None or dt <= 0:
        return pose
    th = pose.theta + w * dt / 2
    return Pose(pose.x + v * dt * math.cos(th), pose.y + v * dt * math.sin(th),
                wrap(pose.theta + w * dt), pose.t + dt)


class SegmentFollower:
    def __init__(self, s):
        self.s = s
        self.rotating = False

    def reset(self):
        self.rotating = False

    def rotate_to(self, pose, target):
        """In-place rotation. Returns (w, done)."""
        s = self.s
        err = wrap(target - pose.theta)
        if abs(err) < math.radians(s.ROTATE_DONE_DEG):
            return 0.0, True
        w = math.copysign(clamp(s.K_ROTATE * abs(err), s.W_MIN, s.W_MAX), err)
        return w, False

    def step(self, pose, a, b, v_ref, slow_at_end=True):
        """Returns (v, w, done)."""
        s = self.s
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = math.hypot(dx, dy)
        if length < 0.5:
            return 0.0, 0.0, True
        ux, uy = dx / length, dy / length
        px, py = pose.x - a[0], pose.y - a[1]
        along = px * ux + py * uy              # progress along the segment
        cross = -px * uy + py * ux             # > 0: pen is left of the line
        remaining = length - along
        if remaining <= 0.4:
            self.rotating = False
            return 0.0, 0.0, True

        phi = math.atan2(uy, ux)
        theta_ref = phi - math.atan(s.K_CROSS * cross)
        err = wrap(theta_ref - pose.theta)

        if self.rotating or abs(err) > math.radians(s.ROTATE_START_DEG):
            self.rotating = True
            w, ok = self.rotate_to(pose, theta_ref)
            if not ok:
                return 0.0, w, False
            self.rotating = False

        v = v_ref
        if slow_at_end:
            v *= clamp(remaining / s.SLOW_DIST, 0.3, 1.0)
        v *= max(math.cos(err), 0.0)
        w = clamp(s.K_HEADING * err, -s.W_MAX, s.W_MAX)
        return v, w, False


def _turn_angle(a, b, c):
    a1 = math.atan2(b[1] - a[1], b[0] - a[0])
    a2 = math.atan2(c[1] - b[1], c[0] - b[0])
    return abs(wrap(a2 - a1))


class Executor:
    def __init__(self, plan, s, on_pen=None, log=print):
        self.plan = plan
        self.s = s
        self.on_pen = on_pen or (lambda down: None)
        self.log = log
        self.f = SegmentFollower(s)
        self.state = "WAIT_START"
        self.i = 0           # stroke index
        self.k = 0           # segment index inside the stroke
        self.tries = 0
        self.travel_from = None
        self.t_state = 0.0
        self.events = []     # (time, text) for the log

    # -------------------------------------------------------- helpers
    @property
    def stroke(self):
        return self.plan[self.i]

    def _go(self, state, now):
        self.state = state
        self.t_state = now
        self.f.reset()
        self.events.append((now, f"{state} stroke={self.i}"))
        if state in ("WAIT_PEN_DOWN", "DONE"):
            self.log(f"[{now:7.1f}s] {state} stroke {self.i + 1}/{len(self.plan)}")

    def message(self):
        n = len(self.plan)
        return {
            "WAIT_START": "Robot on the paper, NO pen. Press SPACE/robot button to start",
            "TRAVEL": f"Moving to stroke {self.i + 1}/{n} (pen OUT)",
            "APPROACH": f"Approaching stroke {self.i + 1}/{n} (pen OUT)",
            "ALIGN": f"Aligning for stroke {self.i + 1}/{n}",
            "WAIT_PEN_DOWN": f"PUT THE PEN IN, then press SPACE  (stroke {self.i + 1}/{n})",
            "DRAW": f"Drawing stroke {self.i + 1}/{n}",
            "WAIT_PEN_UP": "TAKE THE PEN OUT, then press SPACE",
            "DONE": "Done!",
        }[self.state]

    def _first_dir(self):
        """Direction of the start of the stroke (None for a dot)."""
        pts = self.stroke
        j = 1
        while j < len(pts) - 1 and math.dist(pts[0], pts[j]) < 2.0:
            j += 1
        if math.dist(pts[0], pts[j]) < 0.5:
            return None
        return math.atan2(pts[j][1] - pts[0][1], pts[j][0] - pts[0][0])

    def _pre_point(self):
        heading = self._first_dir()
        x, y = self.stroke[0]
        if heading is None:
            return (x, y), None
        d = self.s.PRE_DIST
        return (x - d * math.cos(heading), y - d * math.sin(heading)), heading

    def _next_after_travel(self, pose, now):
        if self._first_dir() is None:
            self._go("ALIGN", now)             # a dot: we are already there
        else:
            self._go("APPROACH", now)

    # -------------------------------------------------------- main step
    def step(self, pose, confirm, now):
        """pose: Pose or None (robot not visible). Returns (v, w)."""
        s = self.s
        st = self.state

        if st == "WAIT_START":
            if confirm and pose is not None:
                self.tries = 0
                self.travel_from = pose.xy()
                self._go("TRAVEL", now)
            return 0.0, 0.0
        if st == "DONE":
            return 0.0, 0.0
        if st == "WAIT_PEN_DOWN":
            if confirm:
                self.on_pen(True)
                self.k = 0
                self._go("DRAW", now)
            return 0.0, 0.0
        if st == "WAIT_PEN_UP":
            if confirm:
                self.on_pen(False)
                self.i += 1
                if self.i >= len(self.plan):
                    self._go("DONE", now)
                else:
                    self.tries = 0
                    self.travel_from = pose.xy() if pose else self.plan[self.i - 1][-1]
                    self._go("TRAVEL", now)
            return 0.0, 0.0

        if pose is None:                     # moving states need the camera
            return 0.0, 0.0

        if st == "TRAVEL":
            # go (pen out) to a point PRE_DIST before the stroke start, on the
            # line of the first segment, so the final approach is straight in
            target, heading = self._pre_point()
            tol = s.POS_TOL * 2 if heading is not None else s.POS_TOL
            if math.dist(pose.xy(), target) <= tol * 0.6:
                self._next_after_travel(pose, now)
                return 0.0, 0.0
            v, w, done = self.f.step(pose, self.travel_from, target, s.V_TRAVEL, True)
            if done:
                if math.dist(pose.xy(), target) <= tol or self.tries >= s.MAX_APPROACH_TRIES:
                    self._next_after_travel(pose, now)
                else:
                    self.tries += 1
                    self.travel_from = pose.xy()
                    self.f.reset()
                return 0.0, 0.0
            return v, w

        if st == "APPROACH":
            target = self.stroke[0]
            pre, _ = self._pre_point()
            v, w, done = self.f.step(pose, pre, target, s.V_DRAW * 0.7, True)
            if done:
                err = math.dist(pose.xy(), target)
                if err <= s.POS_TOL or self.tries >= s.MAX_APPROACH_TRIES:
                    if err > s.POS_TOL:
                        self.log(f"  stroke {self.i + 1}: start error {err:.1f} mm (stopped retrying)")
                    self._go("ALIGN", now)
                else:                 # missed: back off and come in again
                    self.tries += 1
                    self.travel_from = pose.xy()
                    self._go("TRAVEL", now)
                return 0.0, 0.0
            return v, w

        if st == "ALIGN":
            target = self._first_dir()
            if target is None:                 # a dot
                self._go("WAIT_PEN_DOWN", now)
                return 0.0, 0.0
            w, done = self.f.rotate_to(pose, target)
            if done:
                self._go("WAIT_PEN_DOWN", now)
                return 0.0, 0.0
            return 0.0, w

        if st == "DRAW":
            pts = self.stroke
            while True:
                if self.k >= len(pts) - 1:
                    self._go("WAIT_PEN_UP", now)
                    return 0.0, 0.0
                a, b = pts[self.k], pts[self.k + 1]
                last = self.k == len(pts) - 2
                sharp = last or _turn_angle(a, b, pts[self.k + 2]) > math.radians(s.ROTATE_START_DEG)
                v, w, done = self.f.step(pose, a, b, s.V_DRAW, slow_at_end=sharp)
                if not done:
                    return v, w
                self.k += 1
                if sharp:              # stop at corners, next call turns in place
                    self.f.reset()
                    return 0.0, 0.0
                # smooth bend: go straight on to the next segment, no stop

        return 0.0, 0.0
