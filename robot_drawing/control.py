import math

from common import Pose, clamp, wrap

# predict the next pose using a differential-drive motion model
def predict(pose, v, w, dt):
    if pose is None or dt <= 0:
        return pose
    th = pose.theta + w * dt / 2
    return Pose(pose.x + v * dt * math.cos(th), pose.y + v * dt * math.sin(th),
                wrap(pose.theta + w * dt), pose.t + dt)


# follow straight line segments with forward and angular motion
class SegmentFollower:
    def __init__(self, s):
        self.s = s
        self.rotating = False

    # clear pure-rotation mode
    def reset(self):
        self.rotating = False

    # rotate in place toward the target angle
    def rotate_to(self, pose, target):
        s = self.s
        err = wrap(target - pose.theta)
        if abs(err) < math.radians(s.ROTATE_DONE_DEG):
            return 0.0, True
        w = math.copysign(clamp(s.K_ROTATE * abs(err), s.W_MIN, s.W_MAX), err)
        return w, False

    # follow segment [a, b] and return forward speed, angular speed, and completion
    def step(self, pose, a, b, v_ref, slow_at_end=True):
        s = self.s
        dx, dy = b[0] - a[0], b[1] - a[1]
        length = math.hypot(dx, dy)
        # short segments are already complete
        if length < 0.5:
            return 0.0, 0.0, True
        ux, uy = dx / length, dy / length
        # find progress along the segment and lateral cross-track error
        px, py = pose.x - a[0], pose.y - a[1]
        along = px * ux + py * uy
        cross = -px * uy + py * ux
        remaining = length - along
        # stop near the end of the segment
        if remaining <= 0.4:
            self.rotating = False
            return 0.0, 0.0, True

        # point toward the segment while correcting lateral error
        phi = math.atan2(uy, ux)
        theta_ref = phi - math.atan(s.K_CROSS * cross)
        err = wrap(theta_ref - pose.theta)

        # rotate in place until the heading error is small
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


# measure the angle change at point b
def _turn_angle(a, b, c):
    a1 = math.atan2(b[1] - a[1], b[0] - a[0])
    a2 = math.atan2(c[1] - b[1], c[0] - b[0])
    return abs(wrap(a2 - a1))


# move the robot through strokes and manage pen-placement waits
class Executor:
    def __init__(self, plan, s, log=print):
        self.plan = plan
        self.s = s
        self.log = log
        self.f = SegmentFollower(s)
        self.state = "WAIT_START"
        self.i = 0
        self.k = 0
        self.tries = 0
        self.travel_from = None

    # return the currently selected stroke
    @property
    def stroke(self):
        return self.plan[self.i]

    # change state and reset segment-following mode
    def _go(self, state, now):
        self.state = state
        self.f.reset()
        if state in ("WAIT_PEN_DOWN", "DONE"):
            self.log(f"[{now:7.1f}s] {state} stroke {self.i + 1}/{len(self.plan)}")

    # return the instruction for the current state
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

    # find the stroke's initial direction
    def _first_dir(self):
        pts = self.stroke
        j = 1
        while j < len(pts) - 1 and math.dist(pts[0], pts[j]) < 2.0:
            j += 1
        if math.dist(pts[0], pts[j]) < 0.5:
            return None
        return math.atan2(pts[j][1] - pts[0][1], pts[j][0] - pts[0][0])

    # return a point before the stroke start
    def _pre_point(self):
        heading = self._first_dir()
        x, y = self.stroke[0]
        if heading is None:
            return (x, y), None
        d = self.s.PRE_DIST
        return (x - d * math.cos(heading), y - d * math.sin(heading)), heading

    # choose approach or alignment after travel
    def _next_after_travel(self, now):
        if self._first_dir() is None:
            self._go("ALIGN", now)
        else:
            self._go("APPROACH", now)

    # advance the drawing state machine and return the required motion
    def step(self, pose, confirm, now):
        s = self.s
        st = self.state

        # wait for the initial confirmation
        if st == "WAIT_START":
            if confirm and pose is not None:
                self.tries = 0
                self.travel_from = pose.xy()
                self._go("TRAVEL", now)
            return 0.0, 0.0
        if st == "DONE":
            return 0.0, 0.0
        # wait for the operator to change the pen position
        if st == "WAIT_PEN_DOWN":
            if confirm:
                self.k = 0
                self._go("DRAW", now)
            return 0.0, 0.0
        if st == "WAIT_PEN_UP":
            if confirm:
                self.i += 1
                if self.i >= len(self.plan):
                    self._go("DONE", now)
                else:
                    self.tries = 0
                    self.travel_from = pose.xy() if pose else self.plan[self.i - 1][-1]
                    self._go("TRAVEL", now)
            return 0.0, 0.0

        if pose is None:
            return 0.0, 0.0

        # travel to the approach point with the pen out
        if st == "TRAVEL":
            target, heading = self._pre_point()
            tol = s.POS_TOL * 2 if heading is not None else s.POS_TOL
            if math.dist(pose.xy(), target) <= tol * 0.6:
                self._next_after_travel(now)
                return 0.0, 0.0
            v, w, done = self.f.step(pose, self.travel_from, target, s.V_TRAVEL, True)
            if done:
                if math.dist(pose.xy(), target) <= tol or self.tries >= s.MAX_APPROACH_TRIES:
                    self._next_after_travel(now)
                else:
                    self.tries += 1
                    self.travel_from = pose.xy()
                    self.f.reset()
                return 0.0, 0.0
            return v, w

        # approach the stroke start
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
                else:
                    self.tries += 1
                    self.travel_from = pose.xy()
                    self._go("TRAVEL", now)
                return 0.0, 0.0
            return v, w

        # align with the stroke's initial direction
        if st == "ALIGN":
            target = self._first_dir()
            if target is None:
                self._go("WAIT_PEN_DOWN", now)
                return 0.0, 0.0
            w, done = self.f.rotate_to(pose, target)
            if done:
                self._go("WAIT_PEN_DOWN", now)
                return 0.0, 0.0
            return 0.0, w

        # follow each stroke segment and stop at sharp turns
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
                if sharp:
                    self.f.reset()
                    return 0.0, 0.0

        return 0.0, 0.0
