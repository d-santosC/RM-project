"""
Robot back-ends with the same interface, so run.py doesn't care if the
Thymio is real or simulated:

    set_velocity(v_mm_s, w_rad_s)   set_wheels(left, right)   stop()
    set_led(r, g, b)                button_pressed() -> bool  close()

ThymioRobot talks to the real robot with tdmclient (needs Thymio Suite open,
which runs the Thymio Device Manager):   pip install tdmclient
"""
from common import clamp


class RobotBase:
    def __init__(self, s):
        self.s = s
        self.last_cmd = (0.0, 0.0)

    def wheel_units(self, v, w):
        s = self.s
        half = w * s.WHEEL_BASE_MM / 2.0
        left = (v - half) / s.MM_S_PER_UNIT
        right = (v + half) / s.MM_S_PER_UNIT
        # keep the turn/speed ratio if one wheel saturates
        m = max(abs(left), abs(right), 1e-9)
        if m > s.MAX_UNITS:
            left, right = left * s.MAX_UNITS / m, right * s.MAX_UNITS / m
        return int(round(left)), int(round(right))

    def set_velocity(self, v, w):
        self.last_cmd = (v, w)
        self.set_wheels(*self.wheel_units(v, w))

    def stop(self):
        self.last_cmd = (0.0, 0.0)
        self.set_wheels(0, 0)

    # to implement
    def set_wheels(self, left, right):
        raise NotImplementedError

    def set_led(self, r, g, b):
        pass

    def button_pressed(self):
        return False

    def close(self):
        self.stop()


class ThymioRobot(RobotBase):
    BUTTONS = ("button.center", "button.forward", "button.backward",
               "button.left", "button.right")

    def __init__(self, s, timeout=15):
        super().__init__(s)
        try:
            from tdmclient import ClientAsync, aw
        except ImportError as e:
            raise SystemExit("tdmclient missing: pip install tdmclient") from e
        self._aw = aw
        hint = ("Open Thymio Suite (it runs the Thymio Device Manager), connect the robot "
                "(cable or dongle) and close Aseba Studio/VPL. To test without the robot "
                "use --no-robot.")
        try:
            self.client = ClientAsync()
        except (ConnectionError, OSError) as e:
            raise SystemExit(f"Cannot reach the Thymio Device Manager ({e}).\n{hint}") from None
        print("Waiting for the Thymio (is Thymio Suite open and the robot on?)...")
        self.node = aw(self.client.wait_for_node(timeout=timeout))
        if self.node is None:
            raise SystemExit(f"No Thymio found after {timeout} s.\n{hint}")
        aw(self.node.lock())
        # Do not flood the link (the wireless dongle is slow): without this the
        # commands pile up in a queue and the robot runs seconds-old orders.
        import time as _time
        self._time = _time
        self._sent = None                 # last (left, right) actually sent
        self._t_sent = 0.0
        self._interval = getattr(s, "ROBOT_CMD_INTERVAL_S", 0.1)   # max ~10 commands/s
        aw(self.node.wait_for_variables(set(self.BUTTONS)))
        self._was_pressed = False
        print("Thymio connected.")

    def set_wheels(self, left, right):
        left = int(clamp(left, -500, 500))
        right = int(clamp(right, -500, 500))
        now = self._time.monotonic()
        stop = left == 0 and right == 0
        if self._sent is not None:
            if (left, right) == self._sent:
                self.client.process_waiting_messages()
                return                      # same order as before: nothing to send
            small = max(abs(left - self._sent[0]), abs(right - self._sent[1])) <= 2
            if (small and not stop) or (now - self._t_sent < self._interval and not stop):
                self.client.process_waiting_messages()
                return                      # too soon / tiny change: wait (stops always go)
        # send without waiting for the reply (a round-trip every frame adds delay)
        self.node.send_set_variables({"motor.left.target": [left], "motor.right.target": [right]})
        self._sent, self._t_sent = (left, right), now
        self.client.process_waiting_messages()

    def set_led(self, r, g, b):
        self.node.send_set_variables({"leds.top": [int(r), int(g), int(b)]})

    def button_pressed(self):
        """True once per press (rising edge) of any of the 5 top buttons."""
        self.client.process_waiting_messages()
        try:
            down = any(self.node[b] for b in self.BUTTONS)
        except KeyError:
            return False
        fired = down and not self._was_pressed
        self._was_pressed = down
        return fired

    def close(self):
        try:
            self._aw(self.node.set_variables({"motor.left.target": [0], "motor.right.target": [0]}))
            self.set_led(0, 0, 0)
            self._aw(self.node.unlock())
        except Exception:
            pass
