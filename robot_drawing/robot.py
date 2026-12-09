import time

from common import clamp


class RobotBase:
    # provide the shared robot interface and motion unit conversion
    def __init__(self, s):
        self.s = s
        self.last_cmd = (0.0, 0.0)

    '''
    Tansforma v e w em números para as rodas. 
    Roda esquerda = v - w x metade da distância entre rodas; 
    roda direita = v + w x metade. 
    Se um número passar de 300, diminui os dois na mesma proporção, 
    para a curva ficar com a mesma forma (só mais lenta).
    '''
    # convert linear and angular velocity to left and right wheel units
    def wheel_units(self, v, w):
        s = self.s
        half = w * s.WHEEL_BASE_MM / 2.0
        left = (v - half) / s.MM_S_PER_UNIT
        right = (v + half) / s.MM_S_PER_UNIT
        m = max(abs(left), abs(right), 1e-9)
        # scale both wheels when a command exceeds the maximum unit range
        if m > s.MAX_UNITS:
            left, right = left * s.MAX_UNITS / m, right * s.MAX_UNITS / m
        return int(round(left)), int(round(right))

    '''
    Guarda a ordem (o predict e a marcha atrás de quando se 
    perde precisam dela) e manda-a às rodas.
    '''
    # store and send a linear and angular velocity command
    def set_velocity(self, v, w):
        self.last_cmd = (v, w)
        self.set_wheels(*self.wheel_units(v, w))

    '''
    Rodas a 0.
    '''
    # stop both wheels
    def stop(self):
        self.last_cmd = (0.0, 0.0)
        self.set_wheels(0, 0)

    # hardware-specific implementations send wheel speeds to the robot
    def set_wheels(self, left, right):
        raise NotImplementedError

    def set_led(self, r, g, b):
        pass

    def button_pressed(self):
        return False

    def close(self):
        self.stop()


class ThymioRobot(RobotBase):
    # control a physical Thymio through the device manager
    BUTTONS = ("button.center", "button.forward", "button.backward",
               "button.left", "button.right")


    '''
    Liga-se ao Thymio pelo tdmclient (Thymio Device Manager client). 
    Precisa do Thymio Suite aberto. Espera até 15 s pelo robô e 
    "tranca-o" para mais ninguém lhe mandar ordens.
    '''
    # connect to the Thymio and prepare button and motor control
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
        self.node = self._choose_node(getattr(s, "THYMIO_NAME", "") or "", timeout, hint)
        try:
            aw(self.node.lock())
        except Exception as e:
            raise SystemExit(f"Cannot lock Thymio {self._label(self.node)}: {e}.\n"
                             "Another program or PC is probably using it (close Aseba "
                             "Studio/VPL, or pick another robot with --thymio).") from None
        print(f"Using Thymio {self._label(self.node)}")
        self._sent = None
        self._t_sent = 0.0
        self._interval = 0.1
        aw(self.node.wait_for_variables(set(self.BUTTONS)))
        self._was_pressed = False
        print("Thymio connected.")

    # robot name, short id and status, e.g. "thymio-II" (id 1a2b3c4d, available)
    def _label(self, node):
        c = self.client
        status = {c.NODE_STATUS_AVAILABLE: "available", c.NODE_STATUS_BUSY: "busy",
                  c.NODE_STATUS_READY: "ready", c.NODE_STATUS_CONNECTED: "connected",
                  c.NODE_STATUS_DISCONNECTED: "disconnected"}.get(node.status, "unknown")
        return f'"{node.props.get("name", "")}" (id {node.id_str[:8]}, {status})'

    # pick OUR robot. With several Thymios on and in range (e.g. a classroom where
    # every wireless dongle sees every robot), the first one listed may be another
    # group's, already locked by them. Match by name or id; never guess between many.
    def _choose_node(self, wanted, timeout, hint):
        aw, c = self._aw, self.client
        if aw(c.wait_for_node(timeout=timeout)) is None:
            raise SystemExit(f"No Thymio found after {timeout} s.\n{hint}")
        aw(c.sleep(2.0))                       # give the other robots time to appear
        nodes = list(c.nodes)
        listing = "\n".join("  " + self._label(n) for n in nodes)
        if wanted:
            w = wanted.lower()
            match = [n for n in nodes if n.props.get("name", "").lower() == w
                     or n.id_str.replace("-", "").lower().startswith(w.replace("-", ""))]
            if len(match) == 1:
                return match[0]
            why = "No" if not match else "More than one"
            raise SystemExit(f'{why} Thymio matches "{wanted}". Thymios seen:\n{listing}\n'
                             "Use the robot's name (as shown in Thymio Suite) or the start of its id.")
        free = [n for n in nodes if n.status != c.NODE_STATUS_BUSY]
        if len(free) == 1:
            return free[0]
        if not free:
            raise SystemExit(f"Every Thymio seen is busy (used by another program/PC):\n{listing}")
        raise SystemExit(f"{len(free)} Thymios are available, so the robot to use must be chosen:\n"
                         f"{listing}\nRun again with  --thymio NAME  (or set THYMIO_NAME in config.py).")


    '''
    Manda as velocidades, mas sem encher o rádio: não manda se
    for igual à anterior, se a mudança for minúscula (2 unidades)
    ou se passou menos de 0,1 s desde a última.
    Uma ordem de parar passa sempre.
    '''
    # clamp and send wheel speeds, avoiding repeated or too-frequent updates
    def set_wheels(self, left, right):
        left = int(clamp(left, -500, 500))
        right = int(clamp(right, -500, 500))
        now = time.monotonic()
        stop = left == 0 and right == 0
        if self._sent is not None:
            # unchanged targets do not need another device-manager update
            if (left, right) == self._sent:
                self.client.process_waiting_messages()
                return
            # ignore small moving changes and respect the minimum update interval
            small = max(abs(left - self._sent[0]), abs(right - self._sent[1])) <= 2
            if (small and not stop) or (now - self._t_sent < self._interval and not stop):
                self.client.process_waiting_messages()
                return
        # send motor targets and remember this command for the next update
        self.node.send_set_variables({"motor.left.target": [left], "motor.right.target": [right]})
        self._sent, self._t_sent = (left, right), now
        self.client.process_waiting_messages()

    '''
    Muda a cor do LED de cima.
    '''
    # set the top RGB led color
    def set_led(self, r, g, b):
        self.node.send_set_variables({"leds.top": [int(r), int(g), int(b)]})

    '''
    Diz "sim" uma única vez quando carregas num botão 
    (não fica a dizer sim enquanto o dedo está lá).
    '''
    # return true only when a button changes from released to pressed
    def button_pressed(self):
        self.client.process_waiting_messages()
        try:
            down = any(self.node[b] for b in self.BUTTONS)
        except KeyError:
            return False
        fired = down and not self._was_pressed
        self._was_pressed = down
        return fired

    '''
    Para os motores, apaga a luz e destranca o robô.
    '''
    # stop motors, turn off leds, and release the Thymio connection
    def close(self):
        try:
            self._aw(self.node.set_variables({"motor.left.target": [0], "motor.right.target": [0]}))
            self.set_led(0, 0, 0)
            self._aw(self.node.unlock())
        except Exception:
            pass
