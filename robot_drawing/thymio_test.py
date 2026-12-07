"""
Check the PC can talk to the Thymio, before anything else.

    python thymio_test.py

Needs Thymio Suite open (it runs the Thymio Device Manager) and the robot
connected by cable or wireless dongle. The robot will:
  LED green -> turn a little left -> turn a little right -> LED off,
and the script prints the buttons you press for 5 seconds.
LIFT the robot or give it space: the wheels move.
"""
import time

from common import load_settings
from robot import ThymioRobot


def main():
    s = load_settings(None)
    r = ThymioRobot(s)
    try:
        r.set_led(0, 32, 0)
        r.set_wheels(80, -80)
        time.sleep(0.8)
        r.set_wheels(-80, 80)
        time.sleep(0.8)
        r.stop()
        print("Press a Thymio button (5 s)...")
        t0 = time.time()
        while time.time() - t0 < 5:
            if r.button_pressed():
                print("  button pressed")
            time.sleep(0.02)
        print("OK: motors, LEDs and buttons work.")
    finally:
        r.close()


if __name__ == "__main__":
    main()
