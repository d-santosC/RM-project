import argparse
import time

from common import load_settings
from robot import ThymioRobot

'''
Confirma que o computador fala com o Thymio: luz verde, 
roda para um lado, para o outro, e mostra os botões que 
carregas durante 5 s.
'''
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--thymio", help="name (or start of the id) of our Thymio, when several are on")
    args = ap.parse_args()
    s = load_settings(None)
    if args.thymio:
        s.THYMIO_NAME = args.thymio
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
