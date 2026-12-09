import argparse
import csv
import json
from pathlib import Path

import cv2

import evaluate
import planner
from common import load_settings
from control import Executor, predict
from session import DryRunRobot, Session, put_text

HERE = Path(__file__).resolve().parent
LED = {"WAIT_START": (0, 0, 32), "TRAVEL": (0, 0, 32), "APPROACH": (0, 0, 32), "ALIGN": (0, 0, 32),
       "WAIT_PEN_DOWN": (0, 32, 0), "DRAW": (32, 32, 0), "WAIT_PEN_UP": (32, 0, 0),
       "DONE": (0, 32, 32)}

'''
Abre a câmara do computador com uma caixa verde. 
Pões a palavra na caixa e carregas no ESPAÇO.
'''
# open the word camera and capture a centered word image
def capture_word(spec, box_w=500, box_h=150):
    from session import Camera
    cam = Camera(spec)
    roi = None
    try:
        while True:
            _, frame = cam.read()
            h, w = frame.shape[:2]
            # center the capture box in the mirrored preview
            x1, y1 = (w - box_w) // 2, (h - box_h) // 2
            show = cv2.flip(frame, 1)
            cv2.rectangle(show, (x1, y1), (x1 + box_w, y1 + box_h), (0, 255, 0), 2)
            cv2.putText(show, "Word in the box. SPACE = capture, q = quit", (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow("Word camera", show)
            k = cv2.waitKey(1) & 0xFF
            # copy only the selected region so later vectorization uses a clean image
            if k == ord(" "):
                roi = frame[y1:y1 + box_h, x1:x1 + box_w].copy()
                break
            if k in (27, ord("q")):
                break
    finally:
        cam.release()
        cv2.destroyWindow("Word camera")
    return roi

'''
Arranja os traços: de um paths.json, de uma palavra escrita 
pelo computador, de uma foto ou da câmara. 
Se pedires --ocr-model, também escreve o que o M1 leu.
'''
# load a saved path, text, image, or camera-captured word as drawing strokes
def get_strokes(args, out):
    if args.paths:
        return planner.load_paths_json(args.paths)
    if args.text:
        img = planner.text_image(args.text)
    elif args.image:
        img = cv2.imread(args.image)
        if img is None:
            raise SystemExit(f"Could not read {args.image}")
    else:
        img = capture_word(args.word_camera)
        if img is None:
            raise SystemExit("Nothing captured")
    cv2.imwrite(str(out / "word_input.png"), img)
    strokes = planner.strokes_from_image(img, out / "vectorize")
    if not strokes:
        raise SystemExit("No strokes found in the image")
    return strokes

'''
Lê as opções da linha de comandos.
'''
# read command-line options for the input and camera setup
def parse_args():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--paths")
    src.add_argument("--image")
    src.add_argument("--word-camera", help="camera that reads the word (number or name, see list_cameras.py)")
    src.add_argument("--text")
    ap.add_argument("--camera", required=True, help="index of the OVERHEAD camera (or a video file to replay)")
    ap.add_argument("--no-robot", action="store_true", help="real camera, no Thymio")
    ap.add_argument("--thymio", help="name (or start of the id) of our Thymio, when several are on")
    ap.add_argument("--headless", action="store_true", help="no windows")
    ap.add_argument("--no-calibration", action="store_true", help="ignore calibration.json")
    ap.add_argument("--out", default="output_m3")
    ap.add_argument("--video-every", type=int, default=3, help="save every Nth frame to run.mp4, 0 = off")
    return ap.parse_args()

'''
Faz tudo por ordem:
1. lê a calibração e abre a câmara e o robô primeiro 
(se falharem, falham logo, antes de escreveres a palavra);
2. arranja os traços;
3. fixa o papel;
4. vê onde o robô está e faz o plano a partir daí (grava plan.json);
5. o ciclo: foto > pose > previsão > Executor.step > rodas. 
Teclas: ESPAÇO confirma, p pausa, q sai. 
A luz do robô muda de cor com a etapa 
(azul a viajar, verde à espera da caneta, amarelo a 
desenhar, vermelho para tirar a caneta);
6. se o robô se perder (mais de 5 fotos sem o ver): 
para, e durante 0,5 s faz marcha atrás do último movimento 
para voltar a aparecer. Se se perder 3 vezes no mesmo traço, 
pausa e pede ajuda;
7. no fim pede uma foto sem o robô, grava log.csv e chama a avaliação.
'''
# run calibration, stroke planning, robot control, and result evaluation
def main():
    # load settings and prepare the output folder
    args = parse_args()
    s = load_settings(None if args.no_calibration else HERE / "calibration.json")
    if args.thymio:
        s.THYMIO_NAME = args.thymio
    print("calibration:", s._calibration_loaded or "none (config.py values)")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ses = Session(s, camera=args.camera, no_robot=args.no_robot,
                  headless=args.headless, video_path=out / "run.mp4", video_every=args.video_every)
    try:
        # obtain the stroke list from paths, text, an image, or the camera
        strokes = get_strokes(args, out)
    except BaseException:
        ses.close()
        raise
    tracker, robot = ses.tracker, ses.robot
    rows = []
    try:
        # calibrate the paper before using any paper-coordinate values
        ses.lock_paper()

        # find an initial robot pose for stroke planning
        pose0 = None
        for _ in range(30):
            t, frame = ses.tick()
            pose0 = tracker.robot_pose(tracker.detect(frame), t)
            if pose0:
                break
        # scale and order strokes into a robot movement plan
        visible = tracker.visible_region(frame.shape)
        plan, k = planner.make_plan(strokes, s, pose0.xy() if pose0 else (0.0, 0.0), visible,
                                    tracker.nadir)
        print("Plan:", planner.describe(plan), f"(scale x{k:.2f})")
        (out / "plan.json").write_text(json.dumps({"strokes": plan}, indent=1), encoding="utf-8")
        ex = Executor(plan, s)

        paused, last_led, t0 = False, None, ses.now()
        lost_since, last_move, losses = None, None, {}
        # process camera frames and advance the drawing state machine
        while ex.state != "DONE":
            # capture and detect the robot marker at the current time
            t_cap, frame = ses.tick()
            now = ses.now()
            markers = tracker.detect(frame)
            pose = tracker.robot_pose(markers, t_cap)
            # predict a slightly newer pose using the last commanded velocity
            pred = predict(pose, *robot.last_cmd, ses.latency(t_cap))

            # show the paper, strokes, robot, and current execution state
            img = tracker.draw_overlay(frame, plan, pred, ex.i, markers)
            if paused and pose is None:
                put_text(img, ["ROBOT OUT OF VIEW: put it back in the picture, then press p"], y0=110)
            put_text(img, [ex.message(),
                           f"t={now - t0:5.1f}s  {ex.state}" + ("  [PAUSED]" if paused else "") +
                           ("" if pose else "  ROBOT NOT VISIBLE")])
            if isinstance(robot, DryRunRobot):
                put_text(img, [f"wheels L={robot.wheels[0]} R={robot.wheels[1]}"], y0=80)
            key = ses.show(img)
            if key in (27, ord("q")):
                print("Stopped by user")
                break
            if key == ord("p"):
                paused = not paused
            # accept confirmation from the keyboard or any configured Thymio button
            confirm = key == ord(" ") or robot.button_pressed()

            # remember successful tracking and the most recent physical movement
            if pose is not None:
                lost_since = None
                if robot.last_cmd != (0.0, 0.0):
                    last_move = (now, robot.last_cmd)
            if paused:
                v, w = 0.0, 0.0
            elif pose is None and tracker.lost_frames > s.MAX_LOST_FRAMES:
                # pause after repeated tracking failures and count losses per stroke
                if lost_since is None:
                    lost_since = now
                    losses[ex.i] = losses.get(ex.i, 0) + 1
                    print(f"Robot marker lost (stroke {ex.i + 1})")
                    if losses[ex.i] >= 3:
                        losses[ex.i] = 0
                        paused = True
                        print("PAUSED: the robot keeps leaving the camera view at stroke "
                              f"{ex.i + 1}. Move it back / reframe the camera, then press p.")
                v, w = 0.0, 0.0
                if last_move and now - lost_since < s.LOST_BACKOFF_S and now - last_move[0] < 1.0:
                    # briefly reverse the previous motion to move the robot back
                    v, w = -last_move[1][0], -last_move[1][1]
            else:
                v, w = ex.step(pred, confirm, now)
            # send the selected velocities and update the state LED
            robot.set_velocity(v, w)
            if LED[ex.state] != last_led:
                last_led = LED[ex.state]
                robot.set_led(*last_led)

            # record motion and robot position for later evaluation
            row = {"t": round(now - t0, 3), "state": ex.state, "stroke": ex.i,
                   "v": round(v, 2), "w": round(w, 4), "x": "", "y": "", "theta": ""}
            if pose:
                row.update(x=round(pose.x, 2), y=round(pose.y, 2), theta=round(pose.theta, 4))
            rows.append(row)
        # stop the robot after the stroke state machine finishes
        robot.stop()

        # optionally capture a final image with the robot removed
        final = None
        if not args.headless:
            print("Take the robot OFF the paper and press SPACE for the final photo (q = skip).")
            while True:
                _, frame = ses.tick()
                img = frame.copy()
                put_text(img, ["Remove the robot, then SPACE = final photo, q = skip"])
                k2 = ses.show(img, 30)
                if k2 == ord(" "):
                    final = frame
                    break
                if k2 in (27, ord("q")):
                    break
        # save the execution log and evaluate the completed drawing
        if rows:
            with open(out / "log.csv", "w", newline="", encoding="utf-8") as f:
                wr = csv.DictWriter(f, fieldnames=list(rows[-1].keys()), extrasaction="ignore")
                wr.writeheader()
                wr.writerows(rows)
        res = evaluate.evaluate(plan, rows, tracker, final, out)
        print(json.dumps(res, indent=1))
        print("Results in", out.resolve())
    finally:
        ses.close()


if __name__ == "__main__":
    main()
