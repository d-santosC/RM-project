import argparse
import csv
import json
import sys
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


def capture_word(spec, box_w=500, box_h=150):
    from session import Camera
    cam = Camera(spec)
    roi = None
    try:
        while True:
            _, frame = cam.read()
            h, w = frame.shape[:2]
            x1, y1 = (w - box_w) // 2, (h - box_h) // 2
            show = cv2.flip(frame, 1)
            cv2.rectangle(show, (x1, y1), (x1 + box_w, y1 + box_h), (0, 255, 0), 2)
            cv2.putText(show, "Word in the box. SPACE = capture, q = quit", (20, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            cv2.imshow("Word camera", show)
            k = cv2.waitKey(1) & 0xFF
            if k == ord(" "):
                roi = frame[y1:y1 + box_h, x1:x1 + box_w].copy()
                break
            if k in (27, ord("q")):
                break
    finally:
        cam.release()
        cv2.destroyWindow("Word camera")
    return roi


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
    if args.ocr_model:
        try:
            sys.path.insert(0, str(HERE.parent / "vlm_ocr"))
            import vlm_ocr
            ok, buf = cv2.imencode(".jpg", img)
            print("M1 OCR reads:", vlm_ocr.ask_model(args.ocr_model, buf.tobytes()))
        except Exception as e:
            print("OCR skipped:", e)
    strokes = planner.strokes_from_image(img, out / "vectorize")
    if not strokes:
        raise SystemExit("No strokes found in the image")
    return strokes


def parse_args():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--paths")
    src.add_argument("--image")
    src.add_argument("--word-camera", help="camera that reads the word (number or name, see list_cameras.py)")
    src.add_argument("--text")
    ap.add_argument("--camera", required=True, help="index of the OVERHEAD camera (or a video file to replay)")
    ap.add_argument("--no-robot", action="store_true", help="real camera, no Thymio")
    ap.add_argument("--headless", action="store_true", help="no windows")
    ap.add_argument("--no-calibration", action="store_true", help="ignore calibration.json")
    ap.add_argument("--ocr-model", help="also print what the M1 VLM OCR reads (Ollama model)")
    ap.add_argument("--out", default="output_m3")
    ap.add_argument("--video-every", type=int, default=3, help="save every Nth frame to run.mp4, 0 = off")
    return ap.parse_args()


def main():
    args = parse_args()
    s = load_settings(None if args.no_calibration else HERE / "calibration.json")
    print("calibration:", s._calibration_loaded or "none (config.py values)")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    ses = Session(s, camera=args.camera, no_robot=args.no_robot,
                  headless=args.headless, video_path=out / "run.mp4", video_every=args.video_every)
    try:
        strokes = get_strokes(args, out)
    except BaseException:
        ses.close()
        raise
    tracker, robot = ses.tracker, ses.robot
    rows = []
    try:
        ses.lock_paper()

        pose0 = None
        for _ in range(30):
            t, frame = ses.tick()
            pose0 = tracker.robot_pose(tracker.detect(frame), t)
            if pose0:
                break
        visible = tracker.visible_region(frame.shape)
        plan, k = planner.make_plan(strokes, s, pose0.xy() if pose0 else (0.0, 0.0), visible,
                                    tracker.nadir)
        print("Plan:", planner.describe(plan), f"(scale x{k:.2f})")
        (out / "plan.json").write_text(json.dumps({"strokes": plan}, indent=1), encoding="utf-8")
        ex = Executor(plan, s)

        paused, last_led, t0 = False, None, ses.now()
        lost_since, last_move, losses = None, None, {}
        while ex.state != "DONE":
            t_cap, frame = ses.tick()
            now = ses.now()
            markers = tracker.detect(frame)
            pose = tracker.robot_pose(markers, t_cap)
            pred = predict(pose, *robot.last_cmd, ses.latency(t_cap))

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
            confirm = key == ord(" ") or robot.button_pressed()

            if pose is not None:
                lost_since = None
                if robot.last_cmd != (0.0, 0.0):
                    last_move = (now, robot.last_cmd)
            if paused:
                v, w = 0.0, 0.0
            elif pose is None and tracker.lost_frames > s.MAX_LOST_FRAMES:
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
                    v, w = -last_move[1][0], -last_move[1][1]
            else:
                v, w = ex.step(pred, confirm, now)
            robot.set_velocity(v, w)
            if LED[ex.state] != last_led:
                last_led = LED[ex.state]
                robot.set_led(*last_led)

            row = {"t": round(now - t0, 3), "state": ex.state, "stroke": ex.i,
                   "v": round(v, 2), "w": round(w, 4), "x": "", "y": "", "theta": ""}
            if pose:
                row.update(x=round(pose.x, 2), y=round(pose.y, 2), theta=round(pose.theta, 4))
            rows.append(row)
        robot.stop()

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
