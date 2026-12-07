"""
M3: the full pipeline  handwriting -> strokes -> Thymio drawing it on paper,
with the robot localised by an overhead camera + ArUco markers (no odometry).

Where the strokes come from (pick one):
    --paths output/paths.json     strokes made by vectorize.py (M2)
    --image photo.jpg             run vectorize on a photo
    --word-camera 0               capture the word with the PC webcam (SPACE)
    --text Ola                    render a word with a script font (no camera needed)

Where the robot is (pick one):
    --sim                         simulated Thymio + simulated overhead camera
    --camera 1                    real overhead camera (the Canon) + real Thymio
    --camera 1 --no-robot         real camera, NO robot: move the robot marker
                                  by hand and watch the commands on screen
    --webots                      inside Webots (webots/worlds/m3_thymio.wbt starts it)

Examples:
    python run.py --sim --text Ola --auto           # everything simulated, no keys
    python run.py --sim --text Ola                  # simulated, you press SPACE for the pen
    python run.py --camera 1 --paths ../vectorize/output/paths.json
    python run.py --camera 1 --word-camera 0        # full M1+M2+M3 with both cameras

Keys (in the "M3" window): SPACE = confirm (start / pen in / pen out),
p = pause/resume, q / ESC = stop.  Any Thymio button also confirms.
"""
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
    """M1 camera: show the webcam with the same box as vectorize.py; SPACE captures.
    Uses the same camera numbering/names as --camera (list_cameras.py)."""
    from session import Camera
    cam = Camera(spec)
    roi = None
    try:
        while True:
            _, frame = cam.read()
            h, w = frame.shape[:2]
            x1, y1 = (w - box_w) // 2, (h - box_h) // 2
            show = cv2.flip(frame, 1)               # mirror only for display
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
    """M1/M2: get the word as pen strokes (mm)."""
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
    if args.ocr_model:                     # optional: what M1 reads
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
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--paths")
    src.add_argument("--image")
    src.add_argument("--word-camera", help="camera that reads the word (number or name, see list_cameras.py)")
    src.add_argument("--text")
    where = ap.add_mutually_exclusive_group(required=True)
    where.add_argument("--sim", action="store_true")
    where.add_argument("--webots", action="store_true", help="run inside Webots (started by the m3_pc controller)")
    where.add_argument("--camera", help="index of the OVERHEAD camera (or a video file to replay)")
    ap.add_argument("--no-robot", action="store_true", help="real camera, no Thymio")
    ap.add_argument("--auto", action="store_true", help="confirm pen swaps automatically (only with --sim, --webots or --no-robot)")
    ap.add_argument("--headless", action="store_true", help="no windows")
    ap.add_argument("--no-calibration", action="store_true", help="ignore calibration.json")
    ap.add_argument("--ocr-model", help="also print what the M1 VLM OCR reads (Ollama model)")
    ap.add_argument("--out", default="output_m3")
    ap.add_argument("--max-time", type=float, default=900, help="(sim) seconds before giving up")
    ap.add_argument("--video-every", type=int, default=3, help="save every Nth frame to run.mp4, 0 = off")
    return ap.parse_args()


def main():
    args = parse_args()
    cal = HERE / ("calibration_sim.json" if args.sim else
                  "calibration_webots.json" if args.webots else "calibration.json")
    s = load_settings(None if args.no_calibration else cal)
    print("calibration:", s._calibration_loaded or "none (config.py values)")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # open the overhead camera (and robot) FIRST: if they fail, fail before the word
    ses = Session(s, sim=args.sim, webots=args.webots, camera=args.camera, no_robot=args.no_robot,
                  headless=args.headless, video_path=out / "run.mp4", video_every=args.video_every)
    try:
        strokes = get_strokes(args, out)
    except BaseException:
        ses.close()
        raise
    tracker, robot, world = ses.tracker, ses.robot, ses.world
    rows = []
    try:
        # 1) paper homography
        ses.lock_paper()

        # 2) plan (start from where the robot is)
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
        ex = Executor(plan, s, on_pen=(world.set_pen if world else None))

        # 3) control loop: frame -> pose -> controller -> wheels
        paused, last_led, t0 = False, None, ses.now()
        lost_since, last_move, losses = None, None, {}
        while ex.state != "DONE":
            t_cap, frame = ses.tick()
            now = ses.now()
            if world and now > args.max_time:
                print("Max time reached")
                break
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
            if args.auto and (world or args.no_robot) and ex.state.startswith("WAIT") \
                    and now - ex.t_state > 1.0:
                confirm = True

            if pose is not None:
                lost_since = None
                if robot.last_cmd != (0.0, 0.0):
                    last_move = (now, robot.last_cmd)
            if paused:
                v, w = 0.0, 0.0
            elif pose is None and tracker.lost_frames > s.MAX_LOST_FRAMES:
                # robot left the picture: undo the last movement for a moment
                # (it was visible just before), then wait
                if lost_since is None:
                    lost_since = now
                    losses[ex.i] = losses.get(ex.i, 0) + 1
                    n_lost = sum(1 for _ in out.glob("lost_*.png"))
                    if n_lost < 20:                  # picture of the moment it got lost
                        cv2.imwrite(str(out / f"lost_{n_lost + 1}_stroke{ex.i + 1}.png"), frame)
                        print(f"Robot marker lost (stroke {ex.i + 1}): saved lost_{n_lost + 1}_stroke{ex.i + 1}.png")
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
            if pose:   # measured (not predicted) pen pose = the camera's estimate
                row.update(x=round(pose.x, 2), y=round(pose.y, 2), theta=round(pose.theta, 4))
            if world:
                tx, ty, tth = world.true_pose()
                row.update(true_x=round(tx, 2), true_y=round(ty, 2), true_theta=round(tth, 4))
            rows.append(row)
        robot.stop()

        # 4) final photo + metrics
        final = None
        if world:
            final = world.render(with_robot=False)
        elif not args.headless:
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
        res = evaluate.evaluate(plan, rows, tracker, final, out,
                                true_trail=world.trail if world else None)
        print(json.dumps(res, indent=1))
        print("Results in", out.resolve())
    finally:
        ses.close()


if __name__ == "__main__":
    main()
