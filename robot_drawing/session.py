import os
import time

os.environ.setdefault("OPENCV_VIDEOIO_MSMF_ENABLE_HW_TRANSFORMS", "0")

import cv2
import numpy as np

from robot import RobotBase, ThymioRobot
from tracker import Tracker

'''
Um robô de faz de conta. Não mexe nada, só guarda os números das rodas
para os mostrar no ecrã. Serve para testar sem o Thymio.
'''
class DryRunRobot(RobotBase):
    # simulate a robot without sending real motor commands
    def __init__(self, s):
        super().__init__(s)
        self.wheels = (0, 0)

    def set_wheels(self, left, right):
        self.wheels = (left, right)


BACKENDS = {"dshow": getattr(cv2, "CAP_DSHOW", 700), "msmf": getattr(cv2, "CAP_MSMF", 1400),
            "any": cv2.CAP_ANY}


'''
Em Windows, pede a lista dos nomes das câmaras.
'''
# list camera names on Windows for name-based camera selection
def camera_names():
    if os.name != "nt":
        return []
    try:
        from pygrabber.dshow_graph import FilterGraph
        return list(FilterGraph().get_input_devices())
    except Exception:
        return []

'''
Percebe aquilo que se escreveu na --camera. Pode ser um 0 ou um 1,
um sistema e número como msmf:1, parte do nome como EOS
ou um vídeo gravado.
'''
# convert a camera argument into a video file or backend and camera index
def parse_camera(spec):
    spec = str(spec)
    # existing paths are replayed as video files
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


'''
Diz se a imagem é preta.
'''
# check whether a frame is missing or almost completely black
def frame_is_black(frame):
    return frame is None or (frame.mean() < 8 and frame.std() < 6)

'''
Fica a ler imagens até chegar uma imagem que não seja preta, ou 
até acabar o tempo.
'''
# wait until the camera produces a usable, non-black frame
def _read_until_picture(cap, wait_s, verbose=False):
    frame, t0, said = None, time.monotonic(), 0
    while time.monotonic() - t0 < wait_s:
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

'''
Abre a câmara e espera por uma imagem a sério. Se a imagem for
pequena tenta 1280x720; se isso a deixar preta volta atrás.
'''
# open a camera and optionally retry at a larger resolution
def probe_camera(index, backend, wait_s=10.0, want=(1280, 720), verbose=False):
    cap = cv2.VideoCapture(index, backend)
    if not cap.isOpened():
        return None, None
    ok, frame = _read_until_picture(cap, wait_s, verbose)
    if not ok:
        cap.release()
        return None, frame
    h, w = frame.shape[:2]
    if want and w < want[0]:
        # request the preferred resolution, then restore the original if it fails
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, want[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, want[1])
        ok2, f2 = _read_until_picture(cap, 3.0)
        if ok2:
            frame = f2
        else:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, w)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, h)
            ok3, f3 = _read_until_picture(cap, 3.0)
            if not ok3:
                cap.release()
                return None, f3
            frame = f3
    return cap, frame


# open and read frames from a physical camera or replayed video
class Camera:
    '''
    Abre a câmara, tenta 2 vezes e esepra até 45s, e explica o que
    fazer se falhar. Põe o buffer a 1 para as fotos chegarem mais
    frescas.
    '''
    def __init__(self, spec, wait_s=45.0, tries=2):
        kind, index, name = parse_camera(spec)
        self.is_file = kind == "file"
        # video files bypass live-camera connection and resolution handling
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
        # retry live-camera opening before reporting a connection problem
        for attempt in range(1, tries + 1):
            print(f"Opening {label} (attempt {attempt}/{tries}, waiting up to {wait_s:.0f} s)...")
            self.cap, frame = probe_camera(index, BACKENDS[kind], wait_s=wait_s, verbose=True)
            if self.cap is not None:
                break
            time.sleep(2.0)
        if self.cap is None:
            what = "does not open" if frame is None else "opens but sends only BLACK frames"
            raise SystemExit(
                f"{label} {what}.\n"
                "  - Canon: the Canon program (EOS Webcam Utility) must be OPEN and showing the live picture.\n"
                "    Close EOS Utility. Then test in the Windows Camera app.\n"
                "  - Run  python list_cameras.py  to see every camera with its name.")
        h, w = frame.shape[:2]
        print(f"Using {label}: {w}x{h}")
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    '''
    Devolve a hora e a foto. Com um vídeo, espera 1/30 para andar
    à velocidade normal.
    '''
    # read one frame and apply simulated video timing for replay files
    def read(self):
        ok, frame = self.cap.read()
        if not ok:
            raise SystemExit("End of video" if self.is_file else "Camera stopped sending frames")
        if self.is_file:
            time.sleep(1 / 30)
        return time.monotonic(), frame

    '''
    Fecha a câmara.
    '''
    # release the OpenCV capture resource
    def release(self):
        self.cap.release()


# coordinate the camera, tracker, robot, display, and optional video output
class Session:
    '''
    Junta tudo: câmara, robô e o tracker.
    '''
    # initialize the hardware or dry-run components used by a drawing session
    def __init__(self, s, camera, no_robot=False, headless=False, video_path=None, video_every=3):
        self.s = s
        self.headless = headless
        self.mirror = False
        self.video_path = video_path
        self.video_every = video_every
        self._video = None
        self._n = 0
        self.cam = Camera(camera, wait_s=s.CAMERA_WAIT_S)
        self.robot = DryRunRobot(s) if no_robot else ThymioRobot(s)
        self.tracker = Tracker(s)

    '''
    Tira a próxima foto.
    '''
    # read a frame and apply session-level mirroring if enabled
    def tick(self):
        t, frame = self.cam.read()
        if self.mirror:
            frame = cv2.flip(frame, 1)
        return t, frame

    '''
    Que horas são agora.
    '''
    # return the session clock time for log and timeout calculations
    def now(self):
        return time.monotonic()

    '''
    O atraso da câmara.
    '''
    # report the configured delay used to predict the robot during capture latency
    def latency(self, t_cap):
        return self.s.CAMERA_LATENCY_S

    '''
    Mostra a imagem na janela e, de 3 em 3 fotos, grava-a no 
    vídeo run.mp4. Devolve a tecla carregada.
    '''
    # optionally record a frame and display it in the OpenCV window
    def show(self, img, wait=1):
        self._n += 1
        # create the video writer on the first frame that is due to be saved
        if self.video_path and self.video_every and self._n % self.video_every == 0:
            if self._video is None:
                h, w = img.shape[:2]
                self._video = cv2.VideoWriter(str(self.video_path), cv2.VideoWriter_fourcc(*"mp4v"),
                                              10.0, (w, h))
            self._video.write(img)
        if self.headless:
            return 255
        cv2.imshow("M3", img)
        return cv2.waitKey(wait) & 0xFF


    '''
    Olha para os 4 cantos durante um bocado até ter pleo menos 15 
    medições de cada um, e depois fica o papel. Nos primeiros 3s
    também testa se a imagem vem ao espelho.
    '''
    # collect corner-marker samples and determine the paper coordinate transform
    def lock_paper(self, timeout=60):
        print("Looking for the 4 corner markers (keep them uncovered)...")
        tr, s = self.tracker, self.s
        t0 = time.monotonic()
        frame, hinted, mirror_checked = None, False, False
        while not tr.paper_ready():
            _, frame = self.tick()
            markers = tr.detect(frame)
            if not mirror_checked and not markers:
                # test a horizontally flipped frame when no markers are visible
                flipped = tr.detect(cv2.flip(frame, 1))
                if flipped:
                    self.mirror = True
                    print("The camera picture is MIRRORED: flipping it back automatically "
                          "(or turn mirroring off in EOS Webcam Utility).")
                    frame = cv2.flip(frame, 1)
                    markers = flipped
                mirror_checked = time.monotonic() - t0 > 3
            # accumulate one median-ready sample for each visible corner
            n = tr.add_paper_sample(markers)
            seen = sorted(markers)
            dbg = tr.draw_overlay(frame, markers=markers)
            put_text(dbg, [f"Paper calibration: {n}/4 corner markers visible (need IDs {list(s.CORNER_IDS)})",
                           f"IDs seen now: {seen if seen else 'none'}" + ("   [mirror fixed]" if self.mirror else ""),
                           "Adjust camera/markers until 4/4.  q = quit"])
            if self.show(dbg) in (27, ord("q")):
                raise SystemExit("Cancelled")
            waited = time.monotonic() - t0
            if waited > 10 and not hinted:
                hinted = True
                print(f"Still looking: IDs seen {seen if seen else 'none'}. Tips: all 4 markers inside "
                      "the picture, in focus, no glare, white border around each one, printed at 100%.")
            if self.headless and waited > timeout:
                raise SystemExit("Corner markers not found.")
        tr.lock_paper(frame.shape)
        print("Paper locked. Point under the camera =", np.round(tr.nadir, 1), "mm")
        return frame


    '''
    Para o robô, fecha o vídeo, a câmara e as janelas.
    '''
    # stop the robot and release camera, video, and OpenCV resources
    def close(self):
        try:
            self.robot.close()
        finally:
            if self._video is not None:
                self._video.release()
            self.cam.release()
            if not self.headless:
                cv2.destroyAllWindows()

'''
Escurece uma faixa da imagem e escreve texto branco por cima, 
para se ler bem.
'''
# draw a translucent text band over a camera or result frame
def put_text(img, lines, y0=28):
    h = 26 * len(lines) + 10
    top = max(0, y0 - 22)
    # darken the selected text area to improve readability
    band = img[top:top + h]
    band[:] = (band * 0.35).astype(band.dtype)
    for i, line in enumerate(lines):
        cv2.putText(img, line, (12, y0 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.65,
                    (255, 255, 255), 1, cv2.LINE_AA)
