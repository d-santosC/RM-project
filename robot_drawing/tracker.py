import math

import cv2
import numpy as np

from common import Pose

'''
Prepara o detetor de marcadores com afinação dos cantos ao subpíxel
(mais precisão que um píxel)
'''
def _make_detector(dict_name):
    # Create the configured ArUco dictionary and refine marker corners
    aruco = cv2.aruco
    dictionary = aruco.getPredefinedDictionary(getattr(aruco, dict_name))
    params = aruco.DetectorParameters()
    params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
    # Use the newer detector API when available; otherwise use the
    # backwards-compatible function.
    if hasattr(aruco, "ArucoDetector"):
        det = aruco.ArucoDetector(dictionary, params)
        return lambda gray: det.detectMarkers(gray)
    return lambda gray: aruco.detectMarkers(gray, dictionary, parameters=params)


class Tracker:
    '''
    Guarda os número e prepara as listas vazias para as medições 
    dos cantos.
    '''
    # Converts between camera pixels and paper coordinates and tracks the robot
    def __init__(self, s):
        self.s = s
        self._detect = _make_detector(s.ARUCO_DICT)
        # Homographies map image pixels to paper millimeters and back
        self.H = None
        self.Hinv = None
        # Point below the camera on the paper, used for perspective correction
        self.nadir = None
        self.cam_height = s.CAMERA_HEIGHT_MM
        # Accumulate several observations of each paper corner before calibration
        self._samples = {i: [] for i in s.CORNER_IDS}
        self.lost_frames = 0

    '''
    Encontra os marcadores na foto e devolve, para cada número, 
    os seus 4 cantos.
    '''
    def detect(self, frame):
        # Detection requires a grayscale image.
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        corners, ids, _ = self._detect(gray)
        if ids is None:
            return {}
        # Convert marker IDs to integers and each set of corners to four (x, y)
        # floating-point coordinates.
        return {int(i): c.reshape(4, 2).astype(np.float64) for i, c in zip(ids.ravel(), corners)}

    '''
    Onde é que cada canto está no papel em mm. Canto 0 = (0, 0);
    Canto 1 = (560, 0), e assim.
    '''
    def corner_positions(self):
        # Define the physical paper coordinate system in millimeters
        s = self.s
        a, b, c, d = s.CORNER_IDS
        return {a: (0.0, 0.0), b: (s.PAPER_W, 0.0), c: (s.PAPER_W, s.PAPER_H), d: (0.0, s.PAPER_H)}

    '''
    Guarda o centro de cada canto que se vê na foto.
    '''
    def add_paper_sample(self, markers):
        # Store the center position of every currently visible paper corner
        seen = 0
        for i in self.s.CORNER_IDS:
            if i in markers:
                self._samples[i].append(markers[i].mean(axis=0))
                seen += 1
        return seen

    '''
    Já temos 15 medições de cada canto?
    '''
    def paper_ready(self, min_samples=15):
        # Require enough samples for every corner before locking the calibration
        return all(len(v) >= min_samples for v in self._samples.values())

    '''
    Faz a homografia, ou seja, o tradutor foto > papel, com a mediana 
    das medições. A mediana ignora as medições estranhas. Depois disso
    o tradutor fica trancado: se o robô tapar um canto mais tarde, não
    faz mal, porque a câmara não se mexe.  
    '''
    def lock_paper(self, frame_shape):
        # Use the median detected position for each corner to reduce jitter
        pos = self.corner_positions()
        img = np.array([np.median(self._samples[i], axis=0) for i in self.s.CORNER_IDS])
        pap = np.array([pos[i] for i in self.s.CORNER_IDS])
        # Calibrate image-to-paper and paper-to-image perspective transforms
        self.H, _ = cv2.findHomography(img, pap)
        self.Hinv = np.linalg.inv(self.H)

        # Initialize the nadir at the frame center, then try to refine it from
        # the estimated camera pose
        h, w = frame_shape[:2]
        self.nadir = self.to_paper([[w / 2.0, h / 2.0]])[0]
        self.cam_height = self.s.CAMERA_HEIGHT_MM
        self._locate_camera(img, pap, w, h)
        return self.H


    '''
    Descobre onde a câmara está mesmo (posição e altura), usando os
    4 cantos e o solvePnP do OpenCV. Precisamos disto para a correção
    de paralaxe.
    '''
    def _locate_camera(self, img, pap, w, h):
        # Solve for the camera position only when a valid height is configured
        hc = self.s.CAMERA_HEIGHT_MM
        if not hc or hc <= 0:
            return

        # Sample the paper scale near the center in both paper directions
        c = self.to_image([(self.s.PAPER_W / 2, self.s.PAPER_H / 2)])[0]
        d = self.to_image([(self.s.PAPER_W / 2 + 10, self.s.PAPER_H / 2),
                           (self.s.PAPER_W / 2, self.s.PAPER_H / 2 + 10)]) - c
        # Estimate pixels per millimeter from the area of the 10 mm square
        px_per_mm = math.sqrt(abs(d[0][0] * d[1][1] - d[0][1] * d[1][0])) / 10.0

        # Build a simplified camera calibration matrix
        K = np.array([[px_per_mm * hc, 0, w / 2.0], [0, px_per_mm * hc, h / 2.0], [0, 0, 1]])
        # Match paper points at Z=0 with their detected image corners
        obj = np.column_stack([pap, np.zeros(len(pap))]).astype(np.float64)
        ok, rvec, tvec = cv2.solvePnP(obj, img.astype(np.float64), K, None,
                                      flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            return

        # Convert the camera rotation and translation into the paper frame
        R, _ = cv2.Rodrigues(rvec)
        C = (-R.T @ tvec).ravel()
        if C[2] < 0:
            return
        # Accept estimates only within a plausible range of the configured
        # camera height.
        if 0.5 * hc < C[2] < 2.0 * hc:
            self.nadir = C[:2]
            self.cam_height = float(C[2])

    '''
    Ponto da foto > ponto do papel
    '''
    # Transform pixel points into paper coordinates in mm
    def to_paper(self, pts):
        pts = np.asarray(pts, np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.H).reshape(-1, 2)


    '''
    Ponto do papel > ponto da foto 
    '''
    # Transform paper coordinates in mm into pixels
    def to_image(self, pts):
        pts = np.asarray(pts, np.float64).reshape(-1, 1, 2)
        return cv2.perspectiveTransform(pts, self.Hinv).reshape(-1, 2)


    '''
    Pôe os cantos do marcador do robô no papel, corrige a paralaxe,
    e devolve o centro e o ângulo da "seta para cima" do marcador.
    '''
    # Locate the configured robot marker and return its paper position and heading
    def marker_on_paper(self, markers):

        # get marker
        c = markers.get(self.s.ROBOT_ID)
        if c is None or self.H is None:
            return None
        p = self.to_paper(c)

        # correct marker perspective due to the marker is above the paper plane
        hc, hm = self.cam_height, self.s.MARKER_HEIGHT_MM
        if hc > hm > 0:
            p = self.nadir + (p - self.nadir) * (hc - hm) / hc

        # find top and bottomto find the marker's forward direction
        tl, tr, br, bl = p
        up = (tl + tr) / 2 - (bl + br) / 2
        centre = p.mean(axis=0)
        return centre, math.atan2(up[1], up[0])


    '''
    A partir do centro e do ângulo do marcador, calcula onde está a 
    caneta - soma o PEN_OFFSET_MM rodado pelo ângulo. Se não vir o 
    marcador, conta mais uma foto perdida.
    '''
    def robot_pose(self, markers, t=0.0):
        # find the actual pen-tip pose
        m = self.marker_on_paper(markers)
        if m is None:
            self.lost_frames += 1
            return None
        self.lost_frames = 0
        centre, ang = m

        # rotate the configured marker-to-pen offset into paper coordinates
        ox, oy = self.s.PEN_OFFSET_MM
        ca, sa = math.cos(ang), math.sin(ang)
        pen = centre + np.array([ca * ox - sa * oy, sa * ox + ca * oy])

        # heading calibration
        theta = ang + math.radians(self.s.HEADING_OFFSET_DEG)
        return Pose(float(pen[0]), float(pen[1]), theta, t)

    '''
    Desenha no papel a zona onde o marcador do robô ainda aparece na 
    foto - a borda da imagem passada para mm.
    '''
    def visible_region(self, frame_shape, inset_px=12):
        # Build a border just inside the camera frame, then map it to paper coordinates
        h, w = frame_shape[:2]
        n = 10
        border = [(x, inset_px) for x in np.linspace(inset_px, w - inset_px, n)]
        border += [(w - inset_px, y) for y in np.linspace(inset_px, h - inset_px, n)]
        border += [(x, h - inset_px) for x in np.linspace(w - inset_px, inset_px, n)]
        border += [(inset_px, y) for y in np.linspace(h - inset_px, inset_px, n)]
        p = self.to_paper(border)

        # perspective correction of the border points
        hc, hm = self.cam_height, self.s.MARKER_HEIGHT_MM
        if hc > hm > 0:
            p = self.nadir + (p - self.nadir) * (hc - hm) / hc
        return p.astype(np.float32)

    '''
    Transforma a foto numa digitalização do papel vista de cima, 
    direitinha.
    '''
    def rectify(self, frame, px_per_mm=2.0, margin=30.0):
        # top-down image of the paper
        s = self.s
        w = int((s.PAPER_W + 2 * margin) * px_per_mm)
        h = int((s.PAPER_H + 2 * margin) * px_per_mm)

        # Combine the paper scale and image origin with the paper homography
        # The negative Y scale makes paper Y increase toward the top of the image
        P = np.array([[px_per_mm, 0, margin * px_per_mm],
                      [0, -px_per_mm, (s.PAPER_H + margin) * px_per_mm],
                      [0, 0, 1]])
        return cv2.warpPerspective(frame, P @ self.H, (w, h)), P


    '''
    Desenha por cima da foto: os marcadores, o retângulo do papel,
    os traços (vermelho - falta, verde - feito) 
    e uma seta rosa com a pose do robô.
    '''
    def draw_overlay(self, frame, strokes=None, pose=None, done_upto=None, markers=None):
        out = frame.copy()

        # Draw each marker and robot's marker
        if markers:
            for i, c in markers.items():
                col = (0, 200, 255) if i == self.s.ROBOT_ID else (255, 150, 0)
                cv2.polylines(out, [c.astype(np.int32)], True, col, 2)
        if self.H is None:
            return out

        # calibrat paper boundary
        corners = self.to_image([(0, 0), (self.s.PAPER_W, 0),
                                 (self.s.PAPER_W, self.s.PAPER_H), (0, self.s.PAPER_H)])
        cv2.polylines(out, [corners.astype(np.int32)], True, (255, 150, 0), 1)

        # Map strokes to image coordinates
        # strokes done are green and
        # remaining strokes are red
        if strokes:
            for k, st in enumerate(strokes):
                pts = self.to_image(st).astype(np.int32)
                col = (0, 180, 0) if done_upto is not None and k < done_upto else (0, 0, 255)
                cv2.polylines(out, [pts], False, col, 1, cv2.LINE_AA)
                cv2.circle(out, tuple(pts[0]), 3, col, -1)

        # Draw the robot position and arrow showing its heading
        if pose is not None:
            p = self.to_image([pose.xy()])[0]
            q = self.to_image([(pose.x + 25 * math.cos(pose.theta),
                                pose.y + 25 * math.sin(pose.theta))])[0]
            cv2.circle(out, tuple(p.astype(int)), 4, (255, 0, 255), -1)
            cv2.arrowedLine(out, tuple(p.astype(int)), tuple(q.astype(int)), (255, 0, 255), 2)
        return out
