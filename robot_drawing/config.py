"""
All the numbers you may need to measure/tune for M3 live here.

Units: millimetres, seconds, radians (unless the name says _DEG).
Paper frame: origin at the centre of corner marker 0 (bottom-left as seen by the
overhead camera), x to the right (towards marker 1), y up (towards marker 3).
Same convention as vectorize.py's paths.json (bottom-left origin, y up).
"""

# ---------------------------------------------------------------- markers
# ArUco markers (the "QR codes"): OpenCV detects them natively, they are much
# more robust than real QR codes and they give the 4 corners -> orientation.
ARUCO_DICT = "DICT_4X4_50"

# 4 markers at the corners of the drawing area. IDs 0..3 counter-clockwise:
#   3 ---------- 2
#   |   paper    |
#   0 ---------- 1
# PAPER_W / PAPER_H = distance between marker CENTRES (measure with a ruler
# after taping them down). Defaults: markers on the corners of an A3 sheet.
CORNER_IDS = (0, 1, 2, 3)
PAPER_W = 560.0
PAPER_H = 370.0
CORNER_MARKER_MM = 40.0          # printed side of the corner markers

# marker glued on top of the Thymio
ROBOT_ID = 10
ROBOT_MARKER_MM = 40.0
# height of the robot marker above the paper. Put the marker on a small stand
# HIGHER than the top of the pen, otherwise the pen hides it when the camera
# sees the robot at an angle (found in the Webots test). Measure and set it here.
MARKER_HEIGHT_MM = 40.0
# Where the pen tip is, relative to the robot-marker centre, in the MARKER's
# frame: x = towards the marker's top edge (glue it pointing to the robot's
# front), y = to the marker's left. The pen goes in the Thymio's central hole,
# so the marker sits behind it -> pen is ~32 mm in front of the marker centre.
# calibrate.py measures this (and the two values below) for you.
PEN_OFFSET_MM = (32.0, 0.0)
# robot heading = marker "up" angle + this (if the marker was glued crooked)
HEADING_OFFSET_DEG = 0.0

# ---------------------------------------------------------------- camera
# Height of the overhead camera lens above the paper. Used to correct the
# parallax of the robot marker (it is ~5 cm above the paper, so without this
# the drawing comes out a few % smaller). 0 = no correction.
CAMERA_HEIGHT_MM = 1200.0
# Delay between "photo taken" and "pose available". The controller predicts
# the pose forward by this much. Canon via EOS Webcam Utility ~0.1-0.2 s.
CAMERA_LATENCY_S = 0.32
# how long to wait for the first picture when opening a camera. The Canon (EOS
# Webcam Utility) can take 20-30 s to start sending images: if it says "black
# frames", raise this.
CAMERA_WAIT_S = 45.0
# frames the robot marker may be missing before the robot is stopped
MAX_LOST_FRAMES = 5
# if it gets lost, the robot reverses its last movement for this long
LOST_BACKOFF_S = 0.5

# ---------------------------------------------------------------- Thymio
WHEEL_BASE_MM = 95.0             # distance between the wheels
MM_S_PER_UNIT = 0.40             # motor.*.target 500 ~ 20 cm/s (calibrate.py)
MAX_UNITS = 300                  # never ask for more than this

# ---------------------------------------------------------------- control
V_DRAW = 25.0                    # mm/s while drawing (slow = accurate)
V_TRAVEL = 45.0                  # mm/s while moving with the pen out
W_MAX = 0.9                      # rad/s
W_MIN = 0.12                     # rad/s, below this the Thymio barely turns
K_HEADING = 1.2                  # w = K_HEADING * heading error
K_CROSS = 0.06                   # rad of correction per mm off the line
K_ROTATE = 1.2                   # in-place rotation gain
ROTATE_START_DEG = 22.0          # heading error that makes the robot stop and turn
ROTATE_DONE_DEG = 5.0            # ... until the error is below this
SLOW_DIST = 12.0                 # mm before a corner/end where it slows down
POS_TOL = 4.0                    # mm, accepted error at a stroke start
PRE_DIST = 15.0                  # mm, final approach is a straight line this long
MAX_APPROACH_TRIES = 2

# ---------------------------------------------------------------- planning
TEXT_MARGIN_MM = 25.0            # keep the text this far from the marker centres
TEXT_MAX_WIDTH_MM = 320.0        # word width on paper (Thymio needs BIG letters)
MIN_POINT_SPACING = 3.0          # mm, drop points closer than this
MERGE_GAP_MM = 2.5               # strokes closer than this are joined (no pen swap)
MIN_STROKE_MM = 2.0              # shorter strokes are drawn as dots (or dropped)
KEEP_DOTS = True                 # draw the dot on the "i"
