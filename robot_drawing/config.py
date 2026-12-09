ARUCO_DICT = "DICT_4X4_50"

CORNER_IDS = (0, 1, 2, 3)   # bot_left, bot_right, top_right, top_left
PAPER_W = 560.0
PAPER_H = 370.0
CORNER_MARKER_MM = 40.0     #size of the corner markers in mm

ROBOT_ID = 10               #marker id on thymio
ROBOT_MARKER_MM = 40.0      #size of the robot marker in mm
MARKER_HEIGHT_MM = 40.0     #height of the markers in mm
PEN_OFFSET_MM = (32.0, 0.0) #offset of the pen from the robot center in mm
HEADING_OFFSET_DEG = 0.0    #offset of the robot heading in degrees

CAMERA_HEIGHT_MM = 1200.0   
CAMERA_LATENCY_S = 0.32     #delay from camera to position in seconds
CAMERA_WAIT_S = 45.0        
MAX_LOST_FRAMES = 5         #maximum number of lost frames before stopping
LOST_BACKOFF_S = 0.5        #delay before attempting to retrace the robots steps


THYMIO_NAME = ""            #our robot's name or start of its id ("" = the only one available)
WHEEL_BASE_MM = 95.0        #wheel base size
MM_S_PER_UNIT = 0.40        #conversion from mm/s to thymio motor units
MAX_UNITS = 300             #max speed for motor

V_DRAW = 25.0               #speed while drawing
V_TRAVEL = 45.0             #speed while traveling (accuracy less relevant)
W_MAX = 0.9                 #max turning speed
W_MIN = 0.12                #min turning speed
 
K_HEADING = 1.2             #How fast it turns towards that direction.
K_CROSS = 0.06              #How hard it steers back towards the line when it's off to the side
K_ROTATE = 1.2              #Same idea, but for turning on the spot

ROTATE_START_DEG = 22.0     #degrees needed to start rotating on the spot
ROTATE_DONE_DEG = 5.0       #degrees needed to finish rotating on the spot
SLOW_DIST = 12.0            #distance from target to start lerp
POS_TOL = 4.0               #distance from target to consider reached
PRE_DIST = 15.0             #like parking: you line up before the space and drive straight in, instead of stopping next to it and trying to turn into it.
MAX_APPROACH_TRIES = 2      #If it misses, it goes back to TRAVEL and tries again

TEXT_MARGIN_MM = 25.0       #margin around the text
TEXT_MAX_WIDTH_MM = 320.0   #max width of the text
MIN_POINT_SPACING = 3.0     #minimum spacing between points before joint
MERGE_GAP_MM = 2.5          #join gap from the previous point to the next point if its small
MIN_STROKE_MM = 2.0         #minimum length of a stroke before is considered a point
KEEP_DOTS = True
