"""Camera, ArUco tag and board settings for the vision code. Lengths in millimetres."""

# The overhead camera is a FireWire (IEEE 1394, libdc1394) camera and the wrist camera is USB
# (V4L2). Each is opened with its own backend: a plain cv2.VideoCapture(0) tries V4L2 first, so
# index 0 could be the wrist camera. Backend names are mapped to OpenCV constants in vision/cameras.py.
OVERHEAD_CAMERA_BACKEND = "firewire"
WRIST_CAMERA_BACKEND = "v4l2"

# FireWire index of the overhead camera. None searches OVERHEAD_CAMERA_SEARCH_INDICES and picks
# the camera that shows the most board tags (the lowest index that sends frames when none shows
# any). --camera N on the command line uses only index N.
CAMERA_INDEX = None
OVERHEAD_CAMERA_SEARCH_INDICES = (0, 1, 2, 3)

# FireWire cameras send dark frames for a moment after opening, so frames are read and thrown
# away for this long before the board tags are counted
OVERHEAD_WARMUP_S = 2.0

# Frames compared after the warm-up: the camera's tag count is the most board tags in any of them
OVERHEAD_PROBE_FRAMES = 15

# A camera read can fail once in a while. This many failed reads in a row mean the camera stopped.
CAMERA_READ_RETRIES = 10

# Default V4L2 index of the wrist camera. The viewer can override it with --wrist-camera.
WRIST_CAMERA_INDEX = 1

# Orange cylinder segmentation in OpenCV HSV (H is 0 to 179).
PICKUP_HSV_LOW = (5, 100, 70)
PICKUP_HSV_HIGH = (25, 255, 255)
PICKUP_MIN_AREA_PX = 20

# Optional extra tag placed flat near the work area for close-range wrist tracking.
WRIST_TAG_ID = 5
WRIST_TAG_MM = 20.0

# Height of the camera lens above the table, measured with a tape
CAMERA_HEIGHT_MM = 466.7

# Marker family of every tag (ArUco_Board_Tags.pdf)
ARUCO_DICTIONARY = "DICT_4X4_50"

# Board tags: black square size, and how far a measured tag may be from it after setup
BOARD_TAG_MM = 48.0
BOARD_TAG_TOLERANCE_MM = 4.0

# Printed grid. The cells measure 58 mm: the board was printed at about 96.7 percent of 60 mm.
CELL_MM = 58.0
GRID_CELLS = 3

# Tag on top of the gripper
GRIPPER_TAG_ID = 4

# Black square size of the gripper tag, measured
GRIPPER_TAG_MM = 18.0

# Measured: from the gripper tag's surface to the middle of the effector (the point between
# the jaws that the arm positions), along the gripper with the jaws closed on a piece. Tag top
# 171 mm above the table, middle of the jaw pad contact 12 mm above it.
TAG_TO_EFFECTOR_MM = 159.0

# The gripper never tilts further than this from straight down. A small tag seen almost face on
# fits two mirrored tilts about equally well, and the one beyond this angle is rejected.
MAX_GRIPPER_TILT_DEG = 60.0

# The effector estimate follows the tag's tilt, which is noisy on the small wrist tag: 1 degree
# moves the effector about 3 mm at TAG_TO_EFFECTOR_MM. The tracker averages the estimates of this
# many frames while the tag stays still.
EFFECTOR_SMOOTHING_FRAMES = 10

# The tracker starts a new average when the tag centre moves more than this between frames
EFFECTOR_RESET_MM = 3.0

# Before scripts/teach_points.py has fitted the effector: True follows the gripper axis from the
# tag's measured tilt, False hangs the effector straight below the tag.
EFFECTOR_FOLLOWS_TAG_TILT = True

# Where scripts/teach_points.py saves the effector position in the tag's own axes, fitted from
# taught points, and whether it follows the tag's tilt. vision/viewer.py uses it when it exists.
EFFECTOR_CALIBRATION_FILE = "effector_calibration.json"

# Board placement in the arm frame of robot/kinematics.py (x forward, y left, mm):
# centre of the middle cell, and the directions of the board axes.
# Measured again with the board printed at about 96.7 percent (58 mm cells): board centre 139 mm
# from the base axis, straight ahead, so the rows are at 81, 139 and 197 mm.
# scripts/calibrate_kinematics.py can refine this from the camera.
BOARD_CENTER_ARM_MM = (139.0, 0.0)
BOARD_X_IN_ARM = (0.0, -1.0)    # board x (tag 0 -> tag 1) points to the arm's right
BOARD_Y_IN_ARM = (-1.0, 0.0)    # board y (tag 0 -> tag 2) points toward the base

# Board tracking
MIN_BOARD_TAGS = 2              # fewer visible tags: keep the last good board position
MAX_REPROJECTION_PX = 4.0       # reject a board fit whose tag corners land further off than this
BOARD_MOVED_PX = 10.0           # report a board move when its centre shifts more than this
