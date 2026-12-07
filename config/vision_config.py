"""Camera, ArUco tag and board settings for the vision code. Lengths in millimetres."""

# OpenCV index of the overhead camera
CAMERA_INDEX = 0

# Default wrist camera index. The viewer can override it with --wrist-camera.
WRIST_CAMERA_INDEX = 1

# Vertical lens-to-grip offset with the wrist pointing down, measured in mm.
WRIST_CAMERA_ABOVE_TCP_MM = 95.0

# Overhead orange segmentation in OpenCV HSV (hue is 0 to 179).
PICKUP_HSV_LOW = (5, 100, 70)
PICKUP_HSV_HIGH = (25, 255, 255)
# A wrist view can include deeper shadows and washed-out highlights.
PICKUP_WRIST_MIN_VALUE = 50
PICKUP_FADED_HSV_LOW = (7, 60, 90)
PICKUP_FADED_HSV_HIGH = (21, 255, 255)
PICKUP_MIN_AREA_PX = 20

# Sample a small patch from several settled wrist frames. HSV margins allow for lighting changes.
PICKUP_COLOR_PATCH_RADIUS_PX = 3
PICKUP_COLOR_PERCENTILES = (10, 90)
PICKUP_COLOR_MARGIN = (3, 30, 60)
PICKUP_COLOR_MIN_SATURATION = 45
PICKUP_COLOR_MIN_VALUE = 35
PICKUP_COLOR_MAX_HUE_SPREAD = 18

# Red X and blue O body colors. Red wraps around the OpenCV hue scale.
X_HSV_RANGES = (((0, 120, 75), (4, 255, 255)), ((165, 120, 75), (179, 255, 255)))
O_HSV_RANGE = ((90, 90, 65), (135, 255, 255))
# Minimum colored support around an orange feature in the overhead image.
PIECE_COLOR_FRACTION = 0.10
PIECE_COLOR_RADIUS_FACTOR = 2.8
# Wrist rim detection uses the radius measured at pickup hover.
PICKUP_MIN_RADIUS_PX = 5
PICKUP_RADIUS_TOLERANCE = 0.25
PICKUP_ORANGE_COVERAGE = 0.8
PICKUP_RIM_EDGE_THRESHOLD = 75
PICKUP_RIM_VOTE_THRESHOLD = 20
PICKUP_RIM_MIN_EDGE_FRACTION = 2 / 3
PICKUP_RIM_EDGE_TOLERANCE_PX = 2.5
# XY alignment can use a rim that only just touches the image boundary.
PICKUP_XY_MIN_VISIBLE_RIM = 0.90
# Default number of connected orange pixels after cleanup for rough acquisition.
PICKUP_COARSE_MIN_PIXELS = 200
# Remove orange regions too thin to contain a disk of this fraction of the handle radius.
PICKUP_WRIST_CORE_RADIUS_FRACTION = 0.12
PICKUP_WRIST_CORE_RADIUS_PX = 2  # When a color sample is saved without a handle radius.
PICKUP_XY_CORE_RADIUS_PX = 3  # Remove narrow strips at the native wrist resolution.
WRIST_XY_ALIGNMENT_PX = 3.0
WRIST_XY_MAX_MOVES = 8
WRIST_BACKLASH_PROBE_MM = 1.0
WRIST_COARSE_STEP_MM = 0.5
# Require repeated observations of one center at a settled arm pose.
PICKUP_SAMPLE_FRAMES = 7
PICKUP_MIN_STABLE_FRAMES = 3
PICKUP_CENTER_JITTER_PX = 3.0
WRIST_SETTLE_DISCARD_FRAMES = 4
# Keep the wrist XY mapping local to where it was taught.
WRIST_TEACH_RANGE_MM = 15.0
# Size and refresh interval for the teaching preview inside Robot Arm Control.
WRIST_PREVIEW_MAX_PX = 480
WRIST_PREVIEW_INTERVAL_MS = 100

# Optional extra tag placed flat near the work area for close-range wrist tracking.
WRIST_TAG_ID = 5
WRIST_TAG_MM = 20.0

# Height of the camera lens above the table, measured with a tape
CAMERA_HEIGHT_MM = 466.7

# Marker family of every tag (ArUco_Board_Tags.pdf)
ARUCO_DICTIONARY = "DICT_4X4_50"

# Board tags: black square size, and how far a measured tag may be from it after setup
BOARD_TAG_MM = 50.0
BOARD_TAG_TOLERANCE_MM = 4.0
# A larger subpixel window can pull a corner toward tape near a board tag.
OVERHEAD_CORNER_REFINEMENT_PX = 3

# The installed board measures 173 mm across all three cells.
GRID_CELLS = 3
CELL_MM = 173.0 / GRID_CELLS

# Tag on top of the gripper
GRIPPER_TAG_ID = 4

# Black square size of the gripper tag, measured
GRIPPER_TAG_MM = 36.0

# Measured: from the gripper tag's surface to the middle of the effector (the point between
# the jaws that the arm positions), along the gripper with the jaws closed on a piece. Tag top
# 171 mm above the table, middle of the jaw pad contact 12 mm above it.
TAG_TO_EFFECTOR_MM = 159.0
# Grip-point coordinates measured with the current tag mount at a stationary
# 60 mm grip height. X is right and Y is up on the printed tag. Z points out
# of the printed face. Remeasure after changing the tag mount or gripper.
TAG_GRIP_OFFSET_MM = (15.0, -4.1, -159.9)
GRIPPER_TAG_MAX_REPROJECTION_PX = 1.25
GRIPPER_TAG_AMBIGUITY_PX = 0.15
GRIPPER_TAG_AMBIGUITY_MM = 8.0

# Board placement in the arm frame of robot/kinematics.py (x forward, y left, mm):
# centre of the middle cell, and the directions of the board axes.
# Measured after the first run: board centre 150 mm from the base axis, straight ahead, so the
# rows are at 90, 150 and 210 mm. scripts/calibrate_kinematics.py can refine this from the camera.
BOARD_CENTER_ARM_MM = (150.0, 0.0)
BOARD_X_IN_ARM = (0.0, -1.0)    # board x (tag 0 -> tag 1) points to the arm's right
BOARD_Y_IN_ARM = (-1.0, 0.0)    # board y (tag 0 -> tag 2) points toward the base

# Board tracking
MIN_BOARD_TAGS = 2              # fewer visible tags: keep the last good board position
MAX_REPROJECTION_PX = 4.0       # reject a board fit whose tag corners land further off than this
BOARD_MOVED_PX = 10.0           # report a board move when its centre shifts more than this

# Overhead approach at a verified hover. Measure again after every correction.
# Below this overhead error, a rough position estimate cannot guide a useful move.
APPROACH_MIN_ERROR_MM = 1.0
APPROACH_STEP_MM = 4.0
APPROACH_GAIN = 0.6
APPROACH_MAX_MOVES = 15
APPROACH_RANGE_MM = 60.0
APPROACH_TARGET_DRIFT_MM = 5.0
APPROACH_HEIGHT_TOLERANCE_MM = 15.0
# Limit the physical tilt estimated from tag 4 during overhead tracking.
APPROACH_MAX_TAG_TILT_DEG = 25.0
