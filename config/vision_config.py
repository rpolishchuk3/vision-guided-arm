"""Camera, ArUco tag and board settings for the vision code. Lengths in millimetres."""

# OpenCV index of the overhead FireWire camera.
CAMERA_INDEX = 300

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
WRIST_HOVER_XY_ALIGNMENT_PX = 10.0
WRIST_LOWER_XY_ALIGNMENT_PX = 4.0
# Lower retains the original limits. Hover can recover from an earlier overhead handoff.
WRIST_XY_MAX_MOVES = 8
WRIST_HOVER_XY_MAX_MOVES = 35
WRIST_HOVER_XY_RANGE_MM = 60.0
# Check the effective servo pulses for small, fixed-base corrections.
WRIST_XY_FINE_MOVE_MM = 1.0
# Search neighboring PCA9685 ticks on the shoulder, elbow and wrist pitch for fine alignment.
WRIST_XY_FINE_TICK_RADIUS = (2, 2, 1)
WRIST_BACKLASH_PROBE_MM = 1.0
WRIST_COARSE_STEP_MM = 0.5
# Require repeated observations of one center at a settled arm pose.
PICKUP_SAMPLE_FRAMES = 7
PICKUP_MIN_STABLE_FRAMES = 3
PICKUP_CENTER_JITTER_PX = 3.0
# Below this fraction of the last clear area, verify the visible rim before using a center.
WRIST_OCCLUSION_AREA_FRACTION = 0.80
# Match the centered Teach silhouette only in its local pickup neighborhood.
WRIST_TEACH_VIEW_MAX_ERROR_PX = 25.0
WRIST_TEACH_VIEW_MIN_SIZE_FRACTION = 0.90
WRIST_TEACH_VIEW_MIN_MASK_IOU = 0.85
# Expected shape of an unobscured handle and minimum support for a reconstructed rim.
WRIST_RIM_MIN_AXIS_RATIO = 0.65
WRIST_CLEAR_RIM_SUPPORT = (0.875, 0.85)  # angular coverage, contour inlier fraction
WRIST_CLEAR_RIM_AREA_RATIO = (0.88, 1.12)  # visible area divided by fitted ellipse area
WRIST_RIM_CUT_LENGTH_FRACTION = 0.45
# A reconstructed wrist rim must span at least this fraction of its full angle.
WRIST_OCCLUDED_RIM_MIN_ARC_FRACTION = 0.625
WRIST_OCCLUDED_RIM_MIN_INLIER_FRACTION = 0.55
WRIST_OCCLUDED_RIM_AREA_RATIO = (0.55, 1.05)
# A reconstructed rim should still match the last clear handle size at this height.
WRIST_OCCLUDED_RIM_MIN_AREA_FRACTION = 0.90
# Large increases stop immediately. Smaller confirmed increases use the retry policy.
WRIST_XY_STOP_INCREASE_PX = 15.0
WRIST_XY_MAX_CONSECUTIVE_INCREASES = 3
WRIST_SETTLE_DISCARD_FRAMES = 8
# Keep the existing delay for Teach jogs. XY alignment starts sampling sooner after sync done.
WRIST_SETTLE_MS = 1000
WRIST_XY_POST_SYNC_SETTLE_MS = 500
WRIST_XY_SETTLE_RETRIES = 2
WRIST_XY_CONFIRM_MS = 1500
# An individual frame series can be stable while the arm is still creeping.
WRIST_XY_SETTLE_WINDOWS = 2
WRIST_HOVER_XY_SETTLE_SPREAD_PX = 5.0
WRIST_LOWER_XY_SETTLE_SPREAD_PX = 3.0
WRIST_XY_SETTLE_POLL_MS = 200
WRIST_XY_SETTLE_TIMEOUT_MS = 6000
# Limit the taught-hover pick demo to its recorded pickup area.
WRIST_TEACH_RANGE_MM = 15.0
# Keep corrections local to each alignment and hand off only near the overhead target.
WRIST_XY_RANGE_MM = 15.0
# Size and refresh interval for the teaching preview inside Robot Arm Control.
WRIST_PREVIEW_MAX_PX = 480
WRIST_PREVIEW_INTERVAL_MS = 100

# Diagnostic-only ellipse detector. Sizes are relative to the shorter image side.
WRIST_ELLIPSE_GRIPPER_US = 1100
WRIST_ELLIPSE_DIAMETER_FRACTION = (0.08, 0.60)
WRIST_ELLIPSE_MIN_AXIS_RATIO = 0.68
WRIST_ELLIPSE_EDGE_MARGIN_PX = 4
WRIST_ELLIPSE_INLIER_DISTANCE_PX = 2.0
WRIST_ELLIPSE_MIN_ARC_FRACTION = 0.50
WRIST_ELLIPSE_MIN_VISIBLE_IOU = 0.80
# Native wrist-image radius measured at Hover Z = 60 mm.
WRIST_CIRCLE_HOVER_RADIUS_PX = 62.5
WRIST_CIRCLE_HOVER_RADIUS_RANGE_PX = (57.0, 68.0)
# Native wrist-image radius measured at Lower Z = 35 mm.
WRIST_CIRCLE_LOWER_RADIUS_PX = 77.5
WRIST_CIRCLE_LOWER_RADIUS_RANGE_PX = (70.0, 85.0)
# Use the same height tolerance as the taught wrist pose check.
WRIST_CIRCLE_HEIGHT_TOLERANCE_MM = 1.0
# Radius calibration needs a clear rim and agreeing stationary observations.
WRIST_CIRCLE_CALIBRATION_MIN_ARC = 0.95
WRIST_CIRCLE_CALIBRATION_MIN_IOU = 0.90
WRIST_CIRCLE_CALIBRATION_MAX_RADIUS_SPREAD_PX = 2.0

# Optional extra tag placed flat near the work area for close-range wrist tracking.
WRIST_TAG_ID = 5
WRIST_TAG_MM = 20.0

# Height of the camera lens above the table, measured with a tape
CAMERA_HEIGHT_MM = 558.0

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

# Legacy tag-to-grip distance used by the existing PnP approach.
TAG_TO_EFFECTOR_MM = 99.0
# Approximate axial measurements for Inspect Overhead Pose, in (S6 µs, mm).
# FK and its Z compensation refer to the closed measurement.
TAG_TO_TCP_OPEN = (1100, 150.0)
TAG_TO_TCP_CLOSED = (1564, 162.0)
# Experimental Tag 4 ray estimate, restricted to this Hover (Z, pitch, roll)
# and open S6 (pulse, axial distance). The heights are above the board at each FK X.
EMPIRICAL_OVERHEAD_HOVER = (60.0, -75.0, -88.4)
EMPIRICAL_OVERHEAD_OPEN = (1100, 145.0)
EMPIRICAL_OVERHEAD_PITCH_DEG = -85.3
EMPIRICAL_OVERHEAD_TAG_HEIGHT_BY_X_MM = {81: 215.0, 139: 210.0, 197: 209.0}
# Grip-point coordinates in tag 4's frame. X is right, Y is up on the printed tag,
# and Z comes out of the printed face. Verify this offset if the tag mount changes.
TAG_GRIP_OFFSET_MM = (0.0, 0.0, -TAG_TO_EFFECTOR_MM)
GRIPPER_TAG_MAX_REPROJECTION_PX = 1.25
GRIPPER_TAG_AMBIGUITY_PX = 0.15
GRIPPER_TAG_AMBIGUITY_MM = 8.0

# Board placement in the arm frame of robot/kinematics.py (x forward, y left, mm):
# centre of the middle cell, and the directions of the board axes.
# Measured again with the board printed at about 96.7 percent (58 mm cells): board centre 139 mm
# from the base axis, straight ahead, so the rows are at 81, 139 and 197 mm.
# scripts/calibrate_kinematics.py can refine this from the camera.
BOARD_CENTER_ARM_MM = (139.0,0)
BOARD_X_IN_ARM = (0.0, -1.0)    # board x (tag 0 -> tag 1) points to the arm's right
BOARD_Y_IN_ARM = (-1.0, 0.0)    # board y (tag 0 -> tag 2) points toward the base

# Board tracking
# Half-width of the overhead corner refinement window. A larger window can pull tag 4's
# corners toward nearby edges on the small printed marker and bias its estimated orientation.
OVERHEAD_CORNER_WINDOW_PX = 2
MIN_BOARD_TAGS = 2              # fewer visible tags: keep the last good board position
MAX_REPROJECTION_PX = 4.0       # reject a board fit whose tag corners land further off than this
BOARD_MOVED_PX = 10.0           # report a board move when its centre shifts more than this

# Overhead approach at a verified hover. Measure again after every correction.
# Below this overhead error, a rough position estimate cannot guide a useful move.
APPROACH_MIN_ERROR_MM = 1.0
EMPIRICAL_APPROACH_MIN_ERROR_MM = 5.0
APPROACH_STEP_MM = 4.0
APPROACH_GAIN = 0.6
APPROACH_MAX_MOVES = 15
APPROACH_RANGE_MM = 60.0
# Maximum wrist centroid error from Hover Teach before starting automatic XY alignment.
APPROACH_HANDOFF_MAX_ERROR_PX = 125.0
# Keep the overhead loop and its wrist acquisition at their existing cadence.
APPROACH_SETTLE_MS = 350
APPROACH_WRIST_DISCARD_FRAMES = 4
# Retry a brief loss of the overhead gripper tag while the arm holds position.
APPROACH_TAG_RETRIES = 4
# Stop if a visible piece shifts this far from the saved approach target.
APPROACH_TARGET_DRIFT_MM = 5.0
# A much smaller view of the handle can have a misleading centroid when the gripper occludes it.
APPROACH_VISIBLE_HANDLE_FRACTION = 0.8
APPROACH_HEIGHT_TOLERANCE_MM = 15.0
# Re-measure with the current kinematics before setting this to (model Z, pitch, roll,
# measured jaw height). None uses the current FK height for overhead validation.
APPROACH_HOVER_HEIGHT_REFERENCE = None
# Limit the physical tilt estimated from tag 4 during overhead tracking.
APPROACH_MAX_TAG_TILT_DEG = 25.0
# Allow for joint calibration and mounting error when comparing the tag normal with the wrist.
APPROACH_TAG_DIRECTION_TOLERANCE_DEG = 12.0
