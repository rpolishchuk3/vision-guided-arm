"""Pick-and-place and gripper settings. Lengths in mm (arm frame, z up from the table),
angles in degrees, times in seconds, pulses in microseconds."""

# Step 1: piece geometry, measured with calipers

# Top of the orange cylinder handle above the table
HANDLE_TOP_MM = 20.0

# Bottom of the usable cylinder, where it meets the X body or the O bar
HANDLE_BOTTOM_MM = 8.0

# Diameter of the orange cylinder
HANDLE_DIAMETER_MM = 13.0

# Width of the orange bar across the O. Wider than the cylinder, so the jaws always land on it.
O_BAR_WIDTH_MM = 14.0

# Thickness of the X body
X_BODY_MM = 8.0

# Step 2: grasp heights

# Distance from the grip point (the TCP of robot/kinematics.py) down to the lowest point of the
# jaw fingertips, along the gripper. Measured on a real grasp: the middle of the pad contact is
# 12 mm above the table and the fingertips rest on the X top at about 8 mm.
GRIP_POINT_TO_FINGERTIP_MM = 4.0

# Lowest height the fingertips may reach. Just above the 8 mm X body and O bar, so they never
# press on the piece itself.
FINGERTIP_MIN_Z_MM = 9.0

# Grip point height when grasping, 13 mm. With the gripper pointing down this puts the fingertips
# at FINGERTIP_MIN_Z_MM, just above the X top, and the pads on the lower part of the cylinder as
# in the measured grasp. A tilted gripper raises the fingertips slightly, which only adds margin.
GRASP_Z_MM = FINGERTIP_MIN_Z_MM + GRIP_POINT_TO_FINGERTIP_MM

# Release the piece with its lowest edge this far above the table, so it drops onto the table
# instead of being pushed into it. With a flat piece the grip point is then at GRASP_Z_MM + 2.
PLACE_DROP_MM = 2.0

# PLACEHOLDER: distance from the handle axis to the furthest edge of a piece (O outer radius, or
# the tip of an X arm), estimated at about 23 mm from the photos. Measure it. A piece that hangs
# tilted at the target is released higher by this radius times sin(tilt).
PIECE_RADIUS_MM = 23.0

# Warn when a piece will hang more than this far off flat at release
PIECE_TILT_WARN_DEG = 5.0

# SAFETY: added to every grasp, release and hover height until the arm is calibrated. The first
# real run scraped the board, and a --hover-only run with 40 mm was still too low. Set to 0 only
# after scripts/teach_points.py (or calibrate_kinematics.py) has been run and a --hover-only run
# lands on the cell centres.
# TEMPORARY margin from the runs with the old geometry. Verify the real approach height with
# the corrected geometry and joint angles before reducing it.
DESCENT_SAFETY_OFFSET_MM = 100.0

# Every descent is at least this long. When the safety offset lifts the grasp close to the hover
# height, the hover point is raised instead so the final approach is still a vertical descent.
MIN_DESCENT_MM = 15.0

# Step 3: heights for moving around

# Preferred hover height above a cell, where every descent with a fixed pitch starts and every
# lift ends. DESCENT_SAFETY_OFFSET_MM is added to it by the planner. While carrying, the piece
# bottom hangs GRASP_Z_MM below the grip point, so at 55 mm it is 42 mm above the table.
HOVER_Z_MM = 55.0

# Lowest hover height the planner may fall back to before tilting the gripper, also raised by
# DESCENT_SAFETY_OFFSET_MM. The staged transit reaches the hover point straight down, so a low
# hover only shortens the fixed-pitch part of the descent. It keeps at least MIN_DESCENT_MM.
HOVER_Z_MIN_MM = 30.0

# How much the planner lowers the hover height per attempt
HOVER_Z_STEP_MM = 5.0

# Extra clearance between a carried piece and the tops of the other handles
TRANSIT_MARGIN_MM = 10.0

# Lowest grip point height allowed while moving over the board, except during the final
# descent and lift. Keeps a carried piece above the other handles.
TRANSIT_MIN_Z_MM = HANDLE_TOP_MM + GRASP_Z_MM + TRANSIT_MARGIN_MM

# How far beyond the printed grid the transit height rule still applies, because pieces can
# hang over the cell edges
BOARD_KEEPOUT_MARGIN_MM = 30.0

# Pose to wait in above the board centre, between moves and before parking. At 120 mm with the
# measured 166 mm tool, a -60 degree pitch keeps the wrist inside its measured PWM range.
READY_BOARD_MM = (90.0, 90.0)
READY_Z_MM = 120.0
READY_PITCH_DEG = -60.0

# Staged transit: every move between two points rises straight up to the travel height, crosses
# at that height, and comes straight down. Never sideways near the board.
TRAVEL_Z_MM = 150.0

# When the whole path does not fit at TRAVEL_Z_MM, the travel height is lowered by this much per
# attempt, but never below the start, the target or TRANSIT_MIN_Z_MM
TRAVEL_Z_STEP_MM = 5.0

# Straight down only reaches about 120 mm above the middle row, so at the travel height the
# gripper may tilt up to this far from vertical. It turns gradually during the rise and descent.
TRAVEL_MAX_TILT_DEG = 45.0

# Length of one Cartesian step of a transit, and the largest pitch or roll change per step.
# Each step is one synchronized joint move, short enough that it cannot dip noticeably.
TRANSIT_STEP_MM = 10.0
TRANSIT_ANGLE_STEP_DEG = 5.0

# Step 4: gripper orientation

# Preferred pitch: the gripper pointing straight down
PREFERRED_PITCH_DEG = -90.0

# The planner tilts the gripper up to this far from straight down when a cell is out of reach.
# Negative offsets lean the fingertips toward the base (near row), positive away (far row).
MAX_TILT_DEG = 25.0

# Tilt search step
TILT_STEP_DEG = 1.0

# Reject poses with the elbow almost straight. Near full extension, small target errors need
# large joint changes, and the arm cannot correct outward.
MIN_ELBOW_BEND_DEG = 15.0

# PLACEHOLDER: kinematic wrist roll (S5 angle, see Cartesian control) at which the jaws close
# across the arm's vertical plane, that is left and right as seen from the base. With the jaws
# in that orientation a tilted gripper keeps both fingertips at the same height. Set roll to a
# few values in the GUI, watch the jaws, and replace this value. With wrist roll limited to
# 1500 us the reachable kinematic roll is only about -131 to -45.5 degrees. When no roll in that
# range closes the jaws across the arm, the planner uses the closest one and raises the grasp.
JAWS_ACROSS_ARM_ROLL_DEG = 0.0

# PLACEHOLDER: sideways distance from the gripper axis to the outer edge of a fingertip with the
# jaws at the release pulse (1800 us). Measure it. A tilted gripper whose jaws close in the tilt
# plane lowers one fingertip by this distance times sin(tilt).
JAW_HALF_SPAN_MM = 12.0

# The grasp is raised to keep the fingertips at FINGERTIP_MIN_Z_MM when a misaligned roll lowers
# one of them. Beyond this raise the pads would barely reach the 8 to 20 mm cylinder, so the
# planner tries another pitch or roll instead.
MAX_GRASP_RAISE_MM = 4.0

# Step 5: descents

# The firmware interpolates joints, not straight lines, so a long descent can drift sideways.
# Descents and lifts are split into steps no longer than this.
DESCENT_STEP_MM = 10.0

# Warn when a pose puts the gripper this close to the base axis below shoulder height.
# Only the table is modelled by the path check, so this is a warning for the person watching.
# The near row is at exactly 90 mm, so the limit is above that to always flag it.
BASE_WARN_RADIUS_MM = 100.0

# Step 6: gripper behaviour

# Where grip(), release() and the calibration tool store the gripper pulses
GRIPPER_CALIBRATION_FILE = "gripper_calibration.json"

# Calibration tool: default pulse step, and how far past "touching" the firm grip is suggested
GRIPPER_STEP_US = 10
FIRM_PAST_TOUCH_US = 40

# After closing to the firm grip, wait this long, then back off to reduce stall current
GRIP_SETTLE_S = 0.4

# How far grip() backs off from the firm pulse toward "touching" to hold the piece. The hold
# pulse never goes past "touching", so the jaws keep squeezing.
GRIP_HOLD_BACKOFF_US = 15

# Wait after opening the jaws before lifting, so the piece is free
RELEASE_SETTLE_S = 0.3

# Wait after reaching a grasp or place pose before moving the gripper, so the arm stops swaying
ARM_SETTLE_S = 0.4

# Step 7: communication timeouts

# Waiting for the ESP32 handshake. robot/client.py gives up after 30 s by itself.
CONNECT_TIMEOUT_S = 35.0

# Waiting for an enable command to be confirmed
ENABLE_TIMEOUT_S = 3.0

# Waiting for one synchronized move, gripper move or park to finish
MOVE_TIMEOUT_S = 20.0

# Pause between serial polls while waiting
POLL_INTERVAL_S = 0.01

# Wrist camera alignment stays near the taught hover. Distances are in mm and angles in degrees.
WRIST_JOG_STEP_MM = 0.5
WRIST_JOG_MAX_MM = 2.0
WRIST_ALIGN_RADIUS_MM = 15.0
WRIST_ALIGN_HOVER_TOLERANCE_MM = 1.0
WRIST_ALIGN_ANGLE_TOLERANCE_DEG = 1.0

# Reobserve the wrist target after each correction and stop when centered or out of steps.
WRIST_ALIGN_SETTLE_MS = 350
WRIST_ALIGN_TOLERANCE_PX = 3.0
WRIST_ALIGN_MAX_STEPS = 8
WRIST_ALIGN_GAIN = 0.5
