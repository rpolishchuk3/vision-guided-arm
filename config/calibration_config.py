"""Settings for scripts/calibrate_kinematics.py, the camera-based kinematic calibration.
Lengths in mm, angles in degrees, times in seconds."""

from config.geometry_config import TOOL_MM
from config.vision_config import CELL_MM, TAG_TO_EFFECTOR_MM

# Step 1: where the wrist tag sits on the arm

# Signed distance from S4 toward the back of the tool along the gripper axis. The tag and TCP
# are assumed to lie on this axis. A negative value places the tag on the TCP side of S4.
TAG_ABOVE_WRIST_MM = TAG_TO_EFFECTOR_MM - TOOL_MM

# Step 2: poses

# Lowest grip point height of any calibration pose. The hover-only run with the measured model
# still went too low, so the poses stay high until the model is corrected.
MIN_POSE_Z_MM = 100.0

# Poses to measure, written as (board x, board y) in cells and the grip point height in mm, then
# turned into board mm with CELL_MM below. Board axes: x from tag 0 toward tag 1, y from tag 0
# toward tag 2 (toward the base). 0.5 is the middle of the first cell, 1.5 the board centre, 3.0
# the far grid edge. Vary reach and height within the measured PWM ranges and the tilt limit to
# separate joint offsets from sag.
FIT_POSES_CELLS = (
    (1.5, 1.5, 130.0),      # centre, high
    (0.5, 1.0, 130.0),      # between far and middle row, left
    (2.5, 1.0, 120.0),      # between far and middle row, right
    (1.5, 0.5, 125.0),      # far row, centre
    (0.5, 0.5, 100.0),      # far row, left, low: most stretched out
    (2.5, 0.5, 125.0),      # far row, right, high
    (0.5, 1.8, 120.0),      # between middle and near row, left. Row 2.0 puts S4 past its calibration
    (2.5, 1.8, 100.0),      # between middle and near row, right, low
    (1.5, 1.5, 105.0),      # centre, low
    (0.5, 1.5, 110.0),      # middle row, left
    (2.5, 1.5, 125.0),      # middle row, right, high
    (1.5, 1.0, 100.0),      # between far and middle row, centre, low
)

# Poses that are not used in the fit, only to check it afterwards, in the same units
VALIDATION_POSES_CELLS = (
    (1.0, 1.5, 130.0),
    (2.0, 0.75, 110.0),
    (2.0, 1.65, 120.0),     # 1.65 rows keeps S4 inside its calibration with the board at 139 mm
    (1.0, 1.65, 105.0),
)


def poses_in_board_mm(poses_in_cells):
    """(board x, board y, height) in mm from poses written in cells, so the poses follow CELL_MM."""

    poses = []
    for x_cells, y_cells, height in poses_in_cells:
        poses.append((x_cells * CELL_MM, y_cells * CELL_MM, height))
    return tuple(poses)


FIT_POSES = poses_in_board_mm(FIT_POSES_CELLS)
VALIDATION_POSES = poses_in_board_mm(VALIDATION_POSES_CELLS)

# The pitch of each pose is chosen as close to straight down as possible while every joint stays
# inside its measured calibration points. The gripper may lean at most this far from vertical,
# so the tag still faces the overhead camera.
MAX_POSE_TILT_DEG = 35.0

# Visiting order: poses are visited from high to low, so a large model error shows up before the
# arm comes near the board. The next pose is the nearest among those at most this much lower
# than the highest pose left.
VISIT_HEIGHT_BAND_MM = 20.0

# Step 3: measuring

# Wait after each move before measuring, so the arm stops swaying
SETTLE_S = 1.5

# Frames thrown away after settling, because cameras buffer a few old frames
FLUSH_FRAMES = 8

# Tag measurements averaged per pose
SAMPLES_PER_POSE = 20

# Give up on a pose after this many frames without enough tag measurements
MAX_FRAMES_PER_POSE = 120

# A pose counts only with at least this many samples left after removing outliers
MIN_SAMPLES_PER_POSE = 10

# Stop and ask before going on when the tag is measured this much lower than the model predicts.
# Later poses go down to MIN_POSE_Z_MM, so a large error could bring the gripper near the handles.
STOP_LOW_BY_MM = 25.0

# Hold and ask before going on when the grip point, estimated from the measured tag height and
# tilt, is lower than this above the table. Above the 20 mm handles with a margin.
MIN_MEASURED_GRIP_Z_MM = 50.0

# Suggest a bigger wrist tag when the height of the samples scatters more than this on average
HEIGHT_SPREAD_WARN_MM = 2.0

# Samples whose position is further than this from the per-pose median are dropped as outliers
OUTLIER_MM = 5.0

# Samples whose height is further than this from the per-pose median are dropped too. Height
# comes from the apparent tag size, so it scatters more than the position.
HEIGHT_OUTLIER_MM = 15.0

# Samples whose tag tilt points further than this from the per-pose median direction are dropped.
# A small tag seen almost face on sometimes gives the mirrored tilt for a frame.
AXIS_OUTLIER_DEG = 10.0

# Step 4: fitting

# Weight of the height error relative to x and y. The 18 mm tag gives height from its apparent
# size, which is much noisier than its position in the image.
HEIGHT_WEIGHT = 0.3

# Expected scatter of one averaged tag position. Errors are divided by it, so it sets how much
# the measurements count against the priors below.
MEASUREMENT_NOISE_MM = 1.5

# Expected error of one averaged gripper pitch from the tag's tilt. Pitch errors are divided by
# it, the same way position errors are divided by MEASUREMENT_NOISE_MM.
PITCH_NOISE_DEG = 2.0

# Priors: how far each fitted value is expected to be from the measured model, as one standard
# deviation. They keep values the data cannot separate (for example the S4 offset and a shift
# of the board) near the measured model instead of drifting apart. The offset prior is wide
# because the first run suggested offsets of 20 to 30 degrees, and in simulation a 10 degree
# prior pulled such offsets back enough to leave 9 mm at the cells.
OFFSET_PRIOR_DEG = 30.0
LINK_PRIOR_MM = 5.0
BOARD_PRIOR_MM = 10.0

# Prior for sag, in degrees of droop per 100 mm of horizontal reach from the joint to the wrist.
# 5 allows about 10 degrees at the shoulder with the arm stretched out over the far row.
SAG_PRIOR_DEG_PER_100MM = 5.0

# Report two fitted values as hard to tell apart when their correlation is above this
CORRELATION_WARN = 0.95

# Levenberg-Marquardt iterations, starting damping, the step used for numerical derivatives,
# and the parameter change below which the fit stops
FIT_ITERATIONS = 50
FIT_DAMPING = 1e-3
FIT_STEP = 1e-4
FIT_TOLERANCE = 1e-6

# Step 5: files

# Correction applied by robot/kinematics.py, inside config/
CORRECTION_FILE = "kinematic_correction.json"

# Raw measurements, one file per run, relative to the repository root
DATA_FOLDER = "data/kinematic_calibration"

# Step 6: taught points (scripts/teach_points.py)

# Cartesian jog steps, chosen with keys 1, 2 and 3, and the gripper pitch step used with each
TEACH_STEPS_MM = (10.0, 5.0, 1.0)
TEACH_PITCH_STEPS_DEG = (5.0, 2.0, 1.0)

# The jog refuses a pitch further than this from straight down
TEACH_MAX_TILT_DEG = 45.0

# The jog refuses a step that turns any joint by more than this, which would mean the IK jumped
# to another branch and the arm would swing instead of stepping
TEACH_MAX_JOINT_STEP_DEG = 15.0

# Cells to teach, in the suggested order: the corners, the centre, then the edge middles if
# they are reachable. (row, col) as in vision/board.py.
TEACH_CELLS = ((0, 0), (0, 2), (2, 0), (2, 2), (1, 1), (1, 0), (0, 1), (2, 1), (1, 2))

# Model height of the grip point when the jog moves above the next cell by itself. 130 mm was
# out of reach over cell (2, 1) once the board moved to 139 mm, so 120 mm.
TEACH_APPROACH_Z_MM = 120.0

# A saved taught run whose cell centres imply a cell size further than this from CELL_MM was
# taught with another layout (the first runs used 60 mm cells), so loading it converts it.
TEACH_CELL_SIZE_TOLERANCE_MM = 0.5

# After the space key holds the arm, wait this long for the bridge's reply, which reports the
# pulses where the joints stopped. The next jog step starts from them.
TEACH_HOLD_WAIT_S = 0.3

# Fewest taught points the fits accept
TEACH_MIN_POINTS = 4

# How far the taught point can be from the true one: lining the grip point up over the cell dot
# by eye, and reading the height with a ruler. They weigh the errors in the fit.
TEACH_POSITION_NOISE_MM = 2.0
TEACH_HEIGHT_NOISE_MM = 1.0

# Typed heights outside this range are refused as typing mistakes
TEACH_HEIGHT_RANGE_MM = (3.0, 120.0)

# Frames of tag 4 averaged at each taught point, and the most frames read to get them
TEACH_TAG_SAMPLES = 30
TEACH_TAG_MAX_FRAMES = 150

# Raw taught points, one file per run, relative to the repository root
TEACH_DATA_FOLDER = "data/teach_points"

# Step 7: sanity checks on a fitted correction

# A fit outside these is physically implausible for this arm: it means the model has a structural
# error the fit bent the values to absorb. Saving such a fit needs a typed confirmation. The
# first taught run fitted -80 degrees at the shoulder and -22 degrees per 100 mm of sag, and the
# corrected model then put the park pose below the table.
MAX_PLAUSIBLE_OFFSET_DEG = 20.0
MAX_PLAUSIBLE_SAG_DEG_PER_100MM = 4.0
MAX_PLAUSIBLE_LINK_CHANGE_MM = 10.0

# Every saved correction is checked at the park pulses before use. A correction that puts any
# joint or the grip point below the table clearance there is refused. One that moves the park
# grip point further than this from the uncorrected model gets a warning.
PARK_MAX_SHIFT_MM = 50.0
