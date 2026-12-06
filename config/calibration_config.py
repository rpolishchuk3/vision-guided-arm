"""Settings for scripts/calibrate_kinematics.py, the camera-based kinematic calibration.
Lengths in mm, angles in degrees, times in seconds."""

from config.geometry_config import TOOL_MM
from config.vision_config import TAG_TO_EFFECTOR_MM

# Step 1: where the wrist tag sits on the arm

# Signed distance from S4 toward the back of the tool along the gripper axis. The tag and TCP
# are assumed to lie on this axis. A negative value places the tag on the TCP side of S4.
TAG_ABOVE_WRIST_MM = TAG_TO_EFFECTOR_MM - TOOL_MM

# Step 2: poses

# Lowest grip point height of any calibration pose. The first run went at least 15 mm lower than
# planned, so this keeps a margin even if the model is that wrong.
MIN_POSE_Z_MM = 60.0

# Poses to measure, as (board x, board y, grip point height, preferred pitch). Board mm: x from
# tag 0 toward tag 1, y from tag 0 toward tag 2 (toward the base), grid from 0 to 180. Spread
# over the board, at different heights and pitches, so each joint offset shows up differently.
FIT_POSES = (
    (90.0, 90.0, 110.0, -90.0),      # centre, high
    (30.0, 90.0, 80.0, -90.0),       # middle row, left
    (150.0, 90.0, 80.0, -90.0),      # middle row, right
    (60.0, 60.0, 100.0, -80.0),      # between far and middle, left
    (120.0, 120.0, 100.0, -95.0),    # between middle and near, right
    (90.0, 150.0, 90.0, -100.0),     # near row, centre
    (30.0, 150.0, 70.0, -100.0),     # near row, left
    (150.0, 150.0, 70.0, -100.0),    # near row, right
    (90.0, 30.0, 70.0, -75.0),       # far row, centre
    (30.0, 30.0, 65.0, -75.0),       # far row, left
    (150.0, 30.0, 65.0, -75.0),      # far row, right
    (90.0, 90.0, 70.0, -70.0),       # centre, low, tilted outward
)

# Poses that are not used in the fit, only to check it afterwards
VALIDATION_POSES = (
    (60.0, 120.0, 85.0, -90.0),
    (120.0, 60.0, 85.0, -85.0),
    (45.0, 90.0, 95.0, -95.0),
    (135.0, 75.0, 75.0, -90.0),
)

# Visiting order: poses are visited from high to low, so a large model error shows up before the
# arm comes near the board. The next pose is the nearest among those at most this much lower
# than the highest pose left.
VISIT_HEIGHT_BAND_MM = 10.0

# When a pose's preferred pitch is out of reach, try pitches up to this far from it
POSE_PITCH_SEARCH_DEG = 15.0

# Keep the tag facing the overhead camera: the gripper may lean at most this far from straight down
MAX_POSE_TILT_DEG = 35.0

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

# Suggest a bigger wrist tag when the height of the samples scatters more than this on average
HEIGHT_SPREAD_WARN_MM = 2.0

# Samples whose position is further than this from the per-pose median are dropped as outliers
OUTLIER_MM = 5.0

# Samples whose height is further than this from the per-pose median are dropped too. Height
# comes from the apparent tag size, so it scatters more than the position.
HEIGHT_OUTLIER_MM = 15.0

# Step 4: fitting

# Weight of the height error relative to x and y. The 18 mm tag gives height from its apparent
# size, which is much noisier than its position in the image.
HEIGHT_WEIGHT = 0.3

# Expected scatter of one averaged tag position. Errors are divided by it, so it sets how much
# the measurements count against the priors below.
MEASUREMENT_NOISE_MM = 1.5

# Priors: how far each fitted value is expected to be from the measured model, as one standard
# deviation. They keep values the data cannot separate (for example the S4 offset and a shift
# of the board) near the measured model instead of drifting apart. The offset prior is wide
# because the first run suggested offsets of 20 to 30 degrees, and in simulation a 10 degree
# prior pulled such offsets back enough to leave 9 mm at the cells.
OFFSET_PRIOR_DEG = 30.0
LINK_PRIOR_MM = 5.0
BOARD_PRIOR_MM = 10.0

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
