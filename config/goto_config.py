"""Settings for scripts/goto_point.py: move the grip point to a typed or clicked point, then correct
the position with the overhead camera. Lengths in mm, angles in degrees, times in seconds."""

from config.vision_config import TAG_TO_EFFECTOR_MM

# Step 1: targets

# Height of the paper above the table in the arm frame. The board is printed paper lying on the
# table, so its surface is at the table height.
BOARD_SURFACE_Z_MM = 0.0

# Grip point height above the board when a target is given as a cell or a click. "h 40" in the
# terminal changes it for the following targets.
DEFAULT_HEIGHT_MM = 60.0

# Heights "h" accepts. The orange handles reach 20 mm, so below 35 mm the jaws could hit one.
MIN_HEIGHT_MM = 35.0
MAX_HEIGHT_MM = 150.0

# Step 2: the open-loop move

# The gripper points as close to straight down as it can, and at most this far from vertical.
# The pitch closest to straight down that keeps every joint inside its measured calibration
# points wins, otherwise the closest reachable one.
PREFERRED_PITCH_DEG = -90.0
MAX_TILT_DEG = 35.0

# Step 3: the closed-loop correction (position-based visual servoing)

# Each correction adds this fraction of the measured error to the commanded point
GAIN = 0.5

# The height error is multiplied by this before the gain. The tag height comes from the apparent
# size of an 18 mm tag and scatters more than its position, so height is corrected more slowly.
Z_WEIGHT = 0.3

# Converged when the horizontal error is below this
XY_TOLERANCE_MM = 5.0

# At most this many correction moves per target
MAX_ITERATIONS = 6

# A correction step longer than this holds the arm and asks first. A step this large means the
# measurement or the model is badly off.
MAX_STEP_MM = 30.0

# Wait this long after a move before measuring, so the arm stops swinging
SETTLE_S = 0.6

# Frames of tag 4 averaged per measurement (the median of each coordinate), and the most frames
# read to get them before the tag counts as not visible
MEASURE_FRAMES = 15
MEASURE_MAX_FRAMES = 60

# Warn when the tag centre scatters more than this over the averaged frames
MEASURE_SPREAD_WARN_MM = 3.0

# Step 4: from the tag centre to the grip point

# The grip point is the averaged tag 4 centre plus a fixed offset in the arm frame. It is fitted
# from the taught points in this folder (grip point measured with a ruler over a cell centre, and
# the tag pose seen at the same time). The tag's measured tilt is not used: its bias moved the
# estimate by 18 mm RMS on the taught points, the fixed offset leaves about 8.5 mm held out.
TEACH_DATA_FOLDER = "data/teach_points"

# Fewest taught points with a tag needed to fit the offset
MIN_OFFSET_POINTS = 3

# Offset used when there are no taught points: the grip point straight below the tag centre
DEFAULT_TAG_TO_GRIP_MM = (0.0, 0.0, -TAG_TO_EFFECTOR_MM)

# Step 5: training and the correction table

# --train visits every cell centre at these heights above the board
TRAIN_HEIGHTS_MM = (60.0, 90.0)

# Converged moves are appended here, one JSON line each, one file per run
DATA_FOLDER = "data/goto_points"

# Correction table written by --train, in config/
TABLE_FILE = "goto_correction.json"

# Table entries closer together than this in height belong to the same layer
TABLE_LAYER_TOLERANCE_MM = 5.0

# How many recent clicks stay drawn on the goto_point camera image
CLICK_MARKS_SHOWN = 3
