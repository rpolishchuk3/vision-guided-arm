"""Commissioning limits for overhead XYZ servoing. Angles are in degrees."""

GAIN = 0.5
DAMPING = 0.6                 # mm per degree
XY_TOLERANCE_MM = 3.0          # radial horizontal error
Z_TOLERANCE_MM = 4.0
MAX_JOINT_STEP_DEG = 2.0
# Reserve room for PWM rounding before enforcing the hard step limit.
COMMAND_STEP_FRACTION = 0.9
MAX_WRIST_STEP_DEG = 6.0
CALIBRATION_STEP_DEG = 1.5
SETTLE_S = 0.6
MAX_ITERATIONS = 18
MIN_JOINT_DISPLACEMENT_DEG = 0.1
CAMERA_NOISE_MM = 1.0
MAX_SAMPLE_SPREAD_MM = 4.0
DISCARD_FRAMES = 4
MEASUREMENT_FRAMES = 5
MIN_VALID_FRAMES = 3
MAX_CONDITION = 35.0
MAX_CONSECUTIVE_STALLS = 3
MAX_CONSECUTIVE_INCREASES = 3
MAX_TOTAL_JOINT_TRAVEL_DEG = 45.0
MAX_TARGET_DISTANCE_MM = 40.0  # One locally calibrated run.
MAX_MODEL_Z_ERROR_MM = 15.0
# Measured take-up for S1, S2, S3 in degrees. Zero requests no extra pulse.
BACKLASH_DEG = (0.0, 0.0, 0.0)
# Optional tighter absolute S1, S2, S3 angle bounds. Firmware and calibrated
# angle/PWM bounds in ArmKinematics apply independently.
JOINT_LIMITS_DEG = (None, None, None)
# Arm-frame X, Y, Z, with Z above the table. Verify these on the physical rig.
WORKSPACE_MM = ((75.0, 225.0), (-100.0, 100.0), (50.0, 145.0))
BOARD_SURFACE_Z_MM = 0.0
COMPENSATE_WRIST = True
WRIST_PITCH_DEG = -90.0
START_PITCH_TOLERANCE_DEG = 2.0
MAX_OBSERVED_TILT_DEG = 10.0
