"""Arm geometry, in millimeters, and the horizontal joint reference."""

# Measured axis centre to axis centre
BASE_HEIGHT_MM = 116        # table to the shoulder axis
SHOULDER_OFFSET_MM = 0      # the shoulder axis is directly above the base axis
UPPER_ARM_MM = 104          # shoulder axis to elbow axis
FOREARM_MM = 100            # elbow axis to wrist pitch axis
# Centre of the S4 wrist-pitch axis to the middle of the gripper pads (TCP).
TOOL_MM = 166
# Sideways offset of the grip point from the arm plane (the vertical plane through the base axis
# along the base heading), measured on the hardware. Positive means the grip point is to the
# RIGHT of the arm plane, looking from the base outward along the arm. The wrist roll is fixed, so
# the offset is always perpendicular to the base heading. Measured, never fitted.
LATERAL_TCP_OFFSET_MM = 10.3

# Experimental TCP height correction measured in the center column at pitch -75°, roll -88.4°,
# S6 1564 µs and zero hand-taught offsets. Keys are TCP X in the arm frame, not radial reach.
# Between rows interpolate linearly. Beyond the measured range hold the nearest endpoint.
Z_COMPENSATION_ENABLED = True
Z_COMPENSATION_BY_ROW_MM = {81: 0.0, 139: 4.0, 197: 17.0}

# Joint angle offsets in degrees. FK subtracts these offsets from the reference-relative angles.
# S1 is from the hand-taught centre point (data/teach_points/run-20261206-171952.json).
# S2 uses measured elbow heights of 199 mm at 1115 us and 214 mm at 1300 us.
# At S2 1300 us and S3 1081 us, the gripper pitched down 58 degrees at S4 2384 us
# and 50 degrees at 2300 us. Both readings give the same provisional S4 offset.
# HAND_TAUGHT_JOINT_OFFSETS_DEG = {
#     1: 6.448,       # base, the jaws landed to the right
#     2: 11.2,        # shoulder
#     3: 0.0,         # elbow, reset after the remount
#     4: -11.3,       # wrist pitch
#     5: 0.0,         # wrist roll is never changed
# }
HAND_TAUGHT_JOINT_OFFSETS_DEG = {
    1: 0.0,
    2: 0.0,
    3: 0.0,
    4: 0.0,
    5: 0.0,
}

JOINTS = (1, 2, 3, 4, 5)
# Pulses of the reference pose, where every kinematic angle is zero: base aimed at +x (the board
# centre), upper arm, forearm and gripper all in one horizontal line. robot/kinematics.py turns a
# pulse into an angle with the joint's calibration curve and subtracts the curve's angle at this
# reference pulse, so only angle differences from the curve are used and its absolute labels do not
# matter. Measured in the straight-up pose (upper arm and forearm vertical, gripper in line):
# base 1400 aims at the board centre. The shoulder curve puts 180 degrees (horizontal) at 430 and
# 90 degrees at 1390, matching the 1400 measured vertical within 1 degree. After remounting S3,
# the elbow is approximately straight at 500 us. The wrist is in line with the forearm at 1500 us.
# The 2031 us roll zero is above the firmware limit of 1500 us, so the kinematic roll range is negative.
REFERENCE_PWM = {1: 1400, 2: 430, 3: 500, 4: 1500, 5: 2031}
JOINT_DIRECTION = {
    1: 1,
    2: -1,
    3: -1,
    4: -1,
    5: 1,
}

# Margin above z = 0 for the modeled link centerlines and TCP.
TABLE_CLEARANCE_MM = 10
