"""Arm geometry, in millimeters, and the horizontal joint reference."""

BASE_HEIGHT_MM = 112
SHOULDER_OFFSET_MM = 0
UPPER_ARM_MM = 104
FOREARM_MM = 99
# Wrist pitch axis to the grip point between the jaws, measured with the gripper pointing down
TOOL_MM = 105

JOINTS = (1, 2, 3, 4, 5)
# Pulses of the straight horizontal arm, where every kinematic angle is zero. The elbow is
# straight at 1600 us, its measured 90 degree point (forearm in line with the upper arm).
# The roll zero, 2031 us, is above the wrist roll firmware limit of 1500 us, so the kinematic
# roll range is negative. That is fine: only differences from this reference matter.
REFERENCE_PWM = {1: 1500, 2: 497, 3: 1600, 4: 1500, 5: 2031}
JOINT_DIRECTION = {
    1: 1,
    2: -1,
    3: -1,
    4: -1,
    5: 1,
}

# Margin above z = 0 for the modeled link centerlines and TCP.
TABLE_CLEARANCE_MM = 10
