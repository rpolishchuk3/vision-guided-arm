"""Arm geometry, in millimeters, and the horizontal joint reference."""

# Measured axis centre to axis centre
BASE_HEIGHT_MM = 115        # table to the shoulder axis
SHOULDER_OFFSET_MM = 0      # the shoulder axis is directly above the base axis
UPPER_ARM_MM = 110          # shoulder axis to elbow axis
FOREARM_MM = 100            # elbow axis to wrist pitch axis
# Wrist pitch axis to the grip point, measured with the gripper pointing down on a real grasp:
# wrist axis 125 mm above the table, middle of the jaw pad contact on the cylinder 12 mm above it
TOOL_MM = 113
# Sideways offset of the grip point from the arm plane (the vertical plane through the base axis
# along the base heading), measured on the hardware. Positive means the grip point is to the
# RIGHT of the arm plane, looking from the base outward along the arm. The wrist roll is fixed, so
# the offset is always perpendicular to the base heading. Measured, never fitted.
LATERAL_TCP_OFFSET_MM = 10.3

JOINTS = (1, 2, 3, 4, 5)
# Pulses of the reference pose, where every kinematic angle is zero: base aimed at +x (the board
# centre), upper arm, forearm and gripper all in one horizontal line. robot/kinematics.py turns a
# pulse into an angle with the joint's calibration curve and subtracts the curve's angle at this
# reference pulse, so only angle differences from the curve are used and its absolute labels do not
# matter. Measured in the straight-up pose (upper arm and forearm vertical, gripper in line):
# base 1400 aims at the board centre. The shoulder curve puts 180 degrees (horizontal) at 430 and
# 90 degrees at 1390, matching the 1400 measured vertical within 1 degree. The elbow is straight at
# 1500 and the wrist is in line with the forearm at 1500. The roll zero, 2031 us, is above the
# wrist roll firmware limit of 1500 us, so the kinematic roll range is negative.
REFERENCE_PWM = {1: 1400, 2: 430, 3: 1500, 4: 1500, 5: 2031}
JOINT_DIRECTION = {
    1: 1,
    2: -1,
    3: -1,
    4: -1,
    5: 1,
}

# Margin above z = 0 for the modeled link centerlines and TCP.
TABLE_CLEARANCE_MM = 10
