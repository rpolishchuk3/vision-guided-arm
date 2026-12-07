import math
from pathlib import Path
import runpy
import sys
import unittest
from unittest.mock import patch


REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from config import geometry_config as geom
from config.geometry_config import (BASE_HEIGHT_MM, FOREARM_MM, JOINTS,
                                    LATERAL_TCP_OFFSET_MM, REFERENCE_PWM, TOOL_MM, UPPER_ARM_MM)
from robot.joint_calibration import load_calibrations
from robot.kinematics import ArmKinematics, z_compensation_mm
from vision.overhead_pickup import grip_point_from_arm_plane
from robot.kinematics import forward_kinematics as offset_forward_kinematics


def forward_kinematics(angles_deg):
    """The model without the sideways grip offset. KinematicsTests check the geometry inside the
    arm plane, so they use offset 0. LateralOffsetTests check the offset."""
    return offset_forward_kinematics(angles_deg, lateral_mm=0.0)


REFERENCE = tuple(REFERENCE_PWM[i] for i in JOINTS)

# No hand-taught joint offsets, for the tests of the plain geometry
NO_OFFSETS = (0.0, 0.0, 0.0, 0.0, 0.0)

# Expected points come from the measured geometry, so re-measuring a link does not break the tests.
# REACH is the horizontal distance from the base axis to the TCP with the arm held straight out.
REACH = UPPER_ARM_MM + FOREARM_MM + TOOL_MM


@patch.object(geom, 'Z_COMPENSATION_ENABLED', False)
class KinematicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        config = runpy.run_path(str(REPO_ROOT / 'esp32' / 'servo_config.py'))
        cls.firmware_limits = {i: (s['min_us'], s['max_us']) for i, s in config['SERVOS'].items()}
        # The roll reference pulse (2031 us) is above the wrist roll firmware limit (1500 us). These
        # geometry tests use the reference pose, so they widen S5 to its calibrated range.
        cls.limits = dict(cls.firmware_limits)
        cls.limits[5] = (500, 2600)
        cls.calibrations = load_calibrations()
        # The geometry tests use the plain model: no sideways offset and no hand-taught offsets
        cls.arm = ArmKinematics(cls.calibrations, cls.limits, lateral_mm=0.0, joint_offsets_deg=NO_OFFSETS)

    def assertPointAlmostEqual(self, point, expected, places=8):
        for value, reference in zip(point, expected):
            self.assertAlmostEqual(value, reference, places=places)

    def test_horizontal_reference_uses_exact_calibration(self):
        self.assertEqual(self.arm.pwm_to_angles(REFERENCE), (0, 0, 0, 0, 0))
        pose = self.arm.forward_pwm(REFERENCE)
        self.assertEqual(pose.tcp, (REACH, 0, BASE_HEIGHT_MM))
        self.assertEqual(pose.pitch_deg, 0)
        self.assertEqual(pose.roll_deg, 0)
        self.assertEqual(pose.joints['S2'], (0, 0, BASE_HEIGHT_MM))
        self.assertEqual(pose.joints['S3'], (UPPER_ARM_MM, 0, BASE_HEIGHT_MM))
        self.assertEqual(pose.joints['S4'], (UPPER_ARM_MM + FOREARM_MM, 0, BASE_HEIGHT_MM))

    def test_experimental_pose_with_corrected_shoulder_direction(self):
        pwm = (1491, 1296, REFERENCE[2], 1625, 1990)
        pose = self.arm.forward_pwm(pwm)
        # The joint angles do not depend on the link lengths, unlike the TCP position
        self.assertPointAlmostEqual(self.arm.pwm_to_angles(pwm), (8.149, 81.1875, 0, -11.968, -3.514), places=3)
        self.assertAlmostEqual(pose.pitch_deg, 69.219, places=3)
        self.assertAlmostEqual(pose.roll_deg, -3.514, places=3)

        current = self.arm.pwm_to_angles(pwm)
        self.assertGreater(current[1], 0)
        solutions = self.arm.inverse_kinematics(*pose.tcp, pose.pitch_deg, pose.roll_deg, current=current)
        self.assertEqual(solutions[0].pwm, pwm)
        self.arm.validate_path(REFERENCE, solutions[0].pwm)

    def test_base_rotation_is_counterclockwise(self):
        self.assertPointAlmostEqual(forward_kinematics((90, 0, 0, 0, 0)).tcp, (0, REACH, BASE_HEIGHT_MM))
        self.assertPointAlmostEqual(forward_kinematics((-90, 0, 0, 0, 0)).tcp, (0, -REACH, BASE_HEIGHT_MM))

    def test_individual_pitch_rotations(self):
        expected_points = (
            (1, (0, 0, BASE_HEIGHT_MM + REACH)),
            (2, (UPPER_ARM_MM, 0, BASE_HEIGHT_MM + FOREARM_MM + TOOL_MM)),
            (3, (UPPER_ARM_MM + FOREARM_MM, 0, BASE_HEIGHT_MM + TOOL_MM)),
        )
        for axis, expected in expected_points:
            with self.subTest(axis=axis):
                angles = [0] * 5
                angles[axis] = 90
                pose = forward_kinematics(angles)
                self.assertPointAlmostEqual(pose.tcp, expected)
                self.assertEqual(pose.pitch_deg, 90)

    def test_roll_does_not_change_tcp(self):
        pose = forward_kinematics((0, 0, 0, 0, 28))
        self.assertEqual(pose.tcp, (REACH, 0, BASE_HEIGHT_MM))
        self.assertEqual(pose.roll_deg, 28)

    def test_fk_to_ik_to_pwm_round_trip(self):
        for pwm in (REFERENCE, (1650, 693, 1231, 1912, 1791), (1500, 2280, 1021, 2300, 2309)):
            with self.subTest(pwm=pwm):
                angles = self.arm.pwm_to_angles(pwm)
                pose = self.arm.forward_pwm(pwm)
                solution = self.arm.inverse_kinematics(*pose.tcp, pose.pitch_deg, pose.roll_deg,
                                                       current=angles)[0]
                self.assertEqual(solution.pwm, pwm)
                reconstructed = forward_kinematics(solution.angles_deg)
                self.assertPointAlmostEqual(reconstructed.tcp, pose.tcp)
                self.assertAlmostEqual(math.remainder(reconstructed.pitch_deg - pose.pitch_deg, 360), 0)

    def test_both_elbows_and_signed_radial_base_branch(self):
        # This target has negative radial reach, while its heading in table coordinates is 180°.
        current = (0, 170, -10, 30, 0)
        pose = forward_kinematics(current)
        solutions = self.arm.inverse_kinematics(*pose.tcp, pose.pitch_deg, current=current)
        self.assertLess(pose.tcp[0], 0)
        self.assertEqual([s.elbow for s in solutions], ['elbow-up', 'elbow-down'])
        reranked = self.arm.inverse_kinematics(*pose.tcp, pose.pitch_deg, current=solutions[1].angles_deg)
        self.assertEqual(reranked[0].elbow, 'elbow-down')
        for solution in solutions:
            self.assertPointAlmostEqual(forward_kinematics(solution.angles_deg).tcp, pose.tcp)

    def test_unreachable_and_joint_limit_violations(self):
        with self.assertRaisesRegex(ValueError, 'outside the workspace'):
            self.arm.inverse_kinematics(REACH + 1, 0, BASE_HEIGHT_MM, 0)
        with self.assertRaisesRegex(ValueError, 'outside the workspace'):
            # Wrist 2 mm from the shoulder, inside the inner radius UPPER_ARM_MM - FOREARM_MM
            self.arm.inverse_kinematics(TOOL_MM + 2, 0, BASE_HEIGHT_MM, 0)
        with self.assertRaisesRegex(ValueError, 'servo limits'):
            self.arm.inverse_kinematics(REACH, 0, BASE_HEIGHT_MM, 0, 100)
        limited = ArmKinematics(self.calibrations, {**self.limits, 1: (1450, 1550)}, lateral_mm=0.0,
                                joint_offsets_deg=NO_OFFSETS)
        turned = forward_kinematics((30, 0, 0, 0, 0))
        with self.assertRaisesRegex(ValueError, 'servo limits'):
            limited.inverse_kinematics(*turned.tcp, 0)
        with self.assertRaisesRegex(ValueError, 'PWM'):
            limited.forward_pwm((1560, *REFERENCE[1:]))
        with self.assertRaisesRegex(ValueError, 'S2'):
            self.arm.forward_pwm((1500, 200, *REFERENCE[2:]))  # Board limit is wider than calibration.
        with self.assertRaisesRegex(ValueError, 'finite'):
            self.arm.inverse_kinematics(float('nan'), 0, 112, 0)

    def test_firmware_limits_keep_wrist_roll_at_or_below_1500(self):
        arm = ArmKinematics(self.calibrations, self.firmware_limits, lateral_mm=0.0, joint_offsets_deg=NO_OFFSETS)
        highest_roll = arm.angle_limits[4][1]
        self.assertEqual(arm.angles_to_pwm((0, 90, -90, -90, highest_roll))[4], 1500)
        with self.assertRaisesRegex(ValueError, 'S5'):
            arm.angles_to_pwm((0, 90, -90, -90, highest_roll + 1))

    def test_straight_singularity_has_one_solution(self):
        solution, = self.arm.inverse_kinematics(REACH, 0, BASE_HEIGHT_MM, 360)
        self.assertEqual(solution.elbow, 'singular')
        self.assertEqual(solution.pwm, REFERENCE)

    def test_axis_singularity_preserves_current_base_and_optional_roll(self):
        current = (40, 90, 0, 0, 10)
        solution, = self.arm.inverse_kinematics(0, 0, BASE_HEIGHT_MM + REACH, 90, current=current)
        self.assertEqual(solution.angles_deg[0], 40)
        self.assertEqual(solution.angles_deg[4], 10)
        self.assertPointAlmostEqual(forward_kinematics(solution.angles_deg).tcp, (0, 0, BASE_HEIGHT_MM + REACH))

    def test_pwm_angle_round_trips_including_reversed_axes(self):
        for axis, limits in enumerate(self.arm.angle_limits):
            lo, hi = [self.arm.angles_to_pwm(tuple(bound if j == axis else 0
                                                    for j in range(5)))[axis] for bound in limits]
            for pulse in range(min(lo, hi), max(lo, hi) + 1):
                pwm = (*REFERENCE[:axis], pulse, *REFERENCE[axis + 1:])
                self.assertEqual(self.arm.angles_to_pwm(self.arm.pwm_to_angles(pwm)), pwm)

    def test_path_checks_intermediate_links_and_pwm_limits(self):
        safe = self.arm.angles_to_pwm((20, 15, 10, 0, 5))
        self.arm.validate_path(REFERENCE, safe)
        with self.assertRaisesRegex(ValueError, 'PWM'):
            self.arm.validate_path(REFERENCE, (419, *REFERENCE[1:]))
        # Both endpoints clear the table, but the tool tip dips below the margin mid-move.
        # (With the shoulder at or above horizontal the wrist axis cannot get that low.)
        start = self.arm.angles_to_pwm((0, 0, -100, -100, 0))
        target = self.arm.angles_to_pwm((0, 0, -20, 30, 0))
        self.arm.check_table(self.arm.forward_pwm(start))
        self.arm.check_table(self.arm.forward_pwm(target))
        with self.assertRaisesRegex(ValueError, 'TCP.*table clearance'):
            self.arm.validate_path(start, target)



class LateralOffsetTests(unittest.TestCase):
    """The grip point LATERAL_TCP_OFFSET_MM to the right of the arm plane."""

    # Targets (x, y, z, pitch) on and around the board that are inside the calibrated joint ranges
    TARGETS = (
        (139.0, 0.0, 60.0, -90.0),
        (81.0, -58.0, 80.0, -90.0),
        (150.0, 40.0, 100.0, -70.0),
        (160.0, -40.0, 90.0, -60.0),
        (190.0, 0.0, 80.0, -60.0),
        (139.0, 58.0, 100.0, -70.0),
    )

    # Rounding to whole microseconds moves the grip point by up to about 0.3 mm
    PWM_ROUNDING_MM = 0.5

    @classmethod
    def setUpClass(cls):
        config = runpy.run_path(str(REPO_ROOT / 'esp32' / 'servo_config.py'))
        cls.limits = {}
        for joint, servo in config['SERVOS'].items():
            cls.limits[joint] = (servo['min_us'], servo['max_us'])
        cls.calibrations = load_calibrations()

    def model(self, offset):
        return ArmKinematics(self.calibrations, self.limits, lateral_mm=offset, joint_offsets_deg=NO_OFFSETS)

    def test_the_configured_offset_is_the_measured_one(self):
        self.assertEqual(LATERAL_TCP_OFFSET_MM, 10.3)
        self.assertEqual(ArmKinematics(self.calibrations, self.limits).lateral_mm, 10.3)

    def test_fk_of_ik_lands_on_the_target_with_and_without_offset(self):
        for offset in (0.0, 10.3):
            arm = self.model(offset)
            for x, y, z, pitch in self.TARGETS:
                with self.subTest(offset=offset, target=(x, y, z)):
                    solution = arm.inverse_kinematics(x, y, z, pitch)[0]
                    # FK of the exact IK angles lands on the target
                    reached = offset_forward_kinematics(solution.angles_deg, arm.links, offset).tcp
                    error = math.sqrt((reached[0] - x)**2 + (reached[1] - y)**2 + (reached[2] - z)**2)
                    self.assertLess(error, 0.1)
                    # FK of the commanded pulses also includes the rounding to whole microseconds
                    commanded = arm.forward_pwm(solution.pwm).tcp
                    error = math.sqrt((commanded[0] - x)**2 + (commanded[1] - y)**2 + (commanded[2] - z)**2)
                    self.assertLess(error, self.PWM_ROUNDING_MM)

    def test_a_right_offset_turns_the_base_left_of_the_target(self):
        solution = self.model(10.3).inverse_kinematics(139.0, 0.0, 60.0, -90.0)[0]
        # The arm aims asin(10.3 / 139) left of straight ahead, which is atan(10.3 / 138.6)
        expected = math.degrees(math.asin(10.3 / 139.0))
        self.assertAlmostEqual(solution.angles_deg[0], expected, places=6)
        self.assertAlmostEqual(solution.angles_deg[0], math.degrees(math.atan(10.3 / 139.0)), delta=0.05)
        self.assertGreater(solution.angles_deg[0], 4.1)
        self.assertLess(solution.angles_deg[0], 4.3)

    def test_fk_puts_the_grip_point_to_the_right_of_the_arm_plane(self):
        # Base straight ahead: right is -y. Base turned 90 degrees left: right is +x.
        ahead = offset_forward_kinematics((0, 0, 0, 0, 0), lateral_mm=10.3)
        self.assertAlmostEqual(ahead.tcp[1], -10.3)
        self.assertAlmostEqual(ahead.joints['S4'][1], 0.0)
        left = offset_forward_kinematics((90, 0, 0, 0, 0), lateral_mm=10.3)
        self.assertAlmostEqual(left.tcp[0], 10.3)

    def test_a_target_inside_the_offset_is_refused(self):
        with self.assertRaisesRegex(ValueError, 'sideways grip offset'):
            self.model(10.3).inverse_kinematics(5.0, 5.0, 300.0, 90.0)

    @patch.object(geom, 'Z_COMPENSATION_ENABLED', True)
    def test_row_compensation_round_trip_depends_only_on_x(self):
        arm = ArmKinematics(self.calibrations, self.limits)
        self.assertEqual(arm.hand_offsets, NO_OFFSETS)
        for x, compensation in ((60, 0), (81, 0), (110, 2), (139, 4), (168, 10.5), (197, 17), (210, 17)):
            with self.subTest(x=x):
                self.assertEqual(z_compensation_mm(x), compensation)
                for y in (0, 20):
                    solution = arm.inverse_kinematics(x, y, 40, -75, -88.4)[0]
                    corrected = arm.forward_pwm(solution.pwm)
                    with patch.object(geom, 'Z_COMPENSATION_ENABLED', False):
                        raw = offset_forward_kinematics(solution.angles_deg)
                        uncorrected = arm.forward_pwm(solution.pwm)
                    self.assertAlmostEqual(raw.tcp[2], 40 + compensation)
                    self.assertLess(math.dist(corrected.tcp, (x, y, 40)), self.PWM_ROUNDING_MM)
                    self.assertEqual(corrected.joints['S4'], uncorrected.joints['S4'])

    @patch.object(geom, 'Z_COMPENSATION_ENABLED', True)
    def test_compensated_table_check_catches_dip_during_base_rotation(self):
        arm = self.model(10.3)
        with patch.object(geom, 'Z_COMPENSATION_ENABLED', False):
            pose = arm.inverse_kinematics(210, -10.3, 24, -75, -88.4)[0]
            start = arm.angles_to_pwm((-40, *pose.angles_deg[1:]))
            end = arm.angles_to_pwm((40, *pose.angles_deg[1:]))
            arm.validate_path(start, end)
        arm.check_table(arm.forward_pwm(start))
        arm.check_table(arm.forward_pwm(end))
        with self.assertRaisesRegex(ValueError, 'TCP goes below'):
            arm.validate_path(start, end)

@patch.object(geom, 'Z_COMPENSATION_ENABLED', False)
class HandTaughtOffsetTests(unittest.TestCase):
    """Check the optional joint offsets against the earlier hand-taught measurements."""

    TARGET = (139.0, 0.0, 45.0)
    PITCH = -77.7
    ORIGINAL_IK_PWM = (1447, 1366, 2461, 2235, 982)
    ORIGINAL_HAND_PWM = (1519, 1382, 2522, 2235, 982)
    IK_PWM = (1447, 1366, 1504, 2235, 982)
    CORRECTED_PWM = (1519, 1486, 1504, 2353, 982)
    OFFSETS = (6.448, 11.2, 0.0, -11.3, 0.0)

    @classmethod
    def setUpClass(cls):
        config = runpy.run_path(str(REPO_ROOT / 'esp32' / 'servo_config.py'))
        cls.limits = {}
        for joint, servo in config['SERVOS'].items():
            cls.limits[joint] = (servo['min_us'], servo['max_us'])
        cls.calibrations = load_calibrations()
        cls.plain = ArmKinematics(cls.calibrations, cls.limits, joint_offsets_deg=NO_OFFSETS)
        cls.taught = ArmKinematics(cls.calibrations, cls.limits, joint_offsets_deg=cls.OFFSETS)

    def test_base_offset_is_the_hand_minus_ik_angle(self):
        hand = self.plain.pwm_to_angles(self.ORIGINAL_HAND_PWM)
        commanded = self.plain.pwm_to_angles(self.ORIGINAL_IK_PWM)
        self.assertAlmostEqual(self.OFFSETS[0], hand[0] - commanded[0], delta=0.001)

    def test_fk_matches_measured_elbow_heights_and_gripper_pitches(self):
        first = self.taught.forward_pwm((1648, 1115, 1081, 2384, 1000))
        second = self.taught.forward_pwm((1648, 1300, 1081, 2384, 1000))
        third = self.taught.forward_pwm((1648, 1300, 1081, 2300, 1000))
        self.assertAlmostEqual(first.joints['S3'][2], 199.0, delta=1.0)
        self.assertAlmostEqual(second.joints['S3'][2], 214.0, delta=1.0)
        self.assertAlmostEqual(second.joints['S4'][2], 239.0, delta=2.0)
        self.assertAlmostEqual(second.pitch_deg, -58.0, delta=0.5)
        self.assertAlmostEqual(third.pitch_deg, -50.0, delta=0.5)

    def test_remounted_elbow_uses_500_us_as_zero_with_the_default_offsets(self):
        pwm = (*self.CORRECTED_PWM[:2], 500, *self.CORRECTED_PWM[3:])
        self.assertEqual(self.taught.pwm_to_angles(pwm)[2], 0.0)
        self.assertEqual(self.taught.angles_to_pwm(self.taught.pwm_to_angles(pwm))[2], 500)

    def test_plain_ik_reproduces_the_nominal_pulses(self):
        current = self.plain.pwm_to_angles(self.IK_PWM)
        solution = self.plain.inverse_kinematics(*self.TARGET, self.PITCH, current=current)[0]
        self.assertEqual(solution.pwm, self.IK_PWM)

    def test_ik_applies_remaining_offsets_without_changing_elbow_or_roll(self):
        current = self.taught.pwm_to_angles(self.CORRECTED_PWM)
        solution = self.taught.inverse_kinematics(*self.TARGET, self.PITCH, current=current)[0]
        self.assertEqual(solution.pwm, self.CORRECTED_PWM)

    def test_fk_of_the_corrected_pulses_gives_the_target(self):
        pose = self.taught.forward_pwm(self.CORRECTED_PWM)
        error = math.sqrt(sum((a - b)**2 for a, b in zip(pose.tcp, self.TARGET)))
        self.assertLess(error, 0.5)
        self.assertAlmostEqual(pose.pitch_deg, self.PITCH, delta=0.1)

    def test_angle_and_pulse_conversions_stay_inverse(self):
        for pwm in (self.CORRECTED_PWM, self.IK_PWM, (1300, 1200, 2300, 2100, 1200)):
            with self.subTest(pwm=pwm):
                angles = self.taught.pwm_to_angles(pwm)
                self.assertEqual(self.taught.angles_to_pwm(angles), pwm)


class OverheadGripTests(unittest.TestCase):
    """The overhead estimate puts the jaws LATERAL_TCP_OFFSET_MM right of the arm plane, like FK."""

    def test_heading_zero_puts_the_jaws_at_minus_the_offset_in_y(self):
        grip_x, grip_y = grip_point_from_arm_plane(150.0, 0.0)
        self.assertAlmostEqual(grip_x, 150.0)
        self.assertAlmostEqual(grip_y, -LATERAL_TCP_OFFSET_MM)
        self.assertAlmostEqual(grip_y, -10.3)

    def test_overhead_estimate_and_fk_agree_for_the_same_angles(self):
        for angles in ((0, 40, -100, -30, 0), (25, 30, -90, -30, 0), (-35, 50, -110, -20, 0), (60, 20, -70, -40, 0)):
            with self.subTest(angles=angles):
                # The camera sees the in-plane point: tag 4 and TAG_GRIP_OFFSET_MM lie in the arm plane
                in_plane = offset_forward_kinematics(angles, lateral_mm=0.0).tcp
                jaws = offset_forward_kinematics(angles).tcp
                grip_x, grip_y = grip_point_from_arm_plane(in_plane[0], in_plane[1])
                self.assertAlmostEqual(grip_x, jaws[0], places=9)
                self.assertAlmostEqual(grip_y, jaws[1], places=9)


if __name__ == '__main__':
    unittest.main()
