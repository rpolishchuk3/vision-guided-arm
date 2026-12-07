import unittest
from unittest.mock import Mock, patch

import numpy as np

from robot.xyz_servo import (XYZServo, condition, damped_correction, numerical_column, reached,
                             reversal, update_jacobian)
from robot.joint_calibration import load_calibrations
from robot.xyz_kinematics import XYZKinematics
from vision.camera import Effector
from vision.xyz_tracking import OverheadXYZ, UnsettledXYZ, grip_xyz
from vision.board import board_to_arm, cell_center_arm
from config import xyz_servo_config as cfg


class SimulatedArm:
    def __init__(self):
        self.kinematics = self
        self.pwm = (0.0, 0.0, 0.0, -90.0, 0.0)
        self.origin = np.array([150., 0., 85.])
        self.jacobian = np.array([[0., 4., 2.], [4., 0., 0.], [0., 1., 5.]])
        self.moves = []
        self.held = False

    def joint_pwm(self):
        return self.pwm

    def pwm_to_angles(self, pwm):
        return pwm

    def angles_to_pwm(self, angles):
        return tuple(np.round(angles, 2))

    def forward_pwm(self, pwm):
        from types import SimpleNamespace

        return SimpleNamespace(tcp=self.origin + self.jacobian @ pwm[:3], pitch_deg=sum(pwm[1:4]))

    def validate_path(self, start, end):
        pass

    def move_joints(self, target):
        self.moves.append(target)
        self.pwm = target

    def wait(self, seconds):
        pass

    def hold(self):
        self.held = True

    def measure(self):
        return self.forward_pwm(self.pwm).tcp


class XYZServoTests(unittest.TestCase):
    def test_xyz_conversion_uses_board_axes_and_table_z(self):
        point = grip_xyz(Effector(22, 48, 66, (40, 50)))
        np.testing.assert_allclose(point, (*board_to_arm(22, 48), 66 + cfg.BOARD_SURFACE_Z_MM))

    def test_numeric_calibration_and_damped_solution(self):
        expected = np.diag([2., 4., 6.])
        np.testing.assert_allclose(numerical_column(expected[:, 0] * 2, 2), expected[:, 0])
        actual = damped_correction(expected, np.ones(3))
        np.testing.assert_allclose(actual, cfg.GAIN * np.diag(expected) / (np.diag(expected)**2 + cfg.DAMPING**2))
        with self.assertRaisesRegex(ValueError, 'rank deficient'):
            condition(np.zeros((3, 3)))
        with self.assertRaisesRegex(ValueError, 'condition'):
            condition(np.diag([1., 1., 0.001]))

    def test_broyden_secant_and_rejections(self):
        jacobian = 2 * np.eye(3)
        dq = np.array([1., 0., 0.])
        measured = np.array([3., 1., 0.])
        updated, status = update_jacobian(jacobian, dq, measured)
        self.assertEqual(status, 'accepted')
        np.testing.assert_allclose(updated @ dq, measured)
        for step, displacement, backlash in ((dq, measured, True), (dq, np.zeros(3), False),
                                               (dq, np.array([0., 2., 0.]), False)):
            unchanged, status = update_jacobian(jacobian, step, displacement, backlash=backlash)
            self.assertTrue(status.startswith('rejected'))
            np.testing.assert_array_equal(unchanged, jacobian)
        np.testing.assert_equal(reversal([1, -1, 1], [-1, -1, 0]), [True, False, False])

    @patch.object(cfg, 'BACKLASH_DEG', (0., 0., 0.))
    def test_local_convergence_in_both_directions_and_diagonally(self):
        for offset in ((10, 0, 0), (-10, 0, 0), (0, 10, 0), (0, -10, 0),
                       (0, 0, 12), (0, 0, -12), (12, -8, 10)):
            with self.subTest(offset=offset):
                arm = SimulatedArm()
                servo = XYZServo(arm, arm.measure, log=lambda _: None)
                target = arm.origin + offset
                self.assertTrue(reached(target - servo.run(target)))
                np.testing.assert_allclose(servo.jacobian, arm.jacobian, atol=1e-10)
                for pwm in arm.moves:
                    self.assertEqual(pwm[4], 0)
                    self.assertAlmostEqual(sum(pwm[1:4]), -90, delta=0.02)

    def test_local_convergence_with_base_backlash(self):
        arm = SimulatedArm()
        gap = 3.1
        half_gap = gap / 2
        physical_base = half_gap
        send = arm.move_joints

        def move_joints(target):
            nonlocal physical_base
            send(target)
            physical_base = np.clip(physical_base, target[0] - half_gap, target[0] + half_gap)

        def measure():
            pwm = (physical_base, *arm.pwm[1:])
            return arm.forward_pwm(pwm).tcp

        arm.move_joints = move_joints
        servo = XYZServo(arm, measure, log=lambda _: None)
        target = measure() + [0., 10., 0.]
        with patch.object(cfg, 'BACKLASH_DEG', (gap, 0., 0.)):
            self.assertTrue(reached(target - servo.run(target)))

    @patch.object(cfg, 'BACKLASH_DEG', (0., 0., 0.))
    def test_endpoint_that_drifts_out_of_tolerance_is_corrected(self):
        arm = SimulatedArm()
        target = arm.origin + [10., 0., 0.]
        first_endpoint = None
        rejected_endpoint = None

        def measure():
            nonlocal first_endpoint, rejected_endpoint
            point = arm.measure()
            if rejected_endpoint is None and first_endpoint == len(arm.moves):
                rejected_endpoint = len(arm.moves)
                return target - [4.4, 0., 0.]
            if first_endpoint is None and reached(target - point):
                first_endpoint = len(arm.moves)
            return point

        messages = []
        servo = XYZServo(arm, measure, log=messages.append)
        self.assertTrue(reached(target - servo.run(target)))
        self.assertIsNotNone(rejected_endpoint)
        self.assertGreater(len(arm.moves), rejected_endpoint)
        self.assertTrue(any(message.startswith('Endpoint confirmation outside tolerance') for message in messages))

    @patch.object(cfg, 'BACKLASH_DEG', (0., 0., 0.))
    def test_base_probe_holds_a_verified_starting_wrist_pitch(self):
        arm = SimulatedArm()
        arm.pwm = (0., 0., 0., -87.5, 0.)
        servo = XYZServo(arm, arm.measure, log=lambda _: None)
        target = arm.origin + [5., 0., 0.]
        self.assertTrue(reached(target - servo.run(target)))
        self.assertNotEqual(arm.moves[0][0], 0.)
        self.assertEqual(arm.moves[0][3], -87.5)
        for pwm in arm.moves:
            self.assertAlmostEqual(sum(pwm[1:4]), -87.5, delta=0.02)

    def test_probe_only_checks_jacobian_and_stops_after_probe_returns(self):
        arm = SimulatedArm()
        half_gaps = np.array([3.1, 3., 0.]) / 2
        physical = half_gaps.copy()
        send = arm.move_joints

        def move_joints(target):
            nonlocal physical
            send(target)
            command = np.asarray(target[:3])
            physical = np.clip(physical, command - half_gaps, command + half_gaps)

        def measure():
            return arm.forward_pwm((*physical, *arm.pwm[3:])).tcp

        arm.move_joints = move_joints
        servo = XYZServo(arm, measure, log=lambda _: None)
        with patch.object(cfg, 'BACKLASH_DEG', (3.1, 3., 0.)):
            np.testing.assert_allclose(servo.run(), measure())
        np.testing.assert_allclose(servo.jacobian, arm.jacobian, atol=0.05)
        np.testing.assert_allclose(arm.joint_pwm(), (0., 0., 0., -90., 0.), atol=0.02)
        self.assertEqual(len(arm.moves), 14)

    @patch.object(cfg, 'BACKLASH_DEG', (3.1, 0., 0.))
    def test_negative_base_probe_also_preloads_in_the_negative_direction(self):
        arm = SimulatedArm()
        servo = XYZServo(arm, arm.measure, base_probe_direction=-1, log=lambda _: None)
        servo.run()
        base_steps = [pwm[0] for pwm in arm.moves[:3]]
        self.assertTrue(0 > base_steps[0] > base_steps[1] > base_steps[2])
        np.testing.assert_allclose(servo.jacobian, arm.jacobian, atol=1e-10)

    @patch.object(cfg, 'BACKLASH_DEG', (0., 0., 0.))
    def test_explicit_base_probe_direction_has_no_fallback(self):
        arm = SimulatedArm()
        servo = XYZServo(arm, arm.measure, base_probe_direction=-1, log=lambda _: None)
        with patch.object(arm, 'validate_path', side_effect=ValueError('path blocked')) as validate:
            with self.assertRaisesRegex(ValueError, 'path blocked'):
                servo.run()
            self.assertEqual(validate.call_count, 1)
        self.assertEqual(arm.moves, [])
        self.assertTrue(arm.held)

    def test_overhead_model_agrees_with_independent_wrist_jog_at_fixed_roll(self):
        limits = {1: (420, 2430), 2: (200, 3000), 3: (350, 2600), 4: (750, 2600), 5: (500, 2600)}
        model = XYZKinematics(load_calibrations(), limits)
        start = (1728, 1550, 1500, 2429, 1104)
        target = (1728, 1550, 1500, 2454, 1104)
        after = model.forward_pwm(target)
        delta = np.asarray(after.tcp) - model.forward_pwm(start).tcp
        self.assertLess(np.linalg.norm(delta - [-6.06, -2.74, -1.26]), 2.)
        self.assertLess(abs(after.tcp[2] - 65.72), cfg.MAX_MODEL_Z_ERROR_MM)
        self.assertLess(abs(after.pitch_deg - cfg.WRIST_PITCH_DEG), cfg.START_PITCH_TOLERANCE_DEG)
        model.validate_path(start, target)
        with self.assertRaisesRegex(ValueError, 'requires S5'):
            model.validate_path(start, (*target[:4], 1105))

    def test_configured_reversal_sends_separate_takeup_then_remeasures(self):
        for gap, expected in ((0.4, [-0.4, -1.4]), (3.2, [-1.6, -3.2, -4.2])):
            with self.subTest(gap=gap):
                arm = SimulatedArm()
                servo = XYZServo(arm, arm.measure, compensate=False, log=lambda _: None)
                servo.directions[0] = 1
                with patch.object(cfg, 'BACKLASH_DEG', (gap, 0., 0.)):
                    dq, displacement, after, backlash = servo.move(np.array([-1., 0., 0.]), arm.measure())
                self.assertTrue(backlash)
                np.testing.assert_allclose([pwm[0] for pwm in arm.moves], expected)
                self.assertTrue(all(pwm[3:] == (-90., 0.) for pwm in arm.moves))
                np.testing.assert_allclose(displacement, arm.jacobian @ dq)
                np.testing.assert_allclose(after, arm.measure())

    def test_first_calibration_probe_excludes_initial_backlash(self):
        for gap, expected in ((0.4, [0.4, 1.9, 1.5, 0.]), (3.2, [1.6, 3.2, 4.7, 3.1, 1.5, 0.])):
            with self.subTest(gap=gap):
                arm = SimulatedArm()

                def measure():
                    point = arm.measure()
                    point[1] -= min(arm.pwm[0], gap) * arm.jacobian[1, 0]
                    return point

                servo = XYZServo(arm, measure, log=lambda _: None)
                with patch.object(cfg, 'BACKLASH_DEG', (gap, 0., 0.)):
                    servo.calibrate(measure())
                np.testing.assert_allclose([pwm[0] for pwm in arm.moves[:len(expected)]], expected)
                np.testing.assert_allclose(servo.jacobian, arm.jacobian, atol=1e-10)

    def test_transient_spread_retries_one_stationary_camera_batch(self):
        tracker = OverheadXYZ(None, None)
        point = np.array([128., 30., 66.])
        wait = Mock()
        with patch.object(tracker, 'measure', side_effect=[UnsettledXYZ('unsettled'), point]) as measure:
            with self.assertLogs('vision.xyz_tracking', level='WARNING'):
                np.testing.assert_array_equal(tracker.measure_settled(wait), point)
            self.assertEqual(measure.call_count, 2)
        wait.assert_called_once_with(cfg.SETTLE_S)

    def test_persistent_spread_and_other_vision_errors_propagate(self):
        tracker = OverheadXYZ(None, None)
        for error, attempts in ((UnsettledXYZ('unsettled'), 2), (ValueError('tag missing'), 1)):
            with self.subTest(error=error):
                wait = Mock()
                with patch.object(tracker, 'measure', side_effect=error) as measure:
                    with patch('vision.xyz_tracking.logger.warning'):
                        with self.assertRaises(type(error)):
                            tracker.measure_settled(wait)
                    self.assertEqual(measure.call_count, attempts)
                self.assertEqual(wait.call_count, attempts - 1)

    def test_camera_loss_stops_a_multi_step_takeup_before_the_probe(self):
        arm = SimulatedArm()

        def measure():
            if arm.moves:
                raise ValueError('tag lost during take-up')
            return arm.measure()

        servo = XYZServo(arm, measure, log=lambda _: None)
        with patch.object(cfg, 'BACKLASH_DEG', (3.2, 0., 0.)):
            with self.assertRaisesRegex(ValueError, 'tag lost during take-up'):
                servo.run(arm.origin + [10, 0, 0])
        self.assertEqual([pwm[0] for pwm in arm.moves], [1.6])
        self.assertTrue(arm.held)

    def test_missing_camera_measurement_holds_after_probe(self):
        arm = SimulatedArm()

        def measure():
            if arm.moves:
                raise ValueError('tag lost')
            return arm.measure()

        servo = XYZServo(arm, measure, log=lambda _: None)
        with self.assertRaisesRegex(ValueError, 'tag lost'):
            servo.run(arm.origin + [10, 0, 0])
        self.assertEqual(len(arm.moves), 1)
        self.assertTrue(arm.held)

    @patch.object(cfg, 'BACKLASH_DEG', (0., 0., 0.))
    def test_local_runs_toward_several_cells(self):
        for cell in ((0, 1), (1, 1), (2, 1)):
            with self.subTest(cell=cell):
                arm = SimulatedArm()
                target = np.array((*cell_center_arm(*cell), 85.0))
                arm.origin = target + np.array([0., -8., 5.])
                servo = XYZServo(arm, arm.measure, log=lambda _: None)
                self.assertTrue(reached(target - servo.run(target)))

    def test_workspace_rejects_target_before_sending_pwm(self):
        arm = SimulatedArm()
        servo = XYZServo(arm, arm.measure, log=lambda _: None)
        with self.assertRaisesRegex(ValueError, 'outside the configured workspace'):
            servo.run((150, 0, 10))
        self.assertEqual(arm.moves, [])
