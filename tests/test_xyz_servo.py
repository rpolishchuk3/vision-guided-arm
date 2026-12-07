import unittest
from unittest.mock import patch

import numpy as np

from robot.xyz_servo import (XYZServo, condition, damped_correction, numerical_column, reached,
                             reversal, update_jacobian)
from vision.camera import Effector
from vision.xyz_tracking import grip_xyz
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

    def test_configured_reversal_sends_separate_takeup_then_remeasures(self):
        arm = SimulatedArm()
        servo = XYZServo(arm, arm.measure, compensate=False, log=lambda _: None)
        servo.directions[0] = 1
        with patch.object(cfg, 'BACKLASH_DEG', (0.4, 0., 0.)):
            dq, displacement, after, backlash = servo.move(np.array([-1., 0., 0.]), arm.measure())
        self.assertTrue(backlash)
        self.assertEqual([pwm[0] for pwm in arm.moves], [-0.4, -1.4])
        self.assertTrue(all(pwm[3:] == (-90., 0.) for pwm in arm.moves))
        np.testing.assert_allclose(displacement, arm.jacobian @ dq)
        np.testing.assert_allclose(after, arm.measure())

    def test_first_calibration_probe_excludes_initial_backlash(self):
        arm = SimulatedArm()

        def measure():
            point = arm.measure()
            point[1] -= min(arm.pwm[0], 0.4) * arm.jacobian[1, 0]
            return point

        servo = XYZServo(arm, measure, log=lambda _: None)
        with patch.object(cfg, 'BACKLASH_DEG', (0.4, 0., 0.)):
            servo.calibrate(measure())
        self.assertEqual([pwm[0] for pwm in arm.moves[:3]], [0.4, 1.9, 0.4])
        np.testing.assert_allclose(servo.jacobian, arm.jacobian)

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
