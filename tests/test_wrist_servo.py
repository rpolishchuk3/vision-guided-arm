from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from gui.wrist_servo import WristServo


class WristServoTests(unittest.TestCase):
    def test_alignment_moves_toward_target_with_bounded_xy_and_stops_at_pickup(self):
        servo = object.__new__(WristServo)
        pose = SimpleNamespace(tcp=(180.0, 10.0, 50.0), pitch_deg=-90.0, roll_deg=0.0)
        servo.samples = [(pose, (100.0, 100.0))]
        servo.settings = Mock(return_value=(1, (100, 100), 20.0))
        servo.taught_settings = servo.settings()
        # Moving the camera in +X moves the orange image toward -U.
        servo.mapping = np.diag([-0.5, -0.5])
        start = (1500,) * 5
        target = (1501,) * 5
        model = Mock()
        model.inverse_kinematics.return_value = [SimpleNamespace(pwm=target)]
        servo.pose = Mock(return_value=(start, model, pose))
        servo.observe = Mock(return_value=(120.0, 100.0))
        servo.step_mm = Mock(return_value=0.5)
        servo.expected = None
        servo.remaining = 9
        servo.capture = None
        servo.message = Mock()
        servo.app = Mock(syncing=True)

        servo.step()

        self.assertEqual(model.inverse_kinematics.call_args.args, (180.5, 10.0, 50.0, -90.0, 0.0))
        model.validate_path.assert_called_once_with(start, target)
        servo.app.move_cartesian.assert_called_once_with(start, target)

        servo.pose.return_value = (target, model, pose)
        servo.observe.return_value = (102.0, 100.0)
        servo.step()

        self.assertEqual(servo.remaining, 0)
        servo.app.move_cartesian.assert_called_once()
