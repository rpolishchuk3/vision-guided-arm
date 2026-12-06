from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from gui.wrist_servo import WristServo
from gui.robot_control import App
from robot.jog import JogTarget


class WristServoTests(unittest.TestCase):
    def test_alignment_moves_toward_target_with_bounded_xy_and_stops_at_pickup(self):
        servo = object.__new__(WristServo)
        pose = SimpleNamespace(tcp=(180.0, 10.0, 50.0), pitch_deg=-90.0, roll_deg=0.0)
        servo.samples = [(pose, (100.0, 100.0))]
        servo.settings = Mock(return_value=(1, (100, 100)))
        servo.taught_settings = servo.settings()
        # Moving the camera in +X moves the orange image toward -U.
        servo.mapping = np.diag([-0.5, -0.5])
        start = (1500,) * 5
        target = (1501,) * 5
        model = Mock()
        servo.pose = Mock(return_value=(start, model, pose))
        servo.observe = Mock(return_value=(120.0, 100.0))
        servo.step_mm = Mock(return_value=0.5)
        servo.expected = None
        servo.remaining = 9
        servo.capture = None
        servo.message = Mock()
        servo.app = Mock()

        with patch('gui.wrist_servo.plan_jog', return_value=SimpleNamespace(pwm=target)) as plan:
            servo.step()

        plan.assert_called_once_with(model, start, JogTarget(180.5, 10.0, 50.0, -90.0))
        servo.app.move_cartesian.assert_called_once_with(start, target, from_wrist=True)

        servo.pose.return_value = (target, model, pose)
        servo.observe.return_value = (102.0, 100.0)
        servo.step()

        self.assertEqual(servo.remaining, 0)
        servo.app.move_cartesian.assert_called_once()

    def test_duplicate_completion_and_hold_leave_no_move_queued(self):
        servo = object.__new__(WristServo)
        servo.remaining = 3
        servo.expected = (1500,) * 5
        servo.pending = None
        servo.capture = None
        servo.after = Mock(return_value='callback')
        servo.after_cancel = Mock()
        servo.message = Mock()
        servo.app = Mock()
        servo.settings = Mock()

        servo.motion_event('done')
        servo.motion_event('done')
        servo.after.assert_called_once()
        servo.stop('Hold')
        servo.after_cancel.assert_called_once_with('callback')

        # A callback for the cancelled sequence cannot read a target or request another move.
        servo.step()
        servo.settings.assert_not_called()
        servo.app.move_cartesian.assert_not_called()

    def test_robot_control_forwards_only_the_alignment_move_completion(self):
        app = object.__new__(App)
        app.wrist = Mock(active=True)
        app.client = Mock(capabilities={'sync'})
        app.parking = False
        app.syncing = False
        app.wrist_sync = False
        app.status = Mock()
        app.clear_pending = Mock()
        app.update_motion_controls = Mock()
        app.sync_event = Mock()
        start, target = (1500,) * 5, (1501,) * 5

        self.assertFalse(app.move_cartesian(start, target))
        app.client.move_group.assert_not_called()
        self.assertTrue(app.move_cartesian(start, target, from_wrist=True))
        for _ in range(2):
            app.on_robot_event({'type': 'sync', 'stage': 'done', 'motors': []})
        app.wrist.motion_event.assert_called_once_with('done')
