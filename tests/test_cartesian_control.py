from types import SimpleNamespace
import tkinter as tk
import unittest
from unittest.mock import Mock

from gui.cartesian_control import CartesianControl, parse_pose_json


class CartesianPoseInputTests(unittest.TestCase):
    def test_parses_named_coordinates_and_optional_roll(self):
        self.assertEqual(
            parse_pose_json('{"roll":-88.4,"pitch":-75,"z":60,"y":-30.5,"x":139}'),
            (139.0, -30.5, 60.0, -75.0, -88.4),
        )
        for roll in ('', ', "roll":null'):
            with self.subTest(roll=roll):
                self.assertEqual(
                    parse_pose_json('{"x":139,"y":-30,"z":60,"pitch":-75' + roll + '}'),
                    (139.0, -30.0, 60.0, -75.0, None),
                )

    def test_rejects_invalid_and_ambiguous_values(self):
        examples = (
            '[139,-30,60,-75]',
            '{"x":139,"y":-30,"z":60}',
            '{"x":139,"x":81,"y":-30,"z":60,"pitch":-75}',
            '{"x":true,"y":-30,"z":60,"pitch":-75}',
            '{"x":139,"y":-30,"z":1e999,"pitch":-75}',
            '{"x":139,"y":-30,"z":60,"pitch":-75,"rol":0}',
        )
        for example in examples:
            with self.subTest(example=example), self.assertRaises(ValueError):
                parse_pose_json(example)

    def set_up_controls(self):
        interpreter = tk.Tcl()
        control = object.__new__(CartesianControl)
        control.app = Mock(ready=True, motion_locked=False, manual_motion_locked=False, sync_supported=True)
        control.inputs = [tk.StringVar(interpreter, value=value) for value in ('81', '0', '60', '-75', '')]
        control.pose_json = tk.StringVar(interpreter)
        control.result = tk.StringVar(interpreter)
        control.move_button = Mock()
        control.refresh = Mock()
        control.model = Mock()
        control.settled_pwm = Mock(return_value=(1500,) * 5)
        for field in (*control.inputs, control.pose_json):
            field.trace_add('write', control.invalidate)
        return control

    def test_calculate_applies_json_and_previews_the_move(self):
        control = self.set_up_controls()
        model = control.model.return_value
        target = SimpleNamespace(elbow='elbow-up', pwm=(1501,) * 5)
        model.inverse_kinematics.return_value = [target]
        model.pwm_to_angles.return_value = (0.0,) * 5
        control.pose_json.set('{"x":139,"y":-30,"z":60,"pitch":-75,"roll":-88.4}')

        control.calculate()

        model.inverse_kinematics.assert_called_once_with(139, -30, 60, -75, -88.4, current=(0.0,) * 5)
        model.validate_path.assert_called_once_with((1500,) * 5, target.pwm)
        self.assertEqual([field.get() for field in control.inputs], ['139.0', '-30.0', '60.0', '-75.0', '-88.4'])
        self.assertEqual(control.pose_json.get(), '')
        self.assertIs(control.solution, target)
        control.app.move_cartesian.assert_not_called()

    def test_invalid_paste_preserves_fields_and_blocks_stale_preview(self):
        control = self.set_up_controls()
        control.solution = SimpleNamespace(pwm=(1501,) * 5)
        control.preview_start = (1500,) * 5
        control.pose_json.set('{"x":139}')

        control.calculate()
        control.move()

        self.assertEqual([field.get() for field in control.inputs], ['81', '0', '60', '-75', ''])
        self.assertEqual(control.pose_json.get(), '{"x":139}')
        self.assertIsNone(control.solution)
        control.model.assert_not_called()
        control.app.move_cartesian.assert_not_called()
