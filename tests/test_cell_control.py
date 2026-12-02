"""Cell selection, reachability and motion gating with a simulated arm and camera."""

from collections import deque
from dataclasses import replace
import time
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from applications.cell_control import (
    MAX_FRAME_AGE, CameraFrame, CameraPreview, CellControls, CellTarget, PreviewPlacement,
    check_reachability,
)
from config.geometry_config import JOINTS, REFERENCE_PWM
from esp32.servo_config import SERVOS
from robot.joint_calibration import load_calibrations
from robot.kinematics import ArmKinematics
from vision import board


class CellControlTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        limits = {i: (servo['min_us'], servo['max_us']) for i, servo in SERVOS.items()}
        cls.model = ArmKinematics(load_calibrations(), limits)
        cls.start_pwm = tuple(REFERENCE_PWM[i] for i in JOINTS)

    def setUp(self):
        self.app = SimpleNamespace(
            cartesian=SimpleNamespace(model=Mock(return_value=self.model),
                                      settled_pwm=Mock(return_value=self.start_pwm)),
            sync_supported=True, syncing=False, move_cartesian=Mock(side_effect=self.start_motion),
        )
        self.controls = object.__new__(CellControls)
        self.controls.app = self.app
        self.controls.selected = self.controls.plan = None
        self.controls.inputs = [Mock(get=Mock(return_value=value)) for value in ('100', '-45', '')]
        self.controls.selection = Mock()
        self.controls.result = Mock()
        self.controls.calculate_button = Mock()
        self.controls.move_button = Mock()

        self.preview = object.__new__(CameraPreview)
        self.preview.on_select = self.controls.select_cell
        self.preview.canvas = Mock()
        self.preview.highlight = 'selection'
        self.preview.selected = None
        image = np.zeros((200, 240, 3), dtype=np.uint8)
        # A nontrivial pixel-to-board mapping inside a letterboxed preview.
        homography = np.array([[1, 0, -20], [0, 1, -10], [0, 0, 1]], dtype=float)
        self.preview.frame = CameraFrame(image, [], homography, True, 'Tracking', '', time.monotonic())
        self.preview.latest = deque([self.preview.frame], maxlen=1)
        self.preview.placement = PreviewPlacement.fit(600, 400, image)
        self.controls.preview = self.preview

    def start_motion(self, start, target):
        self.app.syncing = True

    def click_cell(self, row, col):
        pixel = board.board_to_pixel(self.preview.frame.homography, *board.cell_center_board(row, col))
        x, y = self.preview.placement.canvas_position(*pixel)
        self.preview.select_from_preview(SimpleNamespace(x=round(x), y=round(y)))

    def test_click_maps_to_selected_cell_highlight_and_arm_coordinates_only(self):
        self.preview.select_from_preview(SimpleNamespace(x=10, y=10))  # letterbox margin
        self.assertIsNone(self.controls.selected)
        self.click_cell(1, 2)
        self.assertEqual(self.controls.selected, (1, 2))
        self.controls.selection.set.assert_called_once_with('Selected row 1, column 2\nTarget X 190.0 mm   Y -60.0 mm')
        self.preview.canvas.itemconfigure.assert_called_with('selection', state='normal')
        self.preview.canvas.coords.assert_called_with('selection', 340, 140, 460, 140, 460, 260, 340, 260)
        self.app.cartesian.model.assert_not_called()
        self.app.move_cartesian.assert_not_called()

    def test_reachability_checks_all_endpoints_and_reports_both_results(self):
        result = check_reachability(self.model, 100, -45, None)
        self.assertEqual(set(result), {(r, c) for r in range(3) for c in range(3)})
        self.assertIsNone(result[1, 1])
        self.assertIsNotNone(result[2, 1])
        self.assertTrue(all(check_reachability(self.model, 5, -45, None).values()))

    def test_move_requires_explicit_ik_and_revalidates_before_synchronized_dispatch(self):
        self.click_cell(1, 1)
        self.controls.move()
        self.app.move_cartesian.assert_not_called()
        self.controls.calculate()
        self.app.move_cartesian.assert_not_called()
        target = CellTarget((1, 1), 100, -45, None)
        expected = self.model.plan_move(*target.pose, start_pwm=self.start_pwm).pwm
        with patch.object(self.model, 'validate_path', wraps=self.model.validate_path) as validate:
            self.controls.move()
            validate.assert_called_once_with(self.start_pwm, expected)
        self.app.move_cartesian.assert_called_once_with(self.start_pwm, expected)
        self.assertIsNone(self.controls.plan)
        self.controls.move()
        self.app.move_cartesian.assert_called_once()

    def test_held_or_stale_board_fit_blocks_move_even_with_visible_overlay(self):
        for frame_changes in ({'board_valid': False}, {'captured_at': time.monotonic() - MAX_FRAME_AGE - 1}):
            with self.subTest(frame_changes=frame_changes):
                self.click_cell(1, 1)
                self.controls.calculate()
                self.assertIsNotNone(self.controls.plan)
                self.preview.latest.append(replace(self.preview.frame, **frame_changes))
                self.controls.move()
                self.assertIn('fresh board fit', self.controls.result.set.call_args.args[0])
                self.app.move_cartesian.assert_not_called()
                self.preview.latest.append(self.preview.frame)

    def test_move_is_blocked_by_start_changes_and_uninitialized_joints(self):
        for start in (None, (self.start_pwm[0] + 1, *self.start_pwm[1:])):
            with self.subTest(start=start):
                self.click_cell(1, 1)
                self.controls.calculate()
                self.assertIsNotNone(self.controls.plan)
                self.app.cartesian.settled_pwm.return_value = start
                self.controls.move()
                self.app.move_cartesian.assert_not_called()
                self.app.cartesian.settled_pwm.return_value = self.start_pwm

    def test_move_blocks_changed_selection_settings_and_missing_sync(self):
        self.click_cell(1, 1)
        self.controls.calculate()
        self.click_cell(1, 2)
        self.assertIsNone(self.controls.plan)
        self.controls.calculate()
        self.controls.inputs[0].get.return_value = '110'
        self.controls.move()
        self.app.move_cartesian.assert_not_called()
        self.controls.calculate()
        self.app.sync_supported = False
        self.controls.move()
        self.app.move_cartesian.assert_not_called()

    def test_unreachable_target_and_failed_path_recheck_never_dispatch(self):
        self.click_cell(2, 1)
        self.controls.calculate()
        self.assertIsNone(self.controls.plan)
        self.controls.move()
        self.click_cell(1, 1)
        self.controls.calculate()
        with patch.object(self.model, 'validate_path', side_effect=ValueError('S4 below table clearance.')):
            self.controls.move()
        self.assertIn('table clearance', self.controls.result.set.call_args.args[0])
        self.app.move_cartesian.assert_not_called()


if __name__ == '__main__':
    unittest.main()
