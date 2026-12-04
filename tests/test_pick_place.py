import math
from pathlib import Path
import sys
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import motion_config as cfg
from robot.pick_place import (GripperStep, PlanError, Waypoint, check_transit, column_heights, offline_kinematics,
                              over_board, park_pwm, pitch_candidates, plan_pick_place)
from vision.board import cell_center_arm


# Commanded pulses are whole microseconds, so a reached point differs slightly from the target
PULSE_ROUNDING_MM = 1.5

ALL_CELLS = []
for row_index in range(3):
    for col_index in range(3):
        ALL_CELLS.append((row_index, col_index))


class PickPlaceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kinematics = offline_kinematics()
        cls.start = park_pwm()

    def plan(self, pick_cell, place_cell):
        return plan_pick_place(self.kinematics, self.start, cell_center_arm(*pick_cell), cell_center_arm(*place_cell))

    def test_pitch_search_starts_straight_down_and_alternates(self):
        pitches = pitch_candidates()
        self.assertEqual(pitches[0], cfg.PREFERRED_PITCH_DEG)
        self.assertEqual(pitches[1], cfg.PREFERRED_PITCH_DEG + cfg.TILT_STEP_DEG)
        self.assertEqual(pitches[2], cfg.PREFERRED_PITCH_DEG - cfg.TILT_STEP_DEG)
        self.assertAlmostEqual(max(pitches), cfg.PREFERRED_PITCH_DEG + cfg.MAX_TILT_DEG)

    def test_column_heights_use_short_equal_steps(self):
        heights = column_heights(55.0, 14.0)
        self.assertEqual(heights[0], 55.0)
        self.assertAlmostEqual(heights[-1], 14.0)
        for upper, lower in zip(heights, heights[1:]):
            self.assertLessEqual(upper - lower, cfg.DESCENT_STEP_MM + 1e-9)
        self.assertEqual(column_heights(14.0, 14.0), [14.0])

    def test_over_board_includes_the_margin_only(self):
        self.assertTrue(over_board(*cell_center_arm(1, 1)))
        self.assertTrue(over_board(*cell_center_arm(2, 2)))
        self.assertFalse(over_board(140.0, 300.0))

    def test_every_cell_can_be_picked_and_placed(self):
        for pick_cell in ALL_CELLS:
            for place_cell in ALL_CELLS:
                if pick_cell == place_cell:
                    continue
                with self.subTest(pick=pick_cell, place=place_cell):
                    self.plan(pick_cell, place_cell)

    def test_descents_are_vertical_with_fixed_pitch_and_reach_the_grasp_height(self):
        for pick_cell, place_cell in (((2, 1), (0, 0)), ((0, 1), (2, 2)), ((1, 1), (1, 0))):
            plan = self.plan(pick_cell, place_cell)
            steps = plan.steps
            for index, step in enumerate(steps):
                if not isinstance(step, GripperStep):
                    continue
                if step.label == "open the jaws":
                    continue

                # The move just before a grip or release is the bottom of a descent
                bottom = steps[index - 1]
                if step.action == "grip":
                    expected_z = cfg.GRASP_Z_MM
                else:
                    expected_z = cfg.PLACE_Z_MM

                reached = self.kinematics.forward_pwm(bottom.pwm)
                self.assertLess(abs(reached.tcp[2] - expected_z), PULSE_ROUNDING_MM)

                # Walk back up the descent to its hover point: same x, y and pitch all the way
                back = index - 1
                while steps[back].vertical:
                    waypoint = steps[back]
                    pose = self.kinematics.forward_pwm(waypoint.pwm)
                    dx = pose.tcp[0] - bottom.xyz[0]
                    dy = pose.tcp[1] - bottom.xyz[1]
                    self.assertLess(math.sqrt(dx**2 + dy**2), PULSE_ROUNDING_MM)
                    self.assertEqual(waypoint.pitch_deg, bottom.pitch_deg)
                    back = back - 1
                self.assertTrue(steps[back].label.startswith("hover"))
                self.assertEqual(steps[back].pitch_deg, bottom.pitch_deg)

    def test_gripper_steps_come_in_the_right_order(self):
        plan = self.plan((1, 1), (0, 2))
        actions = []
        for step in plan.steps:
            if isinstance(step, GripperStep):
                actions.append(step.action)
        self.assertEqual(actions, ["release", "grip", "release"])

        # The jaws open before the first hover, so they never open next to a piece
        first_gripper = None
        first_hover = None
        for index, step in enumerate(plan.steps):
            if isinstance(step, GripperStep) and first_gripper is None:
                first_gripper = index
            if isinstance(step, Waypoint) and step.label.startswith("hover") and first_hover is None:
                first_hover = index
        self.assertLess(first_gripper, first_hover)

    def test_moves_over_the_board_stay_above_the_transit_height(self):
        plan = self.plan((2, 0), (0, 2))
        previous = self.start
        for step in plan.steps:
            if isinstance(step, Waypoint):
                if not step.vertical:
                    check_transit(self.kinematics, previous, step.pwm, step.label)
                previous = step.pwm

    def test_transit_check_rejects_a_low_sweep_over_the_board(self):
        low_left = self.kinematics.inverse_kinematics(*cell_center_arm(1, 0), 20, -90, 0)[0].pwm
        low_right = self.kinematics.inverse_kinematics(*cell_center_arm(1, 2), 20, -90, 0)[0].pwm
        with self.assertRaisesRegex(PlanError, "dips"):
            check_transit(self.kinematics, low_left, low_right, "sweep")

    def test_unreachable_target_is_refused(self):
        with self.assertRaises(PlanError):
            plan_pick_place(self.kinematics, self.start, cell_center_arm(1, 1), (320.0, 0.0))

    def test_near_row_warns_about_the_base(self):
        plan = self.plan((2, 1), (1, 1))
        base_warnings = []
        for warning in plan.warnings:
            if "base axis" in warning:
                base_warnings.append(warning)
        self.assertTrue(base_warnings)


if __name__ == "__main__":
    unittest.main()
