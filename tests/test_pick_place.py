import math
from pathlib import Path
import sys
import unittest
from unittest import mock


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import motion_config as cfg
from robot.pick_place import (GripperStep, PlanError, Waypoint, check_transit, column_heights, fingertip_drop_mm,
                              hover_only, offline_kinematics, over_board, park_pwm, piece_tilt_deg,
                              pitch_candidates, place_height_mm, plan_pick_place, roll_candidates, tool_rotation)
from scripts import pick_place_demo
from vision.board import cell_center_arm
from vision.wrist_profile import HoverPose, WristAlignment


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

    def setUp(self):
        # These tests check the real grasp geometry, so they plan without the safety offset
        patcher = mock.patch.object(cfg, "DESCENT_SAFETY_OFFSET_MM", 0.0)
        patcher.start()
        self.addCleanup(patcher.stop)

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
                    expected_z = plan.grasp_z
                else:
                    expected_z = plan.place_z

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

    def test_every_plan_keeps_wrist_roll_within_its_limit_and_raises_the_grasp_only_a_little(self):
        for pick_cell in ALL_CELLS:
            for place_cell in ALL_CELLS:
                if pick_cell == place_cell:
                    continue
                with self.subTest(pick=pick_cell, place=place_cell):
                    plan = self.plan(pick_cell, place_cell)
                    for step in plan.steps:
                        if isinstance(step, Waypoint):
                            self.assertLessEqual(step.pwm[4], 1500)
                    self.assertGreaterEqual(plan.grasp_z, cfg.GRASP_Z_MM)
                    self.assertLessEqual(plan.grasp_z, cfg.GRASP_Z_MM + cfg.MAX_GRASP_RAISE_MM)

                    # The lowest edge of the tilted piece clears the table at release
                    lowest_edge = (plan.place_z - plan.grasp_z * math.cos(math.radians(plan.piece_tilt_deg))
                                   - cfg.PIECE_RADIUS_MM * math.sin(math.radians(plan.piece_tilt_deg)))
                    self.assertAlmostEqual(lowest_edge, cfg.PLACE_DROP_MM, places=6)

    def test_straight_down_moves_leave_the_wrist_roll_alone(self):
        # Middle row visits are straight down, and the tilted ready pose also keeps the current roll.
        plan = self.plan((1, 0), (1, 2))
        for step in plan.steps:
            if isinstance(step, Waypoint):
                pitch = cfg.READY_PITCH_DEG if step.label == "ready above the board" else cfg.PREFERRED_PITCH_DEG
                self.assertEqual(step.pitch_deg, pitch)
                self.assertEqual(step.pwm[4], self.start[4])
        self.assertAlmostEqual(plan.piece_tilt_deg, 0.0, places=6)
        self.assertAlmostEqual(plan.place_z, cfg.GRASP_Z_MM + cfg.PLACE_DROP_MM, places=6)

    def test_fingertip_drop_depends_on_tilt_and_roll_misalignment(self):
        across = cfg.JAWS_ACROSS_ARM_ROLL_DEG
        self.assertEqual(fingertip_drop_mm(cfg.PREFERRED_PITCH_DEG, across + 90.0), 0.0)
        self.assertAlmostEqual(fingertip_drop_mm(-70.0, across), 0.0)
        self.assertAlmostEqual(fingertip_drop_mm(-70.0, across + 180.0), 0.0)
        expected = cfg.JAW_HALF_SPAN_MM * math.sin(math.radians(20.0))
        self.assertAlmostEqual(fingertip_drop_mm(-70.0, across + 90.0), expected)
        self.assertAlmostEqual(fingertip_drop_mm(-110.0, across - 90.0), expected)

    def test_roll_candidates_stay_inside_the_wrist_roll_range(self):
        self.assertEqual(roll_candidates(self.kinematics, cfg.PREFERRED_PITCH_DEG), [None])
        low, high = self.kinematics.angle_limits[4]
        candidates = roll_candidates(self.kinematics, -80.0)
        for roll in candidates:
            self.assertGreaterEqual(roll, low - 1e-9)
            self.assertLessEqual(roll, high + 1e-9)
        drops = []
        for roll in candidates:
            drops.append(fingertip_drop_mm(-80.0, roll))
        self.assertEqual(drops, sorted(drops))

    def test_piece_tilt_follows_the_change_in_gripper_orientation(self):
        straight = tool_rotation((10.0, 0, 0, 0, -60.0), -90.0)
        self.assertAlmostEqual(piece_tilt_deg(straight, straight), 0.0)

        # Same base angle and roll, pitch changes by 25 degrees: the piece tilts by 25 degrees
        leaning = tool_rotation((10.0, 0, 0, 0, -60.0), -65.0)
        self.assertAlmostEqual(piece_tilt_deg(straight, leaning), 25.0)

        # Turning only about the vertical gripper axis does not tilt the piece
        turned = tool_rotation((40.0, 0, 0, 0, -60.0), -90.0)
        self.assertAlmostEqual(piece_tilt_deg(straight, turned), 0.0)

        self.assertAlmostEqual(place_height_mm(14.0, 0.0), 14.0 + cfg.PLACE_DROP_MM)

    def test_safety_offset_lifts_grasp_and_release_and_keeps_a_descent(self):
        with mock.patch.object(cfg, "DESCENT_SAFETY_OFFSET_MM", 40.0):
            lifted = self.plan((1, 1), (1, 0))
        # A raised column can require a different pitch, which changes the nominal grasp height.
        grasp_index = next(index for index, step in enumerate(lifted.steps)
                           if isinstance(step, GripperStep) and step.action == "grip")
        grasp = lifted.steps[grasp_index - 1]
        nominal_grasp = cfg.GRASP_Z_MM + fingertip_drop_mm(grasp.pitch_deg, grasp.roll_deg)
        self.assertAlmostEqual(lifted.grasp_z, nominal_grasp + 40.0)
        self.assertAlmostEqual(lifted.place_z, place_height_mm(nominal_grasp, lifted.piece_tilt_deg) + 40.0)
        self.assertIn("SAFETY", lifted.warnings[0])

        # Every hover point is at least MIN_DESCENT_MM above the bottom of its descent
        for index, step in enumerate(lifted.steps):
            if isinstance(step, GripperStep) and step.label != "open the jaws":
                bottom = lifted.steps[index - 1]
                back = index - 1
                while lifted.steps[back].vertical:
                    back = back - 1
                hover = lifted.steps[back]
                self.assertGreaterEqual(hover.xyz[2] - bottom.xyz[2], cfg.MIN_DESCENT_MM - 1e-9)

    def test_hover_only_keeps_ready_and_hover_moves_and_drops_the_rest(self):
        plan = self.plan((1, 1), (0, 2))
        trimmed = hover_only(plan)
        labels = []
        for step in trimmed.steps:
            self.assertIsInstance(step, Waypoint)
            self.assertFalse(step.vertical)
            labels.append(step.label)
        self.assertEqual(labels, ["ready above the board", "hover above the piece", "hover above the target",
                                  "ready above the board"])

        # Every remaining move starts from a pose the full plan reached at the same point
        previous = self.start
        for step in trimmed.steps:
            check_transit(self.kinematics, previous, step.pwm, step.label)
            previous = step.pwm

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

    def test_hover_demo_holds_after_the_final_waypoint(self):
        arm = mock.Mock(kinematics=self.kinematics)
        arm.joint_pwm.return_value = self.start
        with (mock.patch.object(pick_place_demo, "Arm", return_value=arm),
              mock.patch.object(pick_place_demo, "saved_correction_or_none", return_value=None),
              mock.patch("builtins.print"),
              mock.patch("builtins.input", side_effect=[""] * 4) as confirm):
            result = pick_place_demo.main(["--pick-cell", "1", "1", "--place-cell", "0", "2", "--hover-only"])

        self.assertEqual(result, 0)
        self.assertEqual(confirm.call_count, 4)
        self.assertEqual(arm.move_joints.call_count, 4)
        arm.park.assert_not_called()
        arm.disconnect.assert_called_once()

    def test_taught_hover_demo_sets_the_camera_roll_before_approaching(self):
        taught = HoverPose((81.0, -57.9, 59.9), -75.0, self.kinematics.pwm_to_angles((*self.start[:4], 1000))[4])
        profile = mock.Mock(alignment=WristAlignment(taught, ((0.1, 0.0), (0.0, 0.1)), (334.4, 332.9)))
        arm = mock.Mock(kinematics=self.kinematics, gripper=None)
        arm.joint_pwm.return_value = self.start
        with (mock.patch.object(pick_place_demo, "Arm", return_value=arm),
              mock.patch.object(pick_place_demo, "load_wrist_profile", return_value=profile),
              mock.patch.object(pick_place_demo, "saved_correction_or_none", return_value=None),
              mock.patch("builtins.print"),
              mock.patch("builtins.input", side_effect=[""] * 3)):
            result = pick_place_demo.main(["--pick-xy", "78.4", "-55.6", "--taught-hover"])

        self.assertEqual(result, 0)
        ready, rolled, pickup = (call.args[0] for call in arm.move_joints.call_args_list)
        self.assertEqual(ready[4], self.start[4])
        self.assertEqual(rolled, (*ready[:4], 1000))
        self.assertEqual(pickup[4], 1000)
        pose = self.kinematics.forward_pwm(pickup)
        self.assertLess(math.dist(pose.tcp, (78.4, -55.6, 59.9)), PULSE_ROUNDING_MM)
        self.assertAlmostEqual(pose.pitch_deg, taught.pitch_deg, delta=0.2)
        arm.grip.assert_not_called()
        arm.release.assert_not_called()
        arm.park.assert_not_called()
        arm.disconnect.assert_called_once()

    def test_moves_over_the_board_stay_above_the_transit_height(self):
        plan = self.plan((2, 0), (0, 2))
        previous = self.start
        for step in plan.steps:
            if isinstance(step, Waypoint):
                if not step.vertical:
                    check_transit(self.kinematics, previous, step.pwm, step.label)
                previous = step.pwm

    def test_transit_check_rejects_a_low_sweep_over_the_board(self):
        # Straight down with the park roll, which is inside the wrist roll range
        park_angles = self.kinematics.pwm_to_angles(self.start)
        low_left = self.kinematics.inverse_kinematics(*cell_center_arm(1, 0), 20, -90, None, current=park_angles)[0].pwm
        low_right = self.kinematics.inverse_kinematics(*cell_center_arm(1, 2), 20, -90, None, current=park_angles)[0].pwm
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
