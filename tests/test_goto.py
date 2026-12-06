import json
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import goto_config as cfg
from robot.goto import (CorrectionTable, GotoError, LatestClick, ROLL_INDEX, ServoSettings, TagOffset,
                        click_on_paper, correction_step, fit_tag_offset, horizontal_length, length, load_table, load_tag_offset, plan_correction,
                        plan_goto, plan_park_pulses, save_table, servo, subtract, table_entry, train_targets)
from robot.goto_session import GotoSession, HoldRequested
from robot.goto_sim import SimArm, SimClock, SimEye
from robot.pick_place import park_pwm
from config import vision_config
from vision.board import arm_to_board, cell_center_arm, cell_center_board
from vision.camera import CameraModel, point_below, project_board_point

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import goto_point


ROOT = Path(__file__).resolve().parents[1]

# The arm straight up, as the robot GUI leaves it, with the wrist roll S5 at 1135. Its grip point
# is 388 mm high, above every travel height.
UPRIGHT_PWM = (1400, 1600, 1400, 1200, 1135)
OFFSET = TagOffset((-15.0, -20.0, -172.0), 7, 7.3, 8.5, 7.3)


def session_for(arm, answers=None, table=None, seed=1):
    """GotoSession with the simulated camera. answers are given to every question in turn, and
    'a' (go without asking again) when they run out."""

    if answers is None:
        answers = []
    clock = SimClock()
    eye = SimEye(arm, OFFSET, seed)
    asked = []

    def ask(prompt):
        asked.append(prompt)
        if answers:
            return answers.pop(0)
        return "a"

    said = []
    session = GotoSession(arm, eye, OFFSET, table=table, ask=ask, say=said.append, clock=clock.clock,
                          sleep=clock.sleep)
    return session, eye, asked, said


class CorrectionStepTests(unittest.TestCase):
    def test_step_is_half_the_error_with_the_height_weighted_down(self):
        settings = ServoSettings(gain=0.5, z_weight=0.3)
        error, step = correction_step((100.0, 0.0, 60.0), (90.0, 4.0, 70.0), settings)
        self.assertEqual(error, (10.0, -4.0, -10.0))
        self.assertAlmostEqual(step[0], 5.0)
        self.assertAlmostEqual(step[1], -2.0)
        self.assertAlmostEqual(step[2], -1.5)


class ServoLoopTests(unittest.TestCase):
    """The loop alone, with an arm whose real position is the command plus a fixed error."""

    def run_loop(self, arm_error, settings=ServoSettings(), confirm=None):
        state = {"command": (150.0, 0.0, 60.0), "moves": 0}

        def measure():
            return (state["command"][0] + arm_error[0], state["command"][1] + arm_error[1],
                    state["command"][2] + arm_error[2])

        def move(command):
            state["command"] = command
            state["moves"] = state["moves"] + 1

        result = servo((150.0, 0.0, 60.0), state["command"], measure, move, settings, confirm)
        return result, state

    def test_a_40_mm_error_converges_in_a_few_corrections(self):
        result, state = self.run_loop((-24.0, 32.0, -10.0))
        self.assertTrue(result.converged)
        # Half the error per step: 40, 20, 10, 5, 2.5 mm
        self.assertEqual(state["moves"], 4)
        self.assertLess(horizontal_length(result.iterations[-1].error), cfg.XY_TOLERANCE_MM)

    def test_stops_after_the_last_correction(self):
        settings = ServoSettings(max_iterations=2)
        result, state = self.run_loop((-24.0, 32.0, 0.0), settings)
        self.assertFalse(result.converged)
        self.assertEqual(state["moves"], 2)
        self.assertEqual(len(result.iterations), 3)
        self.assertIn("after 2 corrections", result.reason)

    def test_a_step_over_the_limit_asks_and_stops_when_refused(self):
        asked = []

        def refuse(step):
            asked.append(step)
            return False

        result, state = self.run_loop((-80.0, 0.0, 0.0), confirm=refuse)
        self.assertFalse(result.converged)
        self.assertEqual(state["moves"], 0)
        self.assertAlmostEqual(length(asked[0]), 40.0)

    def test_a_step_over_the_limit_goes_on_when_allowed(self):
        result, state = self.run_loop((-80.0, 0.0, 0.0), confirm=lambda step: True)
        self.assertTrue(result.converged)


class PlanTests(unittest.TestCase):
    def setUp(self):
        self.arm = SimArm()

    def test_every_waypoint_keeps_the_wrist_roll_pulse(self):
        for row in range(3):
            for col in range(3):
                x, y = cell_center_arm(row, col)
                plan = plan_goto(self.arm.kinematics, park_pwm(), (x, y, 60.0))
                for pulses in plan.waypoints:
                    self.assertEqual(pulses[ROLL_INDEX], park_pwm()[ROLL_INDEX])
                reached = self.arm.kinematics.forward_pwm(plan.final_pwm).tcp
                self.assertLess(length(subtract(reached, (x, y, 60.0))), 1.0)
                self.assertLessEqual(abs(plan.pitch_deg + 90.0), cfg.MAX_TILT_DEG)

    def test_correction_keeps_the_pitch_and_the_roll(self):
        plan = plan_goto(self.arm.kinematics, park_pwm(), (150.0, 0.0, 60.0))
        pulses, pitch = plan_correction(self.arm.kinematics, plan.final_pwm, (155.0, 5.0, 62.0), plan.pitch_deg)
        self.assertEqual(pitch, plan.pitch_deg)
        self.assertEqual(pulses[ROLL_INDEX], plan.final_pwm[ROLL_INDEX])
        reached = self.arm.kinematics.forward_pwm(pulses).tcp
        self.assertLess(length(subtract(reached, (155.0, 5.0, 62.0))), 1.0)

    def test_unreachable_target_is_refused(self):
        with self.assertRaises(GotoError):
            plan_goto(self.arm.kinematics, park_pwm(), (400.0, 0.0, 60.0))

    def test_upright_start_is_lowered_first_then_reaches_every_cell(self):
        kinematics = self.arm.kinematics
        self.assertGreater(kinematics.forward_pwm(UPRIGHT_PWM).tcp[2], 300.0)
        for row in range(3):
            for col in range(3):
                x, y = cell_center_arm(row, col)
                plan = plan_goto(kinematics, UPRIGHT_PWM, (x, y, 60.0), "cell")
                self.assertTrue(plan.labels[0].startswith("lower the start"))
                # The first step ends at a travel height, never above TRAVEL_Z_MM
                first = kinematics.forward_pwm(plan.waypoints[0]).tcp
                self.assertLessEqual(first[2], 150.0 + 1.0)
                previous = UPRIGHT_PWM
                for pulses in plan.waypoints:
                    self.assertEqual(pulses[ROLL_INDEX], 1135)
                    kinematics.validate_path(previous, pulses)
                    previous = pulses
                reached = kinematics.forward_pwm(plan.final_pwm).tcp
                self.assertLess(length(subtract(reached, (x, y, 60.0))), 1.0)

    def test_upright_start_returns_to_park_with_the_roll_unchanged(self):
        pulses = plan_park_pulses(self.arm.kinematics, UPRIGHT_PWM)
        self.assertLessEqual(self.arm.kinematics.forward_pwm(pulses[0]).tcp[2], 150.0 + 1.0)
        for step_pwm in pulses:
            self.assertEqual(step_pwm[ROLL_INDEX], 1135)
        expected = park_pwm()[:ROLL_INDEX] + (1135,)
        self.assertEqual(tuple(pulses[-1]), expected)

    def test_simulated_session_from_upright_never_moves_the_roll(self):
        arm = SimArm()
        arm.pwm = UPRIGHT_PWM
        arm.roll_pulse = 1135
        session, eye, asked, said = session_for(arm, answers=[""])
        result = session.go(cell_center_arm(0, 0) + (60.0,), "cell 0 0")
        self.assertTrue(result.converged)
        for step_pwm in plan_park_pulses(arm.kinematics, arm.joint_pwm()):
            arm.start_move(step_pwm)
        self.assertEqual(arm.pwm[ROLL_INDEX], 1135)


def oblique_camera():
    """The overhead camera, 466.7 mm up and tilted 15 degrees, so a point 60 mm above the paper
    appears well away from the paper point below it."""

    angle = math.radians(15.0)
    tilt = np.array([[1.0, 0.0, 0.0],
                     [0.0, math.cos(angle), -math.sin(angle)],
                     [0.0, math.sin(angle), math.cos(angle)]])
    rotation = tilt @ np.diag([-1.0, -1.0, 1.0])
    position = np.array([[60.0], [-40.0], [-vision_config.CAMERA_HEIGHT_MM]])
    matrix = np.array([[660.0, 0.0, 320.0], [0.0, 660.0, 240.0], [0.0, 0.0, 1.0]])
    return CameraModel(matrix, rotation, -rotation @ position, position)


class TargetTests(unittest.TestCase):
    def test_clicking_a_cell_centre_gives_its_arm_point(self):
        camera = oblique_camera()
        for row in range(3):
            for col in range(3):
                board_x, board_y = cell_center_board(row, col)
                u, v = project_board_point(camera, board_x, board_y, 0.0)
                click = click_on_paper(camera, u, v)
                expected = cell_center_arm(row, col)
                self.assertLess(horizontal_length(subtract(click.arm_mm + (0.0,), expected + (0.0,))), 1.0)
                self.assertEqual(click.cell, (row, col))
                self.assertIn("cell ({}, {})".format(row, col), click.describe())

    def test_the_click_ray_at_the_target_height_would_miss(self):
        # Why the click must meet the paper: at 60 mm the same pixel is far from the cell centre
        camera = oblique_camera()
        board_x, board_y = cell_center_board(1, 1)
        u, v = project_board_point(camera, board_x, board_y, 0.0)
        high_x, high_y = point_below(camera, u, v, 60.0)
        self.assertGreater(math.sqrt((high_x - board_x)**2 + (high_y - board_y)**2), 5.0)

    def test_typed_cells_are_the_configured_cell_centres(self):
        center = vision_config.BOARD_CENTER_ARM_MM
        cell = vision_config.CELL_MM
        parsed, problem = goto_point.parse_target("1 1", 60.0)
        self.assertIsNone(problem)
        self.assertEqual(parsed[1], (center[0], center[1], 60.0))
        parsed, problem = goto_point.parse_target("0 0", 60.0)
        self.assertEqual(parsed[1], (center[0] + cell, center[1] + cell, 60.0))
        # With the measured board: (139, 0) and (197, 58)
        self.assertEqual(goto_point.parse_target("1 1", 60.0)[0][1][:2], (139.0, 0.0))
        self.assertEqual(goto_point.parse_target("0 0", 60.0)[0][1][:2], (197.0, 58.0))
        self.assertEqual(arm_to_board(197.0, 58.0), cell_center_board(0, 0))

    def test_only_the_newest_click_after_the_prompt_is_taken(self):
        clicks = LatestClick()
        clicks.put("made during a move")
        # The target prompt forgets it
        clicks.discard()
        self.assertIsNone(clicks.take())
        clicks.put("first")
        clicks.put("second")
        self.assertEqual(clicks.take(), "second")
        self.assertIsNone(clicks.take())


class SessionTests(unittest.TestCase):
    def test_simulated_40_mm_error_converges_and_never_moves_the_roll(self):
        arm = SimArm()
        session, eye, asked, said = session_for(arm, answers=[""])
        target = cell_center_arm(1, 1) + (60.0,)
        result = session.go(target, "cell 1 1")
        self.assertTrue(result.converged)
        first = horizontal_length(result.iterations[0].error)
        self.assertGreater(first, 30.0)
        self.assertLessEqual(len(result.iterations) - 1, 5)
        # The simulated arm refuses any S5 change, and the real grip point ends near the target
        real = arm.real_grip()
        self.assertLess(horizontal_length(subtract(target, real)), cfg.XY_TOLERANCE_MM + 3.0)
        self.assertEqual(len(asked), 1)

    def test_cancelled_move_does_not_move(self):
        arm = SimArm()
        session, eye, asked, said = session_for(arm, answers=["n"])
        result = session.go(cell_center_arm(1, 1) + (60.0,), "cell 1 1")
        self.assertIsNone(result)
        self.assertEqual(arm.moves, 0)

    def test_hidden_tag_holds_and_asks_then_stops(self):
        arm = SimArm()
        session, eye, asked, said = session_for(arm, answers=["", "", "s"])
        eye.hidden = 5
        result = session.go(cell_center_arm(1, 1) + (60.0,), "cell 1 1")
        self.assertFalse(result.converged)
        self.assertEqual(result.reason, "tag 4 not visible")
        self.assertGreaterEqual(arm.holds, 2)
        self.assertIn("Tag 4 is not visible", asked[1])

    def test_hidden_tag_can_be_looked_at_again(self):
        arm = SimArm()
        session, eye, asked, said = session_for(arm, answers=["", ""])
        eye.hidden = 1
        result = session.go(cell_center_arm(1, 1) + (60.0,), "cell 1 1")
        self.assertTrue(result.converged)

    def test_space_holds_the_arm(self):
        arm = SimArm()
        session, eye, asked, said = session_for(arm, answers=[""])
        eye.hold_requested = lambda: True
        with self.assertRaises(HoldRequested):
            session.go(cell_center_arm(1, 1) + (60.0,), "cell 1 1")
        self.assertEqual(arm.holds, 1)

    def test_converged_moves_are_logged(self):
        arm = SimArm()
        session, eye, asked, said = session_for(arm, answers=[""])
        with tempfile.TemporaryDirectory() as folder:
            session.log_file = Path(folder) / "run.jsonl"
            session.go(cell_center_arm(0, 0) + (60.0,), "cell 0 0")
            lines = session.log_file.read_text().splitlines()
        record = json.loads(lines[0])
        self.assertTrue(record["converged"])
        self.assertEqual(record["pwm"][ROLL_INDEX], park_pwm()[ROLL_INDEX])
        self.assertEqual(len(record["measured_tag_mm"]), 3)
        self.assertEqual(record["target_mm"][2], 60.0)

    def test_training_makes_a_table_that_cuts_the_first_error(self):
        targets = train_targets()
        self.assertEqual(len(targets), 18)
        session, eye, asked, said = session_for(SimArm())
        entries, complete = session.train(targets)
        self.assertTrue(complete)
        self.assertEqual(len(entries), 18)
        table = CorrectionTable(entries)

        # Cell centres and points between them, with and without the table
        checks = [cell_center_arm(1, 1) + (60.0,), cell_center_arm(0, 2) + (90.0,)]
        between_x, between_y = cell_center_arm(0.5, 1.5)
        checks.append((between_x, between_y, 75.0))
        for target in checks:
            plain, eye, asked, said = session_for(SimArm(), seed=3)
            without = plain.go(target, "check")
            trained, eye, asked, said = session_for(SimArm(), table=table, seed=3)
            with_table = trained.go(target, "check")
            first_without = horizontal_length(without.iterations[0].error)
            first_with = horizontal_length(with_table.iterations[0].error)
            self.assertGreater(first_without, 30.0)
            self.assertLess(first_with, 8.0)
            self.assertLess(len(with_table.iterations), len(without.iterations))


class TableTests(unittest.TestCase):
    def test_linear_field_is_interpolated_exactly_inside_and_held_outside(self):
        entries = []
        for target in train_targets():
            offset = (0.1 * target[1][0], -0.05 * target[1][1] + 2.0, 0.02 * target[1][2])
            entries.append(table_entry(target[1], (target[1][0] + offset[0], target[1][1] + offset[1],
                                                   target[1][2] + offset[2])))
        table = CorrectionTable(entries)
        value = table.offset((170.0, 20.0, 75.0))
        self.assertAlmostEqual(value[0], 17.0, places=6)
        self.assertAlmostEqual(value[1], 1.0, places=6)
        self.assertAlmostEqual(value[2], 1.5, places=6)
        # Above the highest layer the top layer is used
        above = table.offset((150.0, 0.0, 120.0))
        self.assertAlmostEqual(above[2], 0.02 * 90.0, places=6)

    def test_one_point_and_empty_tables(self):
        self.assertEqual(CorrectionTable([]).offset((1.0, 2.0, 3.0)), (0.0, 0.0, 0.0))
        single = CorrectionTable([((150.0, 0.0, 60.0), (5.0, -3.0, 1.0))])
        self.assertEqual(single.offset((100.0, 50.0, 90.0)), (5.0, -3.0, 1.0))

    def test_save_and_load(self):
        entries = [((150.0, 0.0, 60.0), (5.0, -3.0, 1.0)), ((210.0, 0.0, 60.0), (4.0, -2.0, 0.0))]
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "table.json"
            save_table(path, entries, "now", OFFSET, True)
            table = load_table(path)
            self.assertIsNone(load_table(Path(folder) / "missing.json"))
        self.assertEqual(table.entries, entries)


class TagOffsetTests(unittest.TestCase):
    def test_offset_is_the_mean_difference_with_held_out_errors(self):
        pairs = [((0.0, 0.0, 170.0), (-10.0, -20.0, 0.0)), ((10.0, 0.0, 170.0), (2.0, -20.0, 0.0)),
                 ((0.0, 10.0, 170.0), (-12.0, -8.0, 0.0))]
        offset = fit_tag_offset(pairs)
        # Differences true minus tag: (-10, -20, -170), (-8, -20, -170), (-12, -18, -170)
        self.assertAlmostEqual(offset.offset_mm[0], -10.0)
        self.assertAlmostEqual(offset.offset_mm[1], -58.0 / 3.0)
        self.assertAlmostEqual(offset.offset_mm[2], -170.0)
        self.assertEqual(offset.points, 3)
        self.assertGreater(offset.held_out_rms_xy_mm, offset.fit_rms_xy_mm)

    def test_taught_points_give_the_offset(self):
        offset = load_tag_offset(ROOT / cfg.TEACH_DATA_FOLDER)
        self.assertEqual(offset.points, 7)
        self.assertLess(offset.held_out_rms_xy_mm, 10.0)
        self.assertLess(offset.offset_mm[2], -150.0)

    def test_no_taught_points_falls_back_to_straight_below(self):
        with tempfile.TemporaryDirectory() as folder:
            offset = load_tag_offset(folder)
        self.assertEqual(offset.points, 0)
        self.assertEqual(offset.offset_mm, tuple(cfg.DEFAULT_TAG_TO_GRIP_MM))
        self.assertTrue(math.isnan(offset.held_out_rms_xy_mm))


if __name__ == "__main__":
    unittest.main()
