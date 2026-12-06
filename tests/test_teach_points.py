"""Tests for taught points: the kinematic fit, the effector fit, tag averaging, the data file and
the jog steps. A simulated arm whose real offsets and sag differ from the model is "taught" by
solving its true IK to each cell centre. Nothing moves the arm."""

import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import calibration_config as cal
from config import motion_config as motion
from config import vision_config
from robot.jog import (JogRefused, JogTarget, next_cell, plan_approach, plan_jog, plan_ready, step_target,
                       target_from_pwm)
from robot.kinematic_correction import (KinematicCorrection, implausible_values, park_check, save_kinematic_correction,
                                        save_warning, saved_correction_or_none)
from robot.kinematic_fit import board_point_to_arm, current_board_placement, predict_tag, uncorrected_angles
from robot.kinematics import LINKS
from robot.pick_place import offline_kinematics, park_pwm, pitch_candidates, solve_pose
from robot.teach_fit import (TagPose, TeachPoint, average_tag_poses, effector_errors, fit_effector, fit_teach_points,
                             gripper_direction, load_teach_run, rescale_tag, rms_3d, save_teach_run, true_arm_point,
                             true_board_point)
from vision.board import GRID_MM, cell_center_board
from vision.camera import (CameraModel, EffectorCalibration, camera_from_paper_points, default_effector_calibration,
                           load_effector_calibration, project_board_point, rescale_camera, save_effector_calibration,
                           tag_corner_pixels, tag_pose_board)


# The camera's board axes in the tests: z into the table, as in tests/test_vision.py
UP_SIGN = -1

# Height the simulated person teaches at, mm
TEACH_HEIGHT = 15.0

# Tag centre displaced from the gripper axis along the tag's x axis, mm, so the effector offset
# in the tag's axes is not simply straight down
TAG_MOUNT_SIDEWAYS = 6.0


def arm_vector_to_board(placement, vector):
    """An arm frame direction (x, y, z up) in the board axes (z into the table). The board axes
    are perpendicular unit vectors in the arm's horizontal plane."""

    board_x = vector[0] * placement.x_in_arm[0] + vector[1] * placement.x_in_arm[1]
    board_y = vector[0] * placement.y_in_arm[0] + vector[1] * placement.y_in_arm[1]
    return np.array([board_x, board_y, UP_SIGN * vector[2]])


def arm_point_to_board(placement, point):
    """An arm frame point in the board axes (z into the table)."""

    dx = point[0] - placement.center_arm_mm[0]
    dy = point[1] - placement.center_arm_mm[1]
    board_x = GRID_MM / 2 + dx * placement.x_in_arm[0] + dy * placement.x_in_arm[1]
    board_y = GRID_MM / 2 + dx * placement.y_in_arm[0] + dy * placement.y_in_arm[1]
    return np.array([board_x, board_y, UP_SIGN * point[2]])


def true_tag_pose(placement, real_angles):
    """Tag centre (3x1) and rotation in board axes for an arm at real angles. The tag face looks
    back along the gripper, its x axis lies across the gripper, square to the arm's plane."""

    yaw = math.radians(real_angles[0])
    pitch = math.radians(real_angles[1] + real_angles[2] + real_angles[3])
    gripper = (math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch))
    sideways = (-math.sin(yaw), math.cos(yaw), 0.0)

    z_axis = -arm_vector_to_board(placement, gripper)
    x_axis = arm_vector_to_board(placement, sideways)
    y_axis = np.cross(z_axis, x_axis)
    rotation = np.column_stack([x_axis, y_axis, z_axis])

    center = arm_point_to_board(placement, predict_tag(real_angles, LINKS)) + TAG_MOUNT_SIDEWAYS * x_axis
    return center.reshape(3, 1), rotation


def teach(true_offsets, true_sag, cells=cal.TEACH_CELLS, with_tag=True):
    """Points a person would teach on an arm with these real offsets and sag: its true IK put on
    each cell centre at TEACH_HEIGHT. Returns the TeachPoints."""

    placement = current_board_placement()
    correction = KinematicCorrection(tuple(true_offsets) + (0.0,), LINKS, placement.center_arm_mm,
                                     sag_deg_per_100mm=true_sag)
    real_arm = offline_kinematics(correction)
    current = real_arm.pwm_to_angles(park_pwm())

    points = []
    for row, col in cells:
        board = true_board_point(row, col, TEACH_HEIGHT)
        x, y = board_point_to_arm(placement, board[0], board[1])
        solution = None
        for pitch in pitch_candidates():
            solution = solve_pose(real_arm, x, y, TEACH_HEIGHT, pitch, None, current)
            if solution is not None:
                break
        if solution is None:
            continue

        tag = None
        if with_tag:
            center, rotation = true_tag_pose(placement, solution.angles_deg)
            rows = []
            for line in rotation:
                rows.append((float(line[0]), float(line[1]), float(line[2])))
            tag = TagPose((float(center[0][0]), float(center[1][0]), float(center[2][0])), tuple(rows),
                          (0.0, 0.0), 20, 20, 0.2, 0.5)
        points.append(TeachPoint((row, col), TEACH_HEIGHT, solution.pwm, board, tag))
    return points


def raw_angles(points):
    pwm_list = []
    for point in points:
        pwm_list.append(point.pwm)
    return uncorrected_angles(pwm_list)


class TeachFitTests(unittest.TestCase):
    def test_true_point_of_a_cell(self):
        placement = current_board_placement()
        board_x, board_y = cell_center_board(1, 0)
        self.assertEqual(true_board_point(1, 0, 14.0), (board_x, board_y, 14.0))
        self.assertEqual((board_x, board_y), (0.5 * vision_config.CELL_MM, 1.5 * vision_config.CELL_MM))
        point = TeachPoint((1, 0), 14.0, (1400, 1000, 2000, 2000, 1500), true_board_point(1, 0, 14.0))
        x, y, z = true_arm_point(placement, point)
        center = placement.center_arm_mm
        # Cell 1,0 is the middle of the far-left column: the board's x axis is the arm's -y
        self.assertAlmostEqual(x, center[0])
        self.assertAlmostEqual(y, center[1] + vision_config.CELL_MM)
        self.assertEqual(z, 14.0)

    def test_every_cell_is_taught_in_simulation(self):
        self.assertEqual(len(teach((0.0, 0.0, 0.0, 0.0), (0.0, 0.0))), 9)

    def test_fit_recovers_offsets_and_shoulder_sag(self):
        true_offsets = (2.0, -5.0, 4.0, 3.0)
        true_sag = (3.0, 0.0)
        points = teach(true_offsets, true_sag)
        placement = current_board_placement()
        result = fit_teach_points(points, raw_angles(points), placement, UP_SIGN)

        self.assertGreater(rms_3d(result.errors_before), 15.0)
        self.assertLess(rms_3d(result.errors_after), 0.3)
        self.assertLess(rms_3d(result.held_out), 1.0)
        for index in range(4):
            self.assertAlmostEqual(result.offsets_deg[index], true_offsets[index], delta=0.3)
        self.assertAlmostEqual(result.sag_deg_per_100mm[0], true_sag[0], delta=0.3)
        self.assertEqual(result.offsets_deg[4], 0.0)

    def test_fit_without_tags_still_finds_the_offsets(self):
        true_offsets = (-3.0, 6.0, -5.0, 2.0)
        points = teach(true_offsets, (3.0, 0.0), with_tag=False)
        result = fit_teach_points(points, raw_angles(points), current_board_placement(), UP_SIGN, held_out=False)
        self.assertLess(rms_3d(result.errors_after), 0.5)
        for error in result.pitch_after:
            self.assertIsNone(error)

    def test_five_corner_and_centre_points_are_enough(self):
        cells = ((0, 0), (0, 2), (2, 0), (2, 2), (1, 1))
        true_offsets = (1.0, -7.0, 3.0, -2.0)
        points = teach(true_offsets, (4.0, 0.0), cells)
        result = fit_teach_points(points, raw_angles(points), current_board_placement(), UP_SIGN)
        self.assertLess(rms_3d(result.errors_after), 0.5)
        self.assertAlmostEqual(result.offsets_deg[1], true_offsets[1], delta=0.5)

    def test_too_few_points_are_refused(self):
        points = teach((0.0, 0.0, 0.0, 0.0), (0.0, 0.0), ((0, 0), (1, 1), (2, 2)))
        with self.assertRaises(ValueError):
            fit_teach_points(points, raw_angles(points), current_board_placement(), UP_SIGN)

    def test_gripper_direction_points_down_for_a_face_up_tag(self):
        # Face up is board -z when board z points into the table
        flat = ((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0))
        self.assertEqual(gripper_direction(UP_SIGN, flat), (-0.0, -0.0, -1.0))


class EffectorFitTests(unittest.TestCase):
    def test_follows_the_tilt_and_recovers_the_mount_offset(self):
        points = teach((2.0, -9.0, 4.0, 3.0), (5.0, 0.0))
        fit = fit_effector(points, UP_SIGN, True)
        offset = fit.calibration.offset_mm
        self.assertAlmostEqual(offset[0], -TAG_MOUNT_SIDEWAYS, delta=0.01)
        self.assertAlmostEqual(offset[1], 0.0, delta=0.01)
        self.assertAlmostEqual(offset[2], -vision_config.TAG_TO_EFFECTOR_MM, delta=0.01)
        self.assertLess(rms_3d(fit.errors), 0.01)
        self.assertLess(rms_3d(fit.held_out), 0.01)

    def test_straight_down_misses_on_tilted_cells(self):
        points = teach((2.0, -9.0, 4.0, 3.0), (5.0, 0.0))
        before = effector_errors(points, UP_SIGN, EffectorCalibration((0.0, 0.0, -vision_config.TAG_TO_EFFECTOR_MM), False))
        level = fit_effector(points, UP_SIGN, False)
        # The near row is reached with a tilted gripper, so hanging the effector straight down
        # misses there even after the fit
        self.assertGreater(rms_3d(before), 10.0)
        self.assertGreater(rms_3d(level.held_out), 5.0)

    def test_needs_enough_tag_points(self):
        points = teach((0.0, 0.0, 0.0, 0.0), (0.0, 0.0), with_tag=False)
        self.assertIsNone(fit_effector(points, UP_SIGN, True))

    def test_effector_calibration_file_round_trip(self):
        calibration = EffectorCalibration((-6.0, 0.5, -158.0), True)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "effector.json"
            self.assertIsNone(load_effector_calibration(path))
            save_effector_calibration(calibration, 20.0, 2.0, "run.json", path)
            self.assertEqual(load_effector_calibration(path), calibration)

    def test_default_effector_is_along_the_gripper(self):
        self.assertEqual(default_effector_calibration().offset_mm[0], 0.0)
        self.assertLess(default_effector_calibration().offset_mm[2], 0.0)


class TagAveragingTests(unittest.TestCase):
    def rotation_about_x(self, degrees):
        angle = math.radians(degrees)
        flat = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
        turn = np.array([[1.0, 0.0, 0.0],
                         [0.0, math.cos(angle), -math.sin(angle)],
                         [0.0, math.sin(angle), math.cos(angle)]])
        return turn @ flat

    def test_mirrored_tilt_and_far_centre_are_dropped(self):
        center = np.array([[90.0], [90.0], [-180.0]])
        samples = []
        for tilt in (9.0, 10.0, 11.0, 10.0, 10.0):
            samples.append((center, self.rotation_about_x(tilt), (100.0, 200.0)))
        # The mirrored tilt, and a centre 20 mm off
        samples.append((center, self.rotation_about_x(-10.0), (100.0, 200.0)))
        samples.append((center + np.array([[20.0], [0.0], [0.0]]), self.rotation_about_x(10.0), (100.0, 200.0)))

        pose = average_tag_poses(samples)
        self.assertEqual(pose.samples, 5)
        self.assertEqual(pose.total, 7)
        rotation = np.array(pose.rotation)
        self.assertTrue(np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-9))
        tilt = math.degrees(math.acos(-rotation[2][2]))
        self.assertAlmostEqual(tilt, 10.0, delta=0.1)
        self.assertAlmostEqual(pose.center_mm[0], 90.0)

    def test_no_samples(self):
        self.assertIsNone(average_tag_poses([]))


class DataFileTests(unittest.TestCase):
    def test_round_trip(self):
        points = teach((1.0, -5.0, 2.0, 0.0), (3.0, 0.0), ((0, 0), (1, 1)))
        points[1] = TeachPoint(points[1].cell, points[1].height_mm, points[1].pwm, points[1].true_board_mm, None,
                               (90.0, 91.0, 30.0))
        placement = current_board_placement()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "run.json"
            save_teach_run(path, "now", placement, UP_SIGN, None, default_effector_calibration(), points)
            loaded_placement, up_sign, camera, loaded, data = load_teach_run(path)
        self.assertEqual(loaded_placement, placement)
        self.assertEqual(up_sign, UP_SIGN)
        self.assertIsNone(camera)
        self.assertEqual(loaded, points)
        self.assertEqual(data["points"][0]["true_arm_mm"], list(true_arm_point(placement, points[0])))


class OldCellSizeTests(unittest.TestCase):
    """Runs taught with a 60 mm layout on the board whose cells really measure CELL_MM."""

    OLD_CELL_MM = 60.0

    def true_camera(self):
        # Looking down from CAMERA_HEIGHT_MM, tilted 8 degrees, like the overhead camera
        angle = math.radians(8.0)
        tilt = np.array([[1.0, 0.0, 0.0],
                         [0.0, math.cos(angle), -math.sin(angle)],
                         [0.0, math.sin(angle), math.cos(angle)]])
        rotation = tilt @ np.diag([-1.0, -1.0, 1.0])
        position = np.array([[60.0], [-20.0], [-vision_config.CAMERA_HEIGHT_MM]])
        matrix = np.array([[660.0, 0.0, 320.0], [0.0, 660.0, 240.0], [0.0, 0.0, 1.0]])
        return CameraModel(matrix, rotation, -rotation @ position, position)

    def old_camera(self, true_camera):
        # What setup made of the same image when it took the cells for OLD_CELL_MM: every board
        # mm stretched by OLD_CELL_MM / CELL_MM
        stretch = self.OLD_CELL_MM / vision_config.CELL_MM
        board_points = []
        image_points = []
        for x, y in ((0.0, 0.0), (GRID_MM, 0.0), (0.0, GRID_MM), (GRID_MM, GRID_MM), (40.0, 120.0)):
            image_points.append(project_board_point(true_camera, x, y, 0.0))
            board_points.append((x * stretch, y * stretch))
        return camera_from_paper_points(board_points, image_points, 640, 480)

    def test_rescaled_camera_and_tag_match_the_true_ones(self):
        true_camera = self.true_camera()
        old_camera = self.old_camera(true_camera)
        factor = vision_config.CELL_MM / self.OLD_CELL_MM
        new_camera = rescale_camera(old_camera, factor)
        self.assertTrue(np.allclose(new_camera.position, true_camera.position, atol=0.5))
        self.assertAlmostEqual(new_camera.matrix[0][0], 660.0, delta=1.0)

        # A tag 180 mm above the board, seen by the true camera, measured with the old camera
        flat = np.diag([1.0, -1.0, -1.0])
        center = np.array([[80.0], [95.0], [-180.0]])
        pixels = tag_corner_pixels(true_camera, center, flat)
        old_center, old_rotation = tag_pose_board(old_camera, pixels)
        old_tag = TagPose(tuple(old_center.ravel()), tuple(tuple(row) for row in old_rotation), (0.0, 0.0), 1, 1,
                          0.0, 0.0)
        # The old camera puts it several mm wrong, the rescaled one where it is
        self.assertGreater(float(np.linalg.norm(old_center - center)), 5.0)
        new_tag = rescale_tag(old_camera, new_camera, old_tag, factor)
        self.assertTrue(np.allclose(np.array(new_tag.center_mm).reshape(3, 1), center, atol=0.5))

    def test_loading_converts_the_true_points_and_placement(self):
        points = []
        for cell in ((1, 1), (0, 2)):
            old_true = (self.OLD_CELL_MM * (cell[1] + 0.5), self.OLD_CELL_MM * (cell[0] + 0.5), 14.0)
            points.append(TeachPoint(cell, 14.0, (1500, 1300, 2400, 2200, 1500), old_true))
        old_placement = current_board_placement()
        old_placement = type(old_placement)((150.0, 0.0), old_placement.x_in_arm, old_placement.y_in_arm)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "run.json"
            save_teach_run(path, "old", old_placement, UP_SIGN, None, None, points)
            placement, up_sign, camera, loaded, data = load_teach_run(path)
        self.assertEqual(data["taught_cell_mm"], self.OLD_CELL_MM)
        self.assertEqual(placement, current_board_placement())
        for point in loaded:
            self.assertEqual(point.true_board_mm, true_board_point(point.cell[0], point.cell[1], 14.0))
        # The middle cell is the configured board centre
        middle = true_arm_point(placement, loaded[0])
        self.assertAlmostEqual(middle[0], vision_config.BOARD_CENTER_ARM_MM[0])
        self.assertAlmostEqual(middle[1], vision_config.BOARD_CENTER_ARM_MM[1])


class JogTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.kinematics = offline_kinematics()
        cls.start = plan_ready(cls.kinematics, park_pwm()).steps[-1].pwm

    def test_step_sizes_and_axes(self):
        target = JogTarget(150.0, 0.0, 100.0, -90.0)
        self.assertEqual(step_target(target, "w", 0), JogTarget(160.0, 0.0, 100.0, -90.0))
        self.assertEqual(step_target(target, "d", 1), JogTarget(150.0, -5.0, 100.0, -90.0))
        self.assertEqual(step_target(target, "f", 2), JogTarget(150.0, 0.0, 99.0, -90.0))
        self.assertEqual(step_target(target, "t", 0), JogTarget(150.0, 0.0, 100.0, -85.0))
        with self.assertRaises(KeyError):
            step_target(target, "x", 0)

    def test_small_step_is_accepted(self):
        target = step_target(target_from_pwm(self.kinematics, self.start), "f", 0)
        solution = plan_jog(self.kinematics, self.start, target)
        pose = self.kinematics.forward_pwm(solution.pwm)
        self.assertAlmostEqual(pose.tcp[2], target.z, delta=0.5)

    def test_too_much_tilt_is_refused(self):
        target = JogTarget(150.0, 0.0, 100.0, motion.PREFERRED_PITCH_DEG + cal.TEACH_MAX_TILT_DEG + 5.0)
        with self.assertRaises(JogRefused):
            plan_jog(self.kinematics, self.start, target)

    def test_below_the_table_is_refused(self):
        target = JogTarget(150.0, 0.0, 0.0, motion.PREFERRED_PITCH_DEG)
        with self.assertRaises(JogRefused):
            plan_jog(self.kinematics, self.start, target)

    def test_every_cell_can_be_approached_from_the_ready_pose(self):
        ready = plan_ready(self.kinematics, park_pwm()).steps[-1].pwm
        for cell in cal.TEACH_CELLS:
            plan = plan_approach(self.kinematics, ready, cell)
            last = plan.steps[-1]
            self.assertAlmostEqual(last.xyz[2], cal.TEACH_APPROACH_Z_MM, delta=0.5)
            self.assertLessEqual(abs(last.pitch_deg - motion.PREFERRED_PITCH_DEG), cal.MAX_POSE_TILT_DEG)

    def test_next_cell_follows_the_suggested_order(self):
        self.assertEqual(next_cell(set()), tuple(cal.TEACH_CELLS[0]))
        self.assertEqual(next_cell({(0, 0), (0, 2)}), tuple(cal.TEACH_CELLS[2]))
        everything = set()
        for cell in cal.TEACH_CELLS:
            everything.add(tuple(cell))
        self.assertIsNone(next_cell(everything))

    def test_big_jump_is_refused(self):
        # Far across the board in one step would swing the base
        target = JogTarget(130.0, 65.0, 100.0, motion.READY_PITCH_DEG)
        with self.assertRaises(JogRefused) as caught:
            plan_jog(self.kinematics, self.start, target)
        self.assertIn("turn", str(caught.exception))


class CorrectionSanityTests(unittest.TestCase):
    # The fit of the first taught run, which put the park pose below the table
    BAD = KinematicCorrection((-10.49, -80.64, 17.63, 6.10, 0.0), LINKS, vision_config.BOARD_CENTER_ARM_MM,
                              sag_deg_per_100mm=(-21.84, 0.0))

    def test_first_taught_fit_is_implausible_and_fails_at_park(self):
        reasons = implausible_values(self.BAD)
        self.assertEqual(len(reasons), 2)
        problems, warnings = park_check(self.BAD)
        self.assertTrue(any("TCP" in problem for problem in problems))
        warning = save_warning(self.BAD)
        self.assertIn("REFUSED", warning)

    def test_bad_saved_correction_is_refused_when_loaded(self):
        said = []
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "correction.json"
            save_kinematic_correction(self.BAD, path)
            self.assertIsNone(saved_correction_or_none(said.append, path))
        self.assertTrue(said[0].startswith("REFUSED"))

    def test_plausible_fit_passes(self):
        good = KinematicCorrection((2.0, 2.0, 1.0, 1.0, 0.0), LINKS, vision_config.BOARD_CENTER_ARM_MM, sag_deg_per_100mm=(1.0, 0.0))
        self.assertEqual(implausible_values(good), [])
        self.assertIsNone(save_warning(good))
        said = []
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "correction.json"
            save_kinematic_correction(good, path)
            self.assertEqual(saved_correction_or_none(said.append, path), good)
        self.assertEqual(said, [])

    def test_no_saved_correction(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertIsNone(saved_correction_or_none(print, Path(folder) / "missing.json"))


if __name__ == "__main__":
    unittest.main()
