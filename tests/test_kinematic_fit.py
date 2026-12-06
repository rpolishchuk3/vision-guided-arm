"""Tests for the camera kinematic calibration: correction applied by the kinematics, the fit on
simulated measurements, sample averaging, data files and the pose plan. Nothing moves the arm."""

import math
from pathlib import Path
import sys
import tempfile
from unittest import mock
import unittest

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import calibration_config as cal
from config import geometry_config as geom
from config import vision_config
from robot import kinematic_correction
from robot.calibration_poses import (CalibrationPose, check_heights, make_poses, plan_calibration, pose_pitches,
                                     visiting_order)
from robot.pick_place import step_groups
from robot.joint_calibration import load_calibrations
from robot.kinematic_correction import (KinematicCorrection, board_mismatch_message, load_kinematic_correction,
                                        save_kinematic_correction)
from robot.kinematic_fit import (BoardPlacement, PoseMeasurement, average_samples, board_point_to_arm,
                                 current_board_placement, errors_with_correction, fit_correction, load_run,
                                 measured_pitch_deg, predict_tag, rms_height, rms_pitch, rms_xy, save_run,
                                 tag_center_pixel)
from robot.kinematics import LINKS, ArmKinematics, commanded_from_real, forward_kinematics, real_from_commanded
from robot.pick_place import PlanError, offline_kinematics, park_pwm, read_servo_config
from vision.board import GRID_MM
from vision.camera import CameraModel, project_board_point


def make_camera():
    """Pinhole camera CAMERA_HEIGHT_MM above the paper, looking at the board centre from the near
    side. Board z points into the table, as in tests/test_vision.py."""

    matrix = np.array([[900.0, 0.0, 640.0], [0.0, 900.0, 480.0], [0.0, 0.0, 1.0]])
    position = np.array([GRID_MM / 2, 300.0, -vision_config.CAMERA_HEIGHT_MM])
    look_at = np.array([GRID_MM / 2, GRID_MM / 2, 0.0])

    forward = look_at - position
    forward = forward / np.linalg.norm(forward)
    right = np.cross(np.array([0.0, -1.0, 0.0]), forward)
    right = right / np.linalg.norm(right)
    down = np.cross(forward, right)
    rotation = np.array([right, down, forward])
    translation = -rotation @ position.reshape(3, 1)
    return CameraModel(matrix, rotation, translation, position.reshape(3, 1))


def arm_point_to_board(placement, x, y):
    """Reverse of board_point_to_arm. The board axes are perpendicular unit vectors."""

    dx = x - placement.center_arm_mm[0]
    dy = y - placement.center_arm_mm[1]
    board_x = GRID_MM / 2 + dx * placement.x_in_arm[0] + dy * placement.x_in_arm[1]
    board_y = GRID_MM / 2 + dx * placement.y_in_arm[0] + dy * placement.y_in_arm[1]
    return board_x, board_y


def open_raw_kinematics():
    """Kinematics without correction or firmware limits, like the script's raw_angles."""

    limits = {}
    for joint in geom.JOINTS:
        limits[joint] = (float("-inf"), float("inf"))
    return ArmKinematics(load_calibrations(), limits)


def simulate(true_offsets, true_links, board_shift, true_sag=(0.0, 0.0), with_tilt=True):
    """Measurements of the configured fit poses on an arm whose real offsets, links, sag and board
    placement differ from the model, without noise. Returns (camera, placement, measurements,
    raw angles)."""

    camera = make_camera()
    placement = current_board_placement()
    true_center = (placement.center_arm_mm[0] + board_shift[0], placement.center_arm_mm[1] + board_shift[1])
    true_placement = BoardPlacement(true_center, placement.x_in_arm, placement.y_in_arm)

    plan, measured = plan_calibration(offline_kinematics(), park_pwm(), make_poses(cal.FIT_POSES, False))
    raw_kinematics = open_raw_kinematics()
    measurements = []
    raw_angles = []
    for step in plan.steps:
        if step.label not in measured:
            continue
        raw = raw_kinematics.pwm_to_angles(step.pwm)
        commanded = []
        for angle, offset in zip(raw, tuple(true_offsets) + (0.0,)):
            commanded.append(angle + offset)
        true_angles = real_from_commanded(commanded, true_sag, true_links)
        tag = predict_tag(true_angles, true_links)
        board_x, board_y = arm_point_to_board(true_placement, tag[0], tag[1])
        pixel = project_board_point(camera, board_x, board_y, tag[2])

        # Gripper direction as the tag's tilt shows it, turned into board axes
        tag_axis = None
        if with_tilt:
            pitch = math.radians(true_angles[1] + true_angles[2] + true_angles[3])
            yaw = math.radians(true_angles[0])
            arm_axis = (math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch))
            tag_axis = (arm_axis[0] * true_placement.x_in_arm[0] + arm_axis[1] * true_placement.x_in_arm[1],
                        arm_axis[0] * true_placement.y_in_arm[0] + arm_axis[1] * true_placement.y_in_arm[1],
                        arm_axis[2])
        measurements.append(PoseMeasurement(step.label, step.pwm, (board_x, board_y, tag[2]), pixel,
                                            (0.1, 0.1, 1.0), 20, False, tag_axis, 1.0))
        raw_angles.append(raw)
    return camera, placement, measurements, raw_angles


class CorrectionInKinematicsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        servo = read_servo_config()
        cls.limits = {}
        for joint in geom.JOINTS:
            cls.limits[joint] = (servo["SERVOS"][joint]["min_us"], servo["SERVOS"][joint]["max_us"])
        cls.calibrations = load_calibrations()
        cls.correction = KinematicCorrection((1.5, -2.0, 3.0, -1.0, 0.0), (112.0, 98.0, geom.TOOL_MM), vision_config.BOARD_CENTER_ARM_MM)

    def test_offsets_are_added_to_the_angles(self):
        plain = ArmKinematics(self.calibrations, self.limits)
        corrected = ArmKinematics(self.calibrations, self.limits, self.correction)
        pwm = (1500, 1100, 2200, 2300, 1400)
        for index in range(5):
            expected = plain.pwm_to_angles(pwm)[index] + self.correction.joint_offsets_deg[index]
            self.assertAlmostEqual(corrected.pwm_to_angles(pwm)[index], expected, places=9)

    def test_angles_to_pwm_removes_the_offsets(self):
        corrected = ArmKinematics(self.calibrations, self.limits, self.correction)
        pwm = (1500, 1100, 2200, 2300, 1400)
        self.assertEqual(corrected.angles_to_pwm(corrected.pwm_to_angles(pwm)), pwm)

    def test_corrected_links_are_used_by_fk_and_ik(self):
        corrected = ArmKinematics(self.calibrations, self.limits, self.correction)
        pwm = (1500, 1100, 2200, 2300, 1400)
        expected = forward_kinematics(corrected.pwm_to_angles(pwm), self.correction.links_mm).tcp
        pose = corrected.forward_pwm(pwm)
        for value, reference in zip(pose.tcp, expected):
            self.assertAlmostEqual(value, reference, places=9)

        # IK with the corrected model reaches the same point again
        solutions = corrected.inverse_kinematics(pose.tcp[0], pose.tcp[1], pose.tcp[2], pose.pitch_deg, None,
                                                 current=corrected.pwm_to_angles(pwm))
        reached = corrected.forward_pwm(solutions[0].pwm).tcp
        for value, reference in zip(reached, pose.tcp):
            self.assertAlmostEqual(value, reference, delta=0.5)

    def test_save_and_load_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "correction.json"
            saved = KinematicCorrection((1.0, 2.0, 3.0, 4.0, 0.0), (111.0, 99.0, 105.0), (151.0, -2.0), 9.5, 0.4,
                                        "run.json", (2.5, 1.0))
            save_kinematic_correction(saved, path)
            self.assertEqual(load_kinematic_correction(path), saved)
            self.assertIsNone(load_kinematic_correction(Path(folder) / "missing.json"))

    def test_sag_round_trip_and_droop(self):
        sag = (3.0, 2.0)
        real = (5.0, 40.0, -70.0, -60.0, -50.0)
        commanded = commanded_from_real(real, sag)
        # Told higher than where it ends up, by more at the shoulder for this reach
        self.assertGreater(commanded[1], real[1])
        self.assertGreater(commanded[2], real[2])
        back = real_from_commanded(commanded, sag)
        for value, reference in zip(back, real):
            self.assertAlmostEqual(value, reference, places=7)
        self.assertEqual(commanded_from_real(real, (0.0, 0.0)), real)

    def test_kinematics_with_sag_reaches_its_ik_targets(self):
        sagging = KinematicCorrection((0.0,) * 5, LINKS, vision_config.BOARD_CENTER_ARM_MM, sag_deg_per_100mm=(3.0, 2.0))
        plain = ArmKinematics(self.calibrations, self.limits)
        corrected = ArmKinematics(self.calibrations, self.limits, sagging)
        pwm = (1400, 1100, 2100, 2300, 1400)
        # The same pulses end up lower on an arm that sags
        self.assertLess(corrected.forward_pwm(pwm).tcp[2], plain.forward_pwm(pwm).tcp[2] - 3.0)
        self.assertEqual(corrected.angles_to_pwm(corrected.pwm_to_angles(pwm)), pwm)
        solution = corrected.inverse_kinematics(160.0, 20.0, 60.0, -80.0, None,
                                                current=corrected.pwm_to_angles(pwm))[0]
        reached = corrected.forward_pwm(solution.pwm).tcp
        self.assertLess(abs(reached[2] - 60.0), 1.0)

    def test_old_correction_remains_readable_but_is_refused_for_motion(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "correction.json"
            path.write_text('{"version": 1, "joint_offsets_deg": [0, 0, 0, 0, 0], "links_mm": [110, 100, 113], '
                            '"board_center_arm_mm": [150, 0]}')
            self.assertEqual(load_kinematic_correction(path).sag_deg_per_100mm, (0.0, 0.0))
            messages = []
            self.assertIsNone(kinematic_correction.saved_correction_or_none(messages.append, path))
            self.assertIn("fitted for a 113 mm tool", messages[0])

    def test_board_mismatch_warning(self):
        matching = KinematicCorrection((0.0,) * 5, LINKS, tuple(vision_config.BOARD_CENTER_ARM_MM))
        moved = KinematicCorrection((0.0,) * 5, LINKS, (vision_config.BOARD_CENTER_ARM_MM[0] + 3.0, 0.0))
        self.assertIsNone(board_mismatch_message(matching))
        self.assertIsNone(board_mismatch_message(None))
        self.assertIn("BOARD_CENTER_ARM_MM", board_mismatch_message(moved))

    def test_offline_kinematics_ignores_saved_correction_by_default(self):
        saved = KinematicCorrection((5.0, 0.0, 0.0, 0.0, 0.0), LINKS, vision_config.BOARD_CENTER_ARM_MM)
        with mock.patch.object(kinematic_correction, "load_kinematic_correction", return_value=saved):
            kinematics = offline_kinematics()
        self.assertEqual(kinematics.offsets, (0.0,) * 5)
        self.assertEqual(offline_kinematics(saved).offsets, saved.joint_offsets_deg)


class TagMathsTests(unittest.TestCase):
    def test_tag_and_tcp_use_the_same_axial_geometry(self):
        # Shoulder up, elbow folded down, wrist pointing the gripper straight down
        angles = (10.0, 60.0, -100.0, -50.0, 0.0)
        pose = forward_kinematics(angles)
        self.assertAlmostEqual(pose.pitch_deg, -90.0)
        tag = predict_tag(angles)
        wrist = pose.joints["S4"]
        self.assertAlmostEqual(tag[0], wrist[0], places=9)
        self.assertAlmostEqual(tag[1], wrist[1], places=9)
        self.assertAlmostEqual(tag[2], wrist[2] + cal.TAG_ABOVE_WRIST_MM, places=9)
        self.assertAlmostEqual(tag[2] - pose.tcp[2], vision_config.TAG_TO_EFFECTOR_MM, places=9)

    def test_tag_center_pixel_is_the_true_centre_in_perspective(self):
        camera = make_camera()
        half = 9.0
        corners = []
        for dx, dy in ((-half, -half), (half, -half), (half, half), (-half, half)):
            corners.append(project_board_point(camera, 40.0 + dx, 150.0 + dy, 120.0))
        u, v = tag_center_pixel(np.array(corners))
        expected = project_board_point(camera, 40.0, 150.0, 120.0)
        self.assertAlmostEqual(u, expected[0], places=6)
        self.assertAlmostEqual(v, expected[1], places=6)

    def test_average_drops_outliers(self):
        samples = []
        for index in range(10):
            samples.append((50.0 + 0.1 * index, 60.0, 100.0, 300.0, 200.0))
        samples.append((70.0, 60.0, 100.0, 330.0, 200.0))      # far off across the table
        samples.append((50.0, 60.0, 150.0, 300.0, 200.0))      # far off in height
        averaged = average_samples(samples)
        self.assertEqual(averaged.kept, 10)
        self.assertEqual(averaged.total, 12)
        self.assertAlmostEqual(averaged.board_mm[0], 50.45, places=6)
        self.assertAlmostEqual(averaged.board_mm[2], 100.0, places=6)
        self.assertIsNone(average_samples([]))

    def test_average_drops_mirrored_tilts(self):
        samples = []
        for index in range(9):
            samples.append((50.0, 60.0, 100.0, 300.0, 200.0, 0.0, 0.17, -0.985))
        # One frame with the mirrored tilt, which a small tag seen face on sometimes gives
        samples.append((50.0, 60.0, 100.0, 300.0, 200.0, 0.0, -0.17, -0.985))
        averaged = average_samples(samples)
        self.assertEqual(averaged.kept, 9)
        self.assertAlmostEqual(averaged.axis[1], 0.17 / math.sqrt(0.17**2 + 0.985**2), places=6)
        self.assertLess(averaged.axis_spread_deg, 0.01)

    def test_measured_pitch_from_the_tag_tilt(self):
        placement = current_board_placement()
        straight = PoseMeasurement("p", (0,) * 5, (0.0, 0.0, 0.0), None, (0.0, 0.0, 0.0), 1, False, (0.0, 0.0, -1.0))
        self.assertAlmostEqual(measured_pitch_deg(straight, placement, 0.0), -90.0)
        # Board y points toward the base, so a gripper tip leaning toward board -y leans away from the base
        away = PoseMeasurement("p", (0,) * 5, (0.0, 0.0, 0.0), None, (0.0, 0.0, 0.0), 1, False,
                               (0.0, -math.sin(math.radians(20.0)), -math.cos(math.radians(20.0))))
        self.assertAlmostEqual(measured_pitch_deg(away, placement, 0.0), -70.0)
        none = PoseMeasurement("p", (0,) * 5, (0.0, 0.0, 0.0), None, (0.0, 0.0, 0.0), 1)
        self.assertIsNone(measured_pitch_deg(none, placement, 0.0))

    def test_board_point_to_arm_matches_the_vision_code(self):
        from vision.board import board_to_arm
        placement = current_board_placement()
        for point in ((0.0, 0.0), (90.0, 90.0), (150.0, 30.0)):
            expected = board_to_arm(point[0], point[1])
            found = board_point_to_arm(placement, point[0], point[1])
            self.assertAlmostEqual(found[0], expected[0], places=9)
            self.assertAlmostEqual(found[1], expected[1], places=9)


class FitTests(unittest.TestCase):
    def test_recovers_offsets_and_board_shift(self):
        offsets = (3.0, -5.0, 4.0, 2.0)
        camera, placement, measurements, raw = simulate(offsets, LINKS, (4.0, -3.0))
        result = fit_correction(measurements, raw, camera, placement, fit_links=False)

        self.assertGreater(rms_xy(result.errors_before), 5.0)
        self.assertLess(rms_xy(result.errors_after), 0.2)
        self.assertLess(rms_height(result.errors_after), 0.2)
        for index in range(4):
            self.assertAlmostEqual(result.offsets_deg[index], offsets[index], delta=0.2)
        self.assertAlmostEqual(result.board_center_arm_mm[0], placement.center_arm_mm[0] + 4.0, delta=0.3)
        self.assertAlmostEqual(result.board_center_arm_mm[1], placement.center_arm_mm[1] - 3.0, delta=0.3)
        self.assertEqual(result.links_mm, LINKS)

    def test_fit_with_links_matches_the_tags(self):
        links = (LINKS[0] + 2.0, LINKS[1] - 3.0, LINKS[2])
        camera, placement, measurements, raw = simulate((2.0, -10.0, 8.0, -6.0), links, (5.0, 5.0))
        result = fit_correction(measurements, raw, camera, placement)
        self.assertIn("upper arm", result.names)
        self.assertLess(rms_xy(result.errors_after), 0.5)
        self.assertEqual(len(result.values), len(result.std_errors))

    def test_fixed_board_keeps_the_placement(self):
        camera, placement, measurements, raw = simulate((1.0, -2.0, 2.0, 1.0), LINKS, (0.0, 0.0))
        result = fit_correction(measurements, raw, camera, placement, fit_links=False, fit_board=False)
        self.assertEqual(result.board_center_arm_mm, placement.center_arm_mm)
        self.assertLess(rms_xy(result.errors_after), 0.2)

    def test_validation_poses_are_left_out_and_checked(self):
        offsets = (2.0, -3.0, 3.0, 1.0)
        camera, placement, measurements, raw = simulate(offsets, LINKS, (0.0, 0.0))
        # Mark the last two as check poses and spoil them, so including them would show
        marked = list(measurements[:-2])
        for measurement in measurements[-2:]:
            board = (measurement.tag_board_mm[0], measurement.tag_board_mm[1], measurement.tag_board_mm[2] + 40.0)
            marked.append(PoseMeasurement(measurement.label, measurement.pwm, board, measurement.pixel,
                                          measurement.spread_mm, measurement.samples, True))
        result = fit_correction(marked, raw, camera, placement, fit_links=False)
        self.assertLess(rms_xy(result.errors_after), 0.2)

        correction = KinematicCorrection(result.offsets_deg, result.links_mm, result.board_center_arm_mm)
        errors, pitch_errors = errors_with_correction(measurements[-2:], raw[-2:], camera, placement, correction)
        self.assertLess(rms_xy(errors), 0.5)
        self.assertLess(rms_pitch(pitch_errors), 0.5)

    def test_recovers_shoulder_sag(self):
        camera, placement, measurements, raw = simulate((1.0, -3.0, 2.0, 1.0), LINKS, (0.0, 0.0), (3.0, 0.0))
        without = fit_correction(measurements, raw, camera, placement, fit_links=False)
        with_sag = fit_correction(measurements, raw, camera, placement, fit_links=False, fit_sag=True)
        self.assertIn("shoulder sag", with_sag.names)
        self.assertAlmostEqual(with_sag.sag_deg_per_100mm[0], 3.0, delta=0.5)
        self.assertLess(rms_xy(with_sag.errors_after), rms_xy(without.errors_after))
        self.assertLess(rms_pitch(with_sag.pitch_errors_after), 0.3)

    def test_tilt_pins_down_the_wrist_offset(self):
        offsets = (0.0, 0.0, 0.0, 6.0)
        camera, placement, measurements, raw = simulate(offsets, LINKS, (0.0, 0.0))
        result = fit_correction(measurements, raw, camera, placement, fit_links=False)
        self.assertAlmostEqual(result.offsets_deg[3], 6.0, delta=0.3)
        self.assertGreater(abs(result.pitch_errors_before[0]), 5.0)
        self.assertLess(rms_pitch(result.pitch_errors_after), 0.2)

        # Without tilt the poses carry no pitch information, so the pitch errors are all None
        camera, placement, plain, raw = simulate(offsets, LINKS, (0.0, 0.0), with_tilt=False)
        result = fit_correction(plain, raw, camera, placement, fit_links=False)
        self.assertIsNone(rms_pitch(result.pitch_errors_after))

    def test_too_few_poses_is_refused(self):
        camera, placement, measurements, raw = simulate((0.0, 0.0, 0.0, 0.0), LINKS, (0.0, 0.0))
        with self.assertRaises(ValueError):
            fit_correction(measurements[:2], raw[:2], camera, placement)

    def test_data_file_round_trip(self):
        camera, placement, measurements, raw = simulate((1.0, 0.0, 0.0, 0.0), LINKS, (0.0, 0.0))
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "runs" / "run.json"
            save_run(path, camera, placement, measurements, "20261204-120000")
            loaded_camera, loaded_placement, loaded, data = load_run(path)
        self.assertEqual(loaded_placement, placement)
        self.assertEqual(data["created"], "20261204-120000")
        self.assertTrue(np.allclose(loaded_camera.matrix, camera.matrix))
        self.assertTrue(np.allclose(loaded_camera.rotation, camera.rotation))
        self.assertEqual(len(loaded), len(measurements))
        self.assertEqual(loaded[0].pwm, measurements[0].pwm)
        for value, reference in zip(loaded[0].pixel, measurements[0].pixel):
            self.assertAlmostEqual(value, reference, places=9)


class PosePlanTests(unittest.TestCase):
    def test_configured_poses_plan_from_park(self):
        kinematics = offline_kinematics()
        for specs, validation in ((cal.FIT_POSES, False), (cal.VALIDATION_POSES, True)):
            poses = make_poses(specs, validation)
            plan, measured = plan_calibration(kinematics, park_pwm(), poses)
            self.assertEqual(len(measured), len(specs))
            self.assertEqual(plan.steps[0].stage, "rise")
            self.assertEqual(plan.steps[-1].label, "ready above the board")
            for step in plan.steps:
                # Wrist roll never moves
                self.assertEqual(step.pwm[4], park_pwm()[4])
                if step.label in measured:
                    # Measured poses stay high and inside every joint's calibration
                    self.assertGreaterEqual(step.xyz[2], cal.MIN_POSE_Z_MM - 1e-9)
                    for index, pulse in enumerate(step.pwm):
                        self.assertFalse(kinematics.axes[index].calibration.is_extrapolated(pulse))
            pose_labels = []
            for group in step_groups(plan.steps):
                if group[-1].label in measured:
                    pose_labels.append(group[-1].label)
            self.assertEqual(sorted(pose_labels), sorted(measured))

    def test_low_pose_is_refused(self):
        low = CalibrationPose("low", (90.0, 90.0, cal.MIN_POSE_Z_MM - 1.0), False)
        with self.assertRaises(PlanError):
            check_heights([low])

    def test_visits_from_high_to_low(self):
        poses = make_poses(((90.0, 90.0, 160.0), (30.0, 30.0, 100.0), (150.0, 150.0, 135.0), (30.0, 150.0, 110.0)),
                           False)
        heights = []
        for pose in visiting_order(poses):
            heights.append(pose.board_xyz[2])
        self.assertEqual(heights, [160.0, 135.0, 110.0, 100.0])

    def test_pitches_stay_within_the_tilt_limit(self):
        pitches = pose_pitches()
        self.assertEqual(pitches[0], -90.0)
        for pitch in pitches:
            self.assertLessEqual(abs(pitch + 90.0), cal.MAX_POSE_TILT_DEG + 1e-9)


if __name__ == "__main__":
    unittest.main()


class TagMeterTests(unittest.TestCase):
    """The live measuring code of scripts/calibrate_kinematics.py on rendered camera frames."""

    def test_measures_the_rendered_wrist_tag(self):
        import importlib.util
        from test_vision import Scene
        from vision import board as board_geometry
        from vision.markers import board_tags_only, create_detector, detect_tags

        script_path = Path(__file__).resolve().parents[1] / "scripts" / "calibrate_kinematics.py"
        spec = importlib.util.spec_from_file_location("calibrate_kinematics", script_path)
        script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(script)

        scene = Scene()
        empty = scene.render()
        layout = board_geometry.compute_layout(board_tags_only(detect_tags(create_detector(), empty)),
                                               scene.grid_corner_clicks())
        tag_x, tag_y, tag_height = 60.0, 120.0, 150.0
        with_tag = scene.render(gripper=(tag_x, tag_y, tag_height))
        frames = {"next": empty}

        class FakeSource:
            def __init__(self, camera_index, image_path):
                pass

            def read(self):
                return frames["next"].copy()

            def close(self):
                pass

        with mock.patch("vision.viewer.FrameSource", FakeSource), \
                mock.patch("vision.board.load_layout", return_value=layout), \
                mock.patch("builtins.print"):
            meter = script.TagMeter(0)
            meter.locate_camera()
            frames["next"] = with_tag
            measurement = meter.measure("pose", (1500, 1100, 2200, 2300, 1400), False)

        self.assertIsNotNone(measurement)
        self.assertEqual(measurement.samples, cal.SAMPLES_PER_POSE)
        self.assertLess(abs(measurement.tag_board_mm[0] - tag_x), 3.0)
        self.assertLess(abs(measurement.tag_board_mm[1] - tag_y), 3.0)
        self.assertLess(abs(measurement.tag_board_mm[2] - tag_height), 8.0)

        # The pixel followed down to the true height lands on the true board point
        from vision.camera import point_below
        board_x, board_y = point_below(meter.camera, measurement.pixel[0], measurement.pixel[1], tag_height)
        self.assertLess(math.sqrt((board_x - tag_x)**2 + (board_y - tag_y)**2), 1.0)

        # A flat tag means the gripper points straight down
        self.assertLess(math.degrees(math.acos(-measurement.tag_axis[2])), 3.0)

    def test_measures_the_tilt_of_a_rendered_tilted_tag(self):
        from test_vision import Scene
        from vision import board as board_geometry
        from vision.camera import estimate_camera, gripper_tag_pose
        from vision.markers import board_tags_only, create_detector, detect_tags
        from config import vision_config as vcfg

        scene = Scene()
        empty = scene.render()
        detector = create_detector()
        board_tags = board_tags_only(detect_tags(detector, empty))
        layout = board_geometry.compute_layout(board_tags, scene.grid_corner_clicks())
        camera = estimate_camera(board_tags, layout, empty.shape[1], empty.shape[0])

        # Tag 150 mm up, its face turned 25 degrees about the board x axis. Scene z points into
        # the table, so heights are negative z.
        tilt = math.radians(25.0)
        flat = scene.square(90.0, 90.0, 0.0, vcfg.GRIPPER_TAG_MM)
        corners = []
        for corner in flat:
            dx = corner[0] - 90.0
            dy = corner[1] - 90.0
            corners.append([90.0 + dx, 90.0 + dy * math.cos(tilt), -150.0 + dy * math.sin(tilt)])
        image = cv2.cvtColor(empty, cv2.COLOR_BGR2GRAY)
        scene.paste(image, scene.tag_image(vcfg.GRIPPER_TAG_ID), corners)
        tags = detect_tags(detector, cv2.cvtColor(image, cv2.COLOR_GRAY2BGR))
        center, direction = gripper_tag_pose(camera, tags[vcfg.GRIPPER_TAG_ID])

        # Expected: opposite to the face normal that points up at the camera, as (board x, board y, up)
        edge_x = np.array(corners[1]) - np.array(corners[0])
        edge_y = np.array(corners[3]) - np.array(corners[0])
        normal = np.cross(edge_x, edge_y)
        normal = normal / np.linalg.norm(normal)
        if normal[2] > 0:
            normal = -normal
        expected = (-normal[0], -normal[1], normal[2])
        cosine = direction[0] * expected[0] + direction[1] * expected[1] + direction[2] * expected[2]
        self.assertLess(math.degrees(math.acos(min(1.0, cosine))), 4.0)
