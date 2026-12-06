import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from gui.wrist_servo import OverheadRun, WristServo
from config.vision_config import PICKUP_SAMPLE_FRAMES
from vision.overhead_pickup import ApproachObservation
from vision.pickup import OrangeTargetUnavailable, WristTarget
from vision.wrist_profile import HoverPose, WristAlignment, WristProfile, load_wrist_profile, save_wrist_profile


class WristServoTests(unittest.TestCase):
    def test_hover_mismatch_lists_only_axes_that_need_correction(self):
        servo = object.__new__(WristServo)
        servo.reference = HoverPose((150.0, 0.0, 55.0), -90.0, -90.9)
        current = HoverPose((151.0, 0.0, 58.0), -90.8, -88.0)
        with self.assertRaises(ValueError) as error:
            servo.check_hover(current)
        self.assertIn('Z now 58.00 mm, taught 55.00 mm', str(error.exception))
        self.assertIn('Roll now -88.00°, taught -90.90°', str(error.exception))
        self.assertNotIn('Pitch', str(error.exception))

    def test_handoff_uses_wrist_target_without_requiring_a_tag_estimate(self):
        servo = object.__new__(WristServo)
        hover = HoverPose((150.0, 0.0, 55.0), -90.0, 0.0)
        overhead = Mock()
        servo.approach = OverheadRun(Mock(), "O", (1, 1), hover, overhead)
        servo.reference = hover
        servo.expected = None
        servo.pose = Mock(return_value=((1500,) * 5, Mock(), hover))
        wrist_capture = Mock()
        servo.capture = wrist_capture
        servo.settings = Mock(return_value=(1, (100, 100), 20.0))
        servo.taught_settings = servo.settings()
        wrist_target = WristTarget((102, 100), True)
        servo.observe = Mock(return_value=wrist_target)
        servo.step = Mock()
        with patch("vision.overhead_pickup.observe_overhead_piece", return_value=(Mock(), (185.0, 0.0))), patch(
            "vision.overhead_pickup.observe_approach"
        ) as estimate:
            servo.approach_step()

        estimate.assert_not_called()
        overhead.close.assert_called_once()
        wrist_capture.close.assert_not_called()
        self.assertIsNone(servo.approach)
        servo.step.assert_called_once_with(first_target=wrist_target)

    def test_overhead_guides_xy_until_wrist_has_a_target(self):
        servo = object.__new__(WristServo)
        hover = HoverPose((150.0, 0.0, 55.0), -90.0, 0.0)
        overhead = Mock()
        servo.approach = OverheadRun(Mock(), "X", (1, 1), hover, overhead, (150.0, 10.0))
        servo.reference = hover
        servo.expected = None
        servo.remaining = 10
        servo.pose = Mock(return_value=((1500,) * 5, Mock(), hover))
        servo.settings = Mock(return_value=(1, (100, 100), 20.0))
        servo.taught_settings = servo.settings()
        servo.observe = Mock(side_effect=OrangeTargetUnavailable('Waiting for the rim'))
        servo.move_xy = Mock()
        servo.message = Mock()
        servo.step = Mock()
        observation = ApproachObservation((150.0, 10.0), (150.0, 0.0), 55.0)

        with patch("vision.overhead_pickup.observe_overhead_piece", return_value=(Mock(), observation.piece_xy)), patch(
            "vision.overhead_pickup.observe_approach", return_value=observation
        ):
            servo.approach_step()

        servo.move_xy.assert_called_once()
        servo.step.assert_not_called()
        overhead.close.assert_not_called()
        self.assertIn('Overhead approach', servo.message.set.call_args.args[0])

        wrist_target = WristTarget((120, 100), False)
        servo.observe.side_effect = None
        servo.observe.return_value = wrist_target
        servo.pose.return_value = (servo.expected, Mock(), hover)
        overhead.read.reset_mock()
        servo.approach_step()
        overhead.read.assert_not_called()
        overhead.close.assert_called_once()
        servo.step.assert_called_once_with(first_target=wrist_target)

    def test_third_teach_saves_profile_for_next_launch(self):
        servo = object.__new__(WristServo)
        reference = HoverPose((180.0, 10.0, 50.0), -90.0, 0.0)
        x_pose = HoverPose((181.0, 10.0, 50.0), -90.0, 0.0)
        y_pose = HoverPose((181.0, 11.0, 50.0), -90.0, 0.0)
        servo.reference = reference
        servo.samples = [(reference, (110.0, 120.0)), (x_pose, (100.0, 120.0))]
        servo.settings = Mock(return_value=(1, (110, 120), 20.0))
        servo.taught_settings = servo.settings()
        servo.pose = Mock(return_value=(None, None, y_pose))
        servo.observe = Mock(return_value=WristTarget((100.0, 110.0), True))
        servo.frame_size = (640, 480)
        servo.step_mm = Mock(return_value=0.25)
        servo.offset_entry = Mock()
        servo.offset_entry.get.return_value = "95"
        servo.remaining = 0
        servo.mapping = None
        servo.capture = None
        servo.message = Mock()
        with TemporaryDirectory() as directory:
            path = Path(directory) / "wrist_profile.json"
            with patch("gui.wrist_servo.save_wrist_profile", side_effect=lambda profile: save_wrist_profile(profile, path)):
                servo.teach()
            saved = load_wrist_profile(path)

        self.assertEqual(saved, WristProfile(1, (110, 120), 20.0, (640, 480), 0.25,
                                           WristAlignment(reference, ((-0.1, 0.0), (0.0, -0.1)))))
        servo.message.set.assert_called_once()
        self.assertIn("Calibration ready and saved", servo.message.set.call_args.args[0])

    def test_saved_resolution_mismatch_rejects_camera_observation(self):
        servo = object.__new__(WristServo)
        servo.frame_size = (640, 480)
        servo.preview = None
        servo.capture = Mock()
        servo.capture.read.return_value = np.zeros((240, 320, 3), dtype=np.uint8)

        with self.assertRaisesRegex(ValueError, "resolution changed"):
            servo.observe(1, (110, 120), 20.0)

    def test_teach_observation_reuses_the_live_preview_camera(self):
        servo = object.__new__(WristServo)
        servo.frame_size = None
        servo.capture = None
        camera = Mock()
        camera.read.return_value = np.zeros((240, 320, 3), dtype=np.uint8)
        servo.preview = SimpleNamespace(settings=(1, (110, 120), 20.0), source=camera)
        alternating = [[], [(109.5, 120.5)], [], [(110.0, 120.0)], [], [(110.5, 119.5)], []]
        with patch("vision.viewer.FrameSource") as open_camera, patch(
            "vision.pickup.orange_centers", side_effect=alternating
        ):
            self.assertEqual(servo.observe(1, (110, 120), 20.0), WristTarget((110.0, 120.0), True))
        open_camera.assert_not_called()
        self.assertEqual(camera.read.call_count, 4 + PICKUP_SAMPLE_FRAMES)
        servo.release()
        camera.close.assert_not_called()

    def test_load_restores_saved_fields_and_alignment_without_teaching(self):
        servo = object.__new__(WristServo)
        servo.fields = [Mock() for index in range(4)]
        servo.step_entry = Mock()
        servo.offset_entry = Mock()
        servo.message = Mock()
        hover = HoverPose((180.0, 10.0, 50.0), -90.0, 0.0)
        alignment = WristAlignment(hover, ((-0.1, 0.0), (0.0, -0.1)))
        profile = WristProfile(1, (110, 120), 20.0, (640, 480), 0.25, alignment, 94.5)

        with patch("gui.wrist_servo.load_wrist_profile", return_value=profile):
            servo.load()

        self.assertEqual(servo.taught_settings, profile.settings)
        self.assertEqual(servo.reference, hover)
        self.assertEqual(servo.frame_size, (640, 480))
        np.testing.assert_array_equal(servo.mapping, alignment.mapping)
        servo.fields[1].insert.assert_called_once_with(0, "110")
        servo.step_entry.insert.assert_called_once_with(0, "0.25")
        servo.offset_entry.insert.assert_called_once_with(0, "94.5")
        self.assertIn("Saved calibration loaded", servo.message.set.call_args.args[0])

    def test_offset_defaults_for_old_profiles_and_can_be_saved_without_teaching(self):
        hover = HoverPose((180.0, 10.0, 50.0), -90.0, 0.0)
        alignment = WristAlignment(hover, ((-0.1, 0.0), (0.0, -0.1)))
        profile = WristProfile(1, (110, 120), 20.0, (640, 480), 0.25, alignment)
        servo = object.__new__(WristServo)
        servo.remaining = 0
        servo.mapping = None
        servo.message = Mock()
        servo.offset_entry = Mock()
        servo.offset_entry.get.return_value = "94,5"
        servo.step_mm = Mock(return_value=0.25)

        with TemporaryDirectory() as directory:
            path = Path(directory) / "wrist_profile.json"
            save_wrist_profile(profile, path)
            data = json.loads(path.read_text(encoding="utf-8"))
            del data["camera_above_tcp_mm"]
            path.write_text(json.dumps(data), encoding="utf-8")
            self.assertEqual(load_wrist_profile(path).camera_above_tcp_mm, 95)
            with patch("gui.wrist_servo.load_wrist_profile", side_effect=lambda: load_wrist_profile(path)), patch(
                "gui.wrist_servo.save_wrist_profile", side_effect=lambda updated: save_wrist_profile(updated, path)
            ):
                servo.save()
            saved = load_wrist_profile(path)

        self.assertEqual(saved.camera_above_tcp_mm, 94.5)
        self.assertEqual(saved.alignment, alignment)

    def test_alignment_moves_toward_target_with_bounded_xy_and_stops_at_pickup(self):
        servo = object.__new__(WristServo)
        pose = SimpleNamespace(tcp=(180.0, 10.0, 50.0), pitch_deg=-90.0, roll_deg=0.0)
        servo.reference = pose
        servo.settings = Mock(return_value=(1, (100, 100), 20.0))
        servo.taught_settings = servo.settings()
        # Moving the camera in +X moves the orange image toward -U.
        servo.mapping = np.diag([-0.5, -0.5])
        start = (1500,) * 5
        target = (1501,) * 5
        model = Mock()
        model.inverse_kinematics.return_value = [SimpleNamespace(pwm=target)]
        servo.pose = Mock(return_value=(start, model, pose))
        servo.observe = Mock(return_value=WristTarget((120.0, 100.0), False))
        servo.step_mm = Mock(return_value=2.0)
        servo.expected = None
        servo.remaining = 9
        servo.capture = None
        servo.approach = None
        servo.message = Mock()
        servo.app = Mock(syncing=True)

        servo.step()

        self.assertEqual(model.inverse_kinematics.call_args.args, (180.5, 10.0, 50.0, -90.0, 0.0))
        model.validate_path.assert_called_once_with(start, target)
        servo.app.move_cartesian.assert_called_once_with(start, target)
        self.assertIn('Coarse orange alignment', servo.message.set.call_args.args[0])

        servo.pose.return_value = (target, model, pose)
        servo.observe.return_value = WristTarget((102.0, 100.0), True)
        servo.step()

        self.assertEqual(servo.remaining, 0)
        servo.app.move_cartesian.assert_called_once()
        servo.message.set.assert_called_with('Aligned within 2.0 px.')
