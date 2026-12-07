from collections import deque
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from gui.wrist_preview import WristPreview
from gui.robot_control import App
from gui.wrist_servo import OverheadRun, S1Direction, WristServo
from config.vision_config import PICKUP_COARSE_MIN_PIXELS, PICKUP_SAMPLE_FRAMES
from vision.overhead_pickup import ApproachObservation
from vision.pickup import OrangeComponent, OrangeTargetUnavailable, WristCentroidWindow
from vision.wrist_profile import (HoverPose, WristAlignment, WristColor, WristProfile, load_wrist_color,
                                  load_wrist_profile, save_wrist_color, save_wrist_profile)


def handle(center, *, clipped=False):
    return OrangeComponent(center, 1000, clipped, (0, 0, 50, 50))


def make_servo():
    servo = object.__new__(WristServo)
    servo.s1_direction = S1Direction.UNKNOWN
    servo.backlash = None
    servo.wrist_jog = None
    servo.teach_origin = None
    servo.teach_deltas = []
    servo.teach_blocked = False
    servo.teach_s1_pwm = None
    servo.step_mm = Mock(return_value=1.0)
    servo.app = Mock(syncing=False, sync_supported=True)
    servo.preview = None
    servo.capture = None
    servo.approach = None
    servo.pending = None
    servo.expected = None
    servo.remaining = 0
    servo.message = Mock()
    return servo


def simulate_base(servo):
    model = Mock()

    def forward(pwm):
        yaw = math.radians((pwm[0] - 1500) * 0.1)
        return HoverPose((140 * math.cos(yaw), 140 * math.sin(yaw), 100), -80, -90)

    model.forward_pwm.side_effect = forward
    model.pwm_to_angles.side_effect = lambda pwm: ((pwm[0] - 1500) * 0.1, 0, 0, 0, 0)
    model.angles_to_pwm.side_effect = lambda angles: (round(1500 + angles[0] * 10), 1500, 1500, 1500, 1500)
    pwm = (1500,) * 5
    servo.reference = forward(pwm)
    servo.pose = Mock(return_value=(pwm, model, servo.reference))

    def move(start, target, *, wrist):
        servo.pose.return_value = (target, model, forward(target))
        servo.app.syncing = True

    servo.app.move_cartesian.side_effect = move
    servo.camera_index = Mock(return_value=1)
    servo.taught_camera = 1
    servo.pickup_centroid = (100.0, 100.0)
    servo.xy_target = Mock(side_effect=lambda start, *_: (start[0] - 2, *start[1:]))
    return model


class WristServoTests(unittest.TestCase):
    def test_hover_mismatch_lists_only_axes_that_need_correction(self):
        servo = make_servo()
        servo.reference = HoverPose((150.0, 0.0, 55.0), -90.0, -90.9)
        current = HoverPose((151.0, 0.0, 58.0), -90.8, -88.0)
        with self.assertRaises(ValueError) as error:
            servo.check_hover(current)
        self.assertIn('Z now 58.00 mm, taught 55.00 mm', str(error.exception))
        self.assertIn('Roll now -88.00°, taught -90.90°', str(error.exception))
        self.assertNotIn('Pitch', str(error.exception))

    def test_handoff_uses_wrist_target_without_requiring_a_tag_estimate(self):
        servo = make_servo()
        hover = HoverPose((150.0, 0.0, 55.0), -90.0, 0.0)
        overhead = Mock()
        servo.approach = OverheadRun(Mock(), "O", (1, 1), hover, overhead)
        servo.reference = hover
        servo.expected = None
        servo.pose = Mock(return_value=((1500,) * 5, Mock(), hover))
        wrist_capture = Mock()
        servo.capture = wrist_capture
        servo.camera_index = Mock(return_value=1)
        servo.taught_camera = 1
        wrist_target = handle((102, 100))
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
        servo = make_servo()
        hover = HoverPose((150.0, 0.0, 55.0), -90.0, 0.0)
        overhead = Mock()
        servo.approach = OverheadRun(Mock(), "X", (1, 1), hover, overhead, (150.0, 10.0))
        servo.reference = hover
        servo.expected = None
        servo.remaining = 10
        servo.pose = Mock(return_value=((1500,) * 5, Mock(), hover))
        servo.camera_index = Mock(return_value=1)
        servo.taught_camera = 1
        servo.observe = Mock(side_effect=OrangeTargetUnavailable('Waiting for the centroid'))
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

        wrist_target = handle((120, 100), clipped=True)
        servo.observe.side_effect = None
        servo.observe.return_value = wrist_target
        servo.pose.return_value = (servo.expected, Mock(), hover)
        overhead.read.reset_mock()
        servo.approach_step()
        overhead.read.assert_not_called()
        overhead.close.assert_called_once()
        servo.step.assert_called_once_with(first_target=wrist_target)

    def test_third_teach_saves_profile_for_next_launch(self):
        servo = make_servo()
        reference = HoverPose((180.0, 10.0, 50.0), -90.0, 0.0)
        x_pose = HoverPose((181.0, 10.0, 50.0), -90.0, 0.0)
        after_backlash = HoverPose((181.0, 14.0, 50.0), -90.0, 0.0)
        y_pose = HoverPose((181.0, 15.0, 50.0), -90.0, 0.0)
        servo.reference = reference
        servo.pickup_centroid = (110.25, 120.75)
        servo.samples = [(reference, servo.pickup_centroid), (x_pose, (100.25, 120.75))]
        servo.teach_deltas = [((1.0, 0.0), (-10.0, 0.0))]
        servo.teach_origin = (after_backlash, (100.25, 119.75))
        servo.s1_direction = S1Direction.LEFT
        servo.camera_index = Mock(return_value=1)
        servo.z_rim_radius = Mock(return_value=20.0)
        servo.setup_pickup = (110, 120)
        servo.taught_camera = 1
        servo.pose = Mock(return_value=((1500,) * 5, None, y_pose))
        servo.observe = Mock(return_value=handle((100.25, 109.75)))
        servo.frame_size = (640, 480)
        servo.step_mm = Mock(return_value=0.25)
        servo.offset_entry = Mock()
        servo.offset_entry.get.return_value = "95"
        servo.coarse_min_pixels = 165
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
                                           WristAlignment(reference, ((-0.1, 0.0), (0.0, -0.1)), (110.25, 120.75)),
                                           coarse_min_pixels=165))
        servo.message.set.assert_called_once()
        self.assertIn("Calibration ready and saved", servo.message.set.call_args.args[0])

    def test_saved_resolution_mismatch_rejects_camera_observation(self):
        servo = make_servo()
        servo.frame_size = (640, 480)
        servo.preview = None
        servo.pickup_centroid = None
        servo.capture = Mock()
        servo.capture.read.return_value = np.zeros((240, 320, 3), dtype=np.uint8)

        with self.assertRaisesRegex(ValueError, "resolution changed"):
            servo.observe(1)

    def test_teach_observation_reuses_the_live_preview_camera(self):
        servo = make_servo()
        servo.frame_size = None
        servo.capture = None
        servo.pickup_centroid = None
        servo.xy_measurement = Mock()
        servo.coarse_min_pixels = 130
        camera = Mock()
        camera.read.return_value = np.zeros((240, 320, 3), dtype=np.uint8)
        color = WristColor((10, 150, 90), (16, 255, 255))
        servo.preview = SimpleNamespace(camera=1, source=camera, color=color)
        samples = [(None, 0)] * 4 + [(handle((109.5, 120.5)), 1), (handle((110.0, 120.0)), 1),
                                    (handle((110.5, 119.5)), 1)]
        with patch("vision.viewer.FrameSource") as open_camera, patch(
                "vision.pickup.largest_orange_component", side_effect=samples), patch(
                "vision.pickup.wrist_xy_mask") as detect:
            self.assertEqual(servo.observe(1), handle((110.0, 120.0)))
        open_camera.assert_not_called()
        self.assertTrue(all(call.kwargs == {'color': color} for call in detect.call_args_list))
        self.assertEqual(camera.read.call_count, 4 + PICKUP_SAMPLE_FRAMES)
        servo.release()
        camera.close.assert_not_called()

    def test_wrist_alignment_uses_the_pixel_threshold_from_the_gui(self):
        servo = make_servo()
        servo.frame_size = None
        servo.capture = None
        servo.coarse_min_pixels = 130
        servo.pickup_centroid = None
        servo.xy_measurement = Mock()
        camera = Mock()
        camera.read.return_value = np.zeros((240, 320, 3), dtype=np.uint8)
        color = WristColor((10, 150, 90), (16, 255, 255))
        servo.preview = SimpleNamespace(camera=1, source=camera, color=color)
        component = handle((10.0, 100.0), clipped=True)
        with patch("vision.pickup.orange_rims", side_effect=AssertionError('XY must not find rims')), patch(
                "vision.pickup.largest_orange_component", return_value=(component, 1)) as coarse:
            target = servo.observe(1, allow_coarse=True)
            with self.assertRaisesRegex(OrangeTargetUnavailable, 'whole orange handle'):
                servo.observe(1)

        self.assertEqual(target, component)
        self.assertEqual(coarse.call_count, 2 * PICKUP_SAMPLE_FRAMES)
        self.assertTrue(all(call.args[1] == 130 for call in coarse.call_args_list))

    def test_sampled_colors_are_saved_and_reset_per_camera(self):
        first = WristColor((10, 150, 90), (16, 255, 255))
        second = WristColor((178, 60, 65), (5, 255, 255))
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'wrist_color.json'
            self.assertIsNone(load_wrist_color(0, path))
            save_wrist_color(0, first, path)
            save_wrist_color(1, second, path)
            self.assertEqual(load_wrist_color(0, path), first)
            self.assertEqual(load_wrist_color(1, path), second)
            save_wrist_color(0, None, path)
            self.assertIsNone(load_wrist_color(0, path))
            self.assertEqual(load_wrist_color(1, path), second)

    def test_load_restores_saved_fields_and_alignment_without_teaching(self):
        servo = make_servo()
        servo.fields = [Mock(), Mock()]
        servo.step_entry = Mock()
        servo.offset_entry = Mock()
        servo.message = Mock()
        hover = HoverPose((180.0, 10.0, 50.0), -90.0, 0.0)
        alignment = WristAlignment(hover, ((-0.1, 0.0), (0.0, -0.1)), (111.2, 121.4))
        profile = WristProfile(1, (110, 120), 20.0, (640, 480), 0.25, alignment, 94.5, coarse_min_pixels=130)

        with patch("gui.wrist_servo.load_wrist_profile", return_value=profile):
            servo.load()

        self.assertEqual(servo.taught_camera, profile.camera)
        self.assertEqual(servo.pickup_centroid, (111.2, 121.4))
        self.assertEqual(servo.reference, hover)
        self.assertEqual(servo.frame_size, (640, 480))
        np.testing.assert_array_equal(servo.mapping, alignment.mapping)
        servo.fields[1].insert.assert_called_once_with(0, "20.0")
        servo.step_entry.insert.assert_called_once_with(0, "0.25")
        servo.offset_entry.insert.assert_called_once_with(0, "94.5")
        self.assertEqual(servo.coarse_min_pixels, 130)
        self.assertIn("Saved calibration loaded", servo.message.set.call_args.args[0])

    def test_a_legacy_profile_cannot_authorize_centroid_motion(self):
        servo = make_servo()
        servo.fields = [Mock(), Mock()]
        servo.step_entry = Mock()
        servo.offset_entry = Mock()
        servo.message = Mock()
        servo.mapping = None
        servo.pickup_centroid = None
        hover = HoverPose((180.0, 10.0, 50.0), -90.0, 0.0)
        old_alignment = WristAlignment(hover, ((-0.1, 0.0), (0.0, -0.1)))
        profile = WristProfile(1, (110, 120), 20.0, (640, 480), alignment=old_alignment)

        with patch('gui.wrist_servo.load_wrist_profile', return_value=profile):
            servo.load()

        self.assertIsNone(servo.mapping)
        self.assertIsNone(servo.pickup_centroid)
        self.assertIn('Teach the orange centroid', servo.message.set.call_args.args[0])

    def test_first_teach_records_the_centroid_instead_of_the_legacy_pickup(self):
        servo = make_servo()
        servo.remaining = 0
        servo.samples = []
        servo.mapping = None
        servo.capture = None
        servo.message = Mock()
        servo.camera_index = Mock(return_value=1)
        servo.setup_pickup = (1, 2)
        servo.z_rim_radius = Mock(side_effect=ValueError('Invalid Z setting'))
        pose = HoverPose((180.0, 10.0, 50.0), -90.0, 0.0)
        servo.pose = Mock(return_value=((1500,) * 5, None, pose))
        servo.observe = Mock(return_value=handle((110.25, 120.75)))

        servo.teach()

        self.assertEqual(servo.pickup_centroid, (110.25, 120.75))
        self.assertEqual(servo.samples, [(pose, servo.pickup_centroid)])
        self.assertEqual(servo.taught_camera, 1)
        self.assertEqual(servo.reference, pose)
        servo.z_rim_radius.assert_not_called()

    def test_preview_shows_aligned_without_a_rim_and_resets_after_motion(self):
        preview = object.__new__(WristPreview)
        preview.camera = 1
        preview.color = None
        preview.source = Mock()
        frame = np.zeros((180, 240, 3), np.uint8)
        cv2.circle(frame, (90, 70), 24, (0, 140, 255), -1)
        preview.source.read.side_effect = lambda: frame.copy()
        row = {'pulse': 1400, 'busy': False, 'awaiting': False, 'job': None}
        preview.panel = SimpleNamespace(camera_index=lambda: 1, z_rim_radius=Mock(return_value=24.0), pickup_centroid=(90, 70),
                                        coarse_min_pixels=200, validate_wrist_frame=Mock(),
                                        app=SimpleNamespace(rows={1: row}, motion_locked=False))
        preview.frames = deque(maxlen=PICKUP_SAMPLE_FRAMES)
        preview.history = WristCentroidWindow()
        preview.pose_signature = None
        preview.discard_frames = 0
        preview.pixel_notice = ''
        preview.show_mask = Mock()
        preview.show_mask.get.return_value = False
        preview.pixel_status = Mock()
        preview.status = Mock()
        preview.rim_status = Mock()
        preview.image = Mock()
        preview.after = Mock()
        with patch('gui.wrist_preview.tk.PhotoImage'), patch('gui.wrist_preview.orange_rims', return_value=[]):
            for _ in range(3):
                preview.refresh()
            self.assertIn('XY alignment complete', preview.status.configure.call_args.kwargs['text'])
            self.assertIn('Rim unavailable', preview.rim_status.configure.call_args.kwargs['text'])
            self.assertIn('Valid frames 3/', preview.pixel_status.configure.call_args.kwargs['text'])
            preview.panel.z_rim_radius.side_effect = ValueError('Invalid Z radius')
            preview.refresh()
            self.assertIn('XY alignment complete', preview.status.configure.call_args.kwargs['text'])
            self.assertIn('Rim unavailable', preview.rim_status.configure.call_args.kwargs['text'])
            row['pulse'] = 1405
            preview.refresh()
            self.assertFalse(preview.history.samples)
            self.assertIn('settle', preview.status.configure.call_args.kwargs['text'])

    def test_offset_and_min_pixels_default_for_old_profiles_and_can_be_saved_without_teaching(self):
        hover = HoverPose((180.0, 10.0, 50.0), -90.0, 0.0)
        alignment = WristAlignment(hover, ((-0.1, 0.0), (0.0, -0.1)))
        profile = WristProfile(1, (110, 120), 20.0, (640, 480), 0.25, alignment)
        servo = make_servo()
        servo.remaining = 0
        servo.mapping = None
        servo.message = Mock()
        servo.offset_entry = Mock()
        servo.offset_entry.get.return_value = "94,5"
        servo.coarse_min_pixels = 160
        servo.step_mm = Mock(return_value=0.25)
        servo.camera_index = Mock(return_value=1)
        servo.z_rim_radius = Mock(return_value=24.0)

        with TemporaryDirectory() as directory:
            path = Path(directory) / "wrist_profile.json"
            save_wrist_profile(profile, path)
            data = json.loads(path.read_text(encoding="utf-8"))
            del data["camera_above_tcp_mm"]
            del data["coarse_min_pixels"]
            path.write_text(json.dumps(data), encoding="utf-8")
            self.assertEqual(load_wrist_profile(path).camera_above_tcp_mm, 95)
            self.assertEqual(load_wrist_profile(path).coarse_min_pixels, PICKUP_COARSE_MIN_PIXELS)
            with patch("gui.wrist_servo.load_wrist_profile", side_effect=lambda: load_wrist_profile(path)), patch(
                "gui.wrist_servo.save_wrist_profile", side_effect=lambda updated: save_wrist_profile(updated, path)
            ):
                servo.save()
            saved = load_wrist_profile(path)

        self.assertEqual(saved.camera_above_tcp_mm, 94.5)
        self.assertEqual(saved.coarse_min_pixels, 160)
        self.assertEqual(saved.radius, 24.0)
        self.assertEqual(saved.alignment, alignment)

    def test_preview_threshold_applies_live_and_saves_without_replacing_alignment(self):
        preview = object.__new__(WristPreview)
        preview.panel = SimpleNamespace(coarse_min_pixels=200, remaining=0, wrist_jog=None)
        preview.history = WristCentroidWindow()
        preview.history.add(handle((40.0, 50.0)), 1)
        preview.frames = deque()
        preview.min_pixels_text = Mock()
        preview.min_pixels_text.get.return_value = ""
        self.assertFalse(preview.update_minimum())
        self.assertEqual(preview.panel.coarse_min_pixels, 200)

        preview.min_pixels_text.get.return_value = "150"
        self.assertTrue(preview.update_minimum())
        self.assertEqual(preview.panel.coarse_min_pixels, 150)
        self.assertFalse(preview.history.samples)

        hover = HoverPose((180.0, 10.0, 50.0), -90.0, 0.0)
        alignment = WristAlignment(hover, ((-0.1, 0.0), (0.0, -0.1)))
        profile = WristProfile(1, (110, 120), 20.0, (640, 480), alignment=alignment, grasp_radius_px=44)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "wrist_profile.json"
            save_wrist_profile(profile, path)
            with patch("gui.wrist_preview.load_wrist_profile", side_effect=lambda: load_wrist_profile(path)), patch(
                "gui.wrist_preview.save_wrist_profile", side_effect=lambda updated: save_wrist_profile(updated, path)
            ):
                preview.save_minimum()
            saved = load_wrist_profile(path)
        self.assertEqual(saved.coarse_min_pixels, 150)
        self.assertEqual(saved.alignment, alignment)
        self.assertEqual(saved.grasp_radius_px, 44)

    def test_alignment_moves_toward_target_with_bounded_xy_and_stops_at_pickup(self):
        servo = make_servo()
        pose = SimpleNamespace(tcp=(180.0, 10.0, 50.0), pitch_deg=-90.0, roll_deg=0.0)
        servo.reference = pose
        servo.camera_index = Mock(return_value=1)
        servo.taught_camera = 1
        servo.pickup_centroid = (100, 100)
        # Moving the camera in +X moves the orange image toward -U.
        servo.mapping = np.diag([-0.5, -0.5])
        start = (1500,) * 5
        target = (1501,) * 5
        model = Mock()
        model.inverse_kinematics.return_value = [SimpleNamespace(pwm=target)]
        model.forward_pwm.return_value = SimpleNamespace(tcp=(180.5, 10.0, 50.0))
        servo.pose = Mock(return_value=(start, model, pose))
        servo.observe = Mock(return_value=handle((120.0, 100.0), clipped=True))
        servo.step_mm = Mock(return_value=2.0)
        servo.s1_direction = S1Direction.LEFT
        servo.begin_xy()
        servo.capture = None
        servo.approach = None
        servo.message = Mock()
        servo.app = Mock(syncing=True)

        servo.step()

        self.assertEqual(model.inverse_kinematics.call_args.args, (180.5, 10.0, 50.0, -90.0, 0.0))
        model.validate_path.assert_called_once_with(start, target)
        servo.app.move_cartesian.assert_called_once_with(start, target, wrist=True)
        self.assertIn('Coarse orange alignment', servo.message.set.call_args.args[0])

        servo.pose.return_value = (target, model, pose)
        servo.observe.return_value = handle((102.0, 100.0))
        servo.step()

        self.assertEqual(servo.remaining, 0)
        servo.app.move_cartesian.assert_called_once()
        servo.message.set.assert_called_with('XY alignment complete within 2.0 px.')

    def test_reversal_probes_s1_until_vision_sees_movement_then_resumes(self):
        servo = make_servo()
        model = simulate_base(servo)
        servo.mapping = np.diag([0.1, 0.1])
        servo.s1_direction = S1Direction.LEFT
        servo.observe = Mock(return_value=handle((100, 115)))
        servo.begin_xy()
        normal_steps = servo.remaining

        for _ in range(4):
            servo.step()
        self.assertEqual(servo.backlash_steps, 4)
        self.assertEqual(servo.remaining, normal_steps)
        self.assertEqual(servo.s1_direction, S1Direction.UNKNOWN)
        for command in servo.app.move_cartesian.call_args_list:
            start, target = command.args
            self.assertLess(target[0], start[0])
            self.assertEqual(target[1:], start[1:])
        self.assertEqual(model.validate_path.call_count, 4)
        self.assertLess(servo.travel_left, 8.0)

        servo.observe.return_value = handle((100, 110))
        servo.step()
        self.assertEqual(servo.s1_direction, S1Direction.RIGHT)
        self.assertEqual(servo.backlash_steps, 4)
        self.assertEqual(servo.remaining, normal_steps - 1)
        self.assertIn('10.0 px', servo.message.set.call_args.args[0])

    def test_unconfirmed_backlash_stops_at_the_shared_travel_limit(self):
        servo = make_servo()
        simulate_base(servo)
        servo.mapping = np.diag([0.1, 0.1])
        servo.observe = Mock(return_value=handle((100, 115)))
        servo.begin_xy()
        servo.travel_left = 0.8
        servo.step()
        servo.app.syncing = False
        servo.step()

        self.assertEqual(servo.app.move_cartesian.call_count, 1)
        self.assertEqual(servo.remaining, 0)
        self.assertEqual(servo.s1_direction, S1Direction.UNKNOWN)
        self.assertIn('S1 movement unconfirmed', servo.message.set.call_args.args[0])

    def test_wrist_jog_takes_its_origin_from_confirmed_motion(self):
        servo = make_servo()
        simulate_base(servo)
        servo.mapping = None
        servo.samples = [(servo.reference, servo.pickup_centroid)]
        servo.observe = Mock(return_value=handle((100, 100)))
        servo.jog(0, -1)
        servo.continue_wrist_jog()
        self.assertIsNone(servo.teach_origin)
        self.assertTrue(servo.teach_blocked)

        servo.observe.return_value = handle((100, 96))
        after_takeup = servo.pose.return_value[2]
        servo.continue_wrist_jog()
        self.assertEqual(servo.teach_origin, (after_takeup, (100, 96)))
        self.assertTrue(servo.wrist_jog.finishing)
        servo.observe.return_value = handle((100, 91))
        servo.continue_wrist_jog()
        self.assertIsNone(servo.wrist_jog)
        self.assertFalse(servo.teach_blocked)

    def test_resets_s1_direction_on_connection_and_disabled_pwm(self):
        app = object.__new__(App)
        app.wrist = make_servo()
        with patch('gui.robot_control.JointControlApp.on_event'):
            for event in ({'type': 'connected'}, {'type': 'state', 'pulse': None}):
                app.wrist.s1_direction = S1Direction.LEFT
                app.on_event(event)
                self.assertEqual(app.wrist.s1_direction, S1Direction.UNKNOWN)
<<<<<<< Updated upstream
=======


class PickLiftTests(unittest.TestCase):
    def setUp(self):
        self.servo = servo = make_servo()
        self.pick = servo.pick_lift
        self.model = model = offline_kinematics()
        self.pwm = model.inverse_kinematics(139, 0, 60, -75, -88.4)[0].pwm
        servo.pose = Mock(side_effect=lambda: (self.pwm, model, model.forward_pwm(self.pwm)))
        servo.camera_index = Mock(return_value=0)
        servo.taught_camera = 0
        servo.cell_entry = Mock()
        servo.cell_entry.get.return_value = ''
        servo.app.rows = {6: {'pulse': 1100, 'lo': 400, 'hi': 2600}}
        servo.app.cartesian.model.return_value = model
        servo.app.send_joint.return_value = True
        servo.app.move_cartesian.side_effect = lambda *args, **kwargs: setattr(servo.app, 'syncing', True)
        servo.start_approach = Mock()
        servo.set_pick_controls = Mock()
        servo.settled_step = Mock()
        servo.xy_measurement = Mock()
        self.profile = WristProfile(0, (100, 100), None, (640, 480),
                                    alignment=self.alignment(60), lower_alignment=self.alignment(35))
        self.timers = {}
        servo.after.side_effect = self.schedule
        servo.after_cancel = Mock(side_effect=self.timers.pop)
        servo.activate_height = Mock(side_effect=self.activate_height)

    @staticmethod
    def alignment(z):
        return WristAlignment(HoverPose((139, 0, z), -75, -88.4), ((0.06, 0), (0, 0.06)), (100, 100))

    def activate_height(self, mode, profile):
        alignment = profile.alignment if mode == 'Hover' else profile.lower_alignment
        self.servo.height_mode = mode
        self.servo.reference = alignment.hover
        self.servo.pickup_centroid = alignment.pickup_centroid
        self.servo.mapping = np.array(alignment.mapping)

    def schedule(self, delay_ms, callback):
        token = object()
        self.timers[token] = (delay_ms, callback)
        return token

    def run_pending(self):
        _, callback = self.timers.pop(self.pick.pending)
        callback()

    def start_pick(self, profile=None, *, experimental=False):
        with patch('gui.pick_lift.load_wrist_profile', return_value=profile or self.profile):
            self.pick.start(experimental=experimental)

    def test_tilt_pick_acquires_at_hover_then_aligns_at_lower_before_grip(self):
        lower = self.profile.lower_alignment
        profile = replace(self.profile, lower_alignment=replace(lower, hover=replace(lower.hover, pitch_deg=-77)))
        self.start_pick(profile, experimental=True)
        self.servo.capture = Mock()
        missing = WristAcquisition('no orange handle')
        found = WristAcquisition('stable', handle((100, 100)))
        self.servo.observe_wrist_acquisition = Mock(side_effect=[missing, found])
        self.pick.approach_complete((139, 0))
        self.run_pending()
        self.assertEqual(self.pick.phase, PickPhase.TILT_ACQUIRE)
        self.assertTrue(self.pick.awaiting_sync)
        self.finish_column()
        self.assertEqual(self.pick.phase, PickPhase.LOWER_ALIGN)
        pose = self.model.forward_pwm(self.pwm)
        self.assertAlmostEqual(pose.tcp[2], 35, delta=0.5)
        self.assertAlmostEqual(pose.pitch_deg, -77, delta=1)
        self.servo.settled_step.assert_called_once()
        self.servo.app.send_joint.assert_not_called()
        self.servo.finish_alignment('XY alignment complete.')
        self.run_pending()
        self.finish_column()
        self.assertEqual(self.pick.phase, PickPhase.GRIP)
        self.servo.app.send_joint.assert_called_once()

    def test_tilt_pick_stops_at_taught_pitch_if_the_wrist_has_no_target(self):
        self.start_pick(experimental=True)
        self.servo.capture = Mock()
        self.servo.observe_wrist_acquisition = Mock(return_value=WristAcquisition('no orange handle'))
        self.pick.approach_complete((139, 0))
        self.run_pending()
        self.assertFalse(self.pick.active)
        self.servo.app.move_cartesian.assert_not_called()
        self.servo.app.send_joint.assert_not_called()

    def finish_column(self):
        while self.pick.awaiting_sync:
            self.assertIsNone(self.pick.pending)
            start, target = self.servo.app.move_cartesian.call_args.args
            self.assertEqual(start, self.pwm)
            self.servo.motion_event('moving')
            self.assertIsNone(self.pick.pending)
            self.pwm = target
            self.servo.app.syncing = False
            self.servo.motion_event('done')
            self.assertGreater(self.timers[self.pick.pending][0], 0)
            self.run_pending()

    def acquire(self):
        self.servo.approach = OverheadRun(None, 'X', (1, 1), self.profile.alignment.hover, Mock(), empirical=True,
                                         handoff_reference=self.profile.alignment.pickup_centroid)
        self.servo.approach.target = (139, 0)
        self.servo.remaining = 1
        self.assertTrue(self.servo.finish_or_hold_for_wrist(self.pwm, WristAcquisition('stable', handle((100, 100)), 'X')))
        self.run_pending()

    def test_center_pick_waits_for_every_move_and_the_gripper(self):
        self.start_pick()
        self.servo.start_approach.assert_called_once_with(empirical=True, cell_override=(1, 1))
        self.assertEqual(self.pick.phase, PickPhase.APPROACH)
        self.acquire()
        self.assertEqual(self.pick.phase, PickPhase.HOVER_ALIGN)

        # Use a post-alignment XY different from the overhead target.
        self.pwm = self.model.inverse_kinematics(142, 3, 60, -75, -88.4)[0].pwm
        hover = self.model.forward_pwm(self.pwm).tcp
        self.servo.finish_alignment('XY alignment complete.')
        self.run_pending()
        self.finish_column()
        self.assertEqual(self.pick.phase, PickPhase.LOWER_ALIGN)
        lower = self.model.forward_pwm(self.pwm).tcp
        self.assertAlmostEqual(lower[2], 35, delta=0.5)
        self.assertLess(math.dist(lower[:2], hover[:2]), 0.5)

        self.pwm = self.model.inverse_kinematics(140, 0, 35, -75, -88.4)[0].pwm
        lower = self.model.forward_pwm(self.pwm).tcp
        self.servo.finish_alignment('Accepted stable precision limit at 4.6 px.')
        self.run_pending()
        self.finish_column()
        self.assertEqual(self.pick.phase, PickPhase.GRIP)
        grasp = self.model.forward_pwm(self.pwm).tcp
        self.assertAlmostEqual(grasp[2], 11, delta=0.5)
        self.assertLess(math.dist(grasp[:2], lower[:2]), 0.5)
        self.servo.app.send_joint.assert_called_once_with(self.servo.app.client.move, 6, 1600, pick=True)
        self.pick.gripper_event({'pulse': 1600, 'busy': True})
        self.assertIsNone(self.pick.pending)
        self.servo.app.rows[6]['pulse'] = 1600
        self.pick.gripper_event({'pulse': 1600, 'busy': False})
        self.assertGreater(self.timers[self.pick.pending][0], 0)
        self.run_pending()
        self.assertEqual(self.pick.phase, PickPhase.LIFT)
        self.finish_column()
        lifted = self.model.forward_pwm(self.pwm).tcp
        self.assertAlmostEqual(lifted[2], 60, delta=0.5)
        self.assertLess(math.dist(lifted[:2], grasp[:2]), 0.5)
        self.assertFalse(self.pick.active)
        self.assertFalse(self.timers)

    def test_pick_handoff_checks_the_pixel_error_without_requiring_a_cell_for_one_confirmed_piece(self):
        self.start_pick()
        servo = self.servo
        servo.overhead_entry = Mock()
        servo.overhead_entry.get.return_value = '300'
        servo.piece_entry = Mock()
        servo.piece_entry.get.return_value = 'X'
        servo.height_mode = 'Lower'
        servo.pickup_centroid = (440.1, 100)
        servo.frame_size = None
        servo.move_xy = Mock(return_value=self.pwm)
        servo.app.client.log = []
        servo.observe_wrist_acquisition = Mock(side_effect=(
            WristAcquisition('stable', handle((440.1, 100)), 'X'),
            WristAcquisition('stable', handle((260, 100)), 'X'),
            WristAcquisition('stable', handle((222.7, 100))),
        ))
        piece = OverheadPiece('X', (139.0, 0.0), (1, 1), 100.0)
        transient = OverheadPiece('X', (81.0, 0.0), (2, 1), 100.0)
        off_board = OverheadPiece('X', (250.0, 0.0), None, 100.0)
        observations = ((Mock(), [piece, transient, off_board]), (Mock(), [piece, off_board]), (Mock(), [piece, off_board]))
        estimates = [((139, dy, 65.5), 210, (125, dy)) for dy in (52.7, 45, 38)]
        with (patch('vision.board.load_layout'),
              patch('vision.viewer.FrameSource'),
              patch('vision.tracker.BoardTracker'),
              patch('vision.overhead_pickup.observe_overhead_pieces', side_effect=observations),
              patch('vision.overhead_pickup.estimate_tcp_from_tag_ray', side_effect=estimates)):
            WristServo.start_approach(servo, empirical=True, cell_override=(1, 1))
            self.assertEqual(servo.approach.handoff_reference, self.profile.alignment.pickup_centroid)
            self.assertIsNone(self.pick.pending)
            self.assertIn('Overhead error: 52.7 mm | Wrist error: 340.1 px', servo.app.client.log[-1])
            servo.approach_step()
            self.assertIsNone(self.pick.pending)
            servo.approach_step()

        self.assertEqual(servo.move_xy.call_count, 2)
        self.assertIsNotNone(self.pick.pending)
        self.assertIn('Wrist error: 122.7 px', servo.app.client.log[-1] + servo.app.client.log[-2])
        self.run_pending()
        self.assertEqual(self.pick.phase, PickPhase.HOVER_ALIGN)
        servo.app.send_joint.assert_not_called()

    def test_pick_approach_halves_second_increase_and_stops_on_third(self):
        self.start_pick()
        servo = self.servo
        start = self.pwm
        servo.approach = OverheadRun(Mock(), 'X', (1, 1), self.profile.alignment.hover, Mock(),
                                    empirical=True, handoff_reference=(100, 100))
        servo.remaining = 16
        servo.move_xy = Mock(return_value=start)
        servo.observe_wrist_acquisition = Mock(side_effect=[
            WristAcquisition('stable', handle((100 + error, 100)), 'X')
            for error in (150, 155, 155, 160, 160, 165, 165)
        ])
        piece = OverheadPiece('X', (139.0, 0.0), (1, 1), 100.0)
        estimate = ((139, 40, 65.5), 210, (125, 40))
        with (patch('vision.overhead_pickup.observe_overhead_pieces', return_value=(Mock(), [piece])),
              patch('vision.overhead_pickup.estimate_tcp_from_tag_ray', return_value=estimate)):
            servo.approach_step()
            for _ in range(3):
                move_count = servo.move_xy.call_count
                servo.approach_step()
                self.assertEqual(servo.move_xy.call_count, move_count)
                delay, callback = self.timers.pop(servo.pending)
                self.assertEqual(delay, APPROACH_SETTLE_MS)
                self.assertIn('Holding at Hover to confirm', servo.message.set.call_args.args[0])
                callback()

        self.assertFalse(self.pick.active)
        self.assertFalse(self.timers)
        self.assertIn('consecutive increases 3', servo.message.set.call_args.args[0])
        moves = servo.move_xy.call_args_list
        y = servo.pose()[2].tcp[1]
        for call, delta in zip(moves, (-4, -4, -2), strict=True):
            self.assertAlmostEqual(call.args[3] - y, delta)
        servo.app.send_joint.assert_not_called()

    def test_pick_approach_holds_for_an_occluded_handle_without_handoff_or_worsening(self):
        self.start_pick()
        servo = self.servo
        servo.approach = OverheadRun(Mock(), 'X', (1, 1), self.profile.alignment.hover, Mock(),
                                    empirical=True, handoff_reference=(100, 100),
                                    progress=WristProgress(clear_area=12331, error_px=103.8))
        servo.remaining = 16
        obscured = replace(handle((208.8, 100)), area=8790, center_quality='unreliable', occluded=True)

        self.assertTrue(servo.finish_or_hold_for_wrist(self.pwm, WristAcquisition('obscured', obscured, retry=True)))

        self.assertIsNone(self.pick.pending)
        self.assertIsNone(servo.approach.wrist_error_px)
        self.assertEqual(servo.approach.progress.increases, 0)
        self.assertEqual(servo.approach.progress.clear_area, 12331)
        self.assertIn('Orange area 8,790 px | center unreliable | occlusion yes', servo.message.set.call_args.args[0])
        servo.app.move_cartesian.assert_not_called()
        servo.app.send_joint.assert_not_called()

    def test_pick_does_not_align_or_descend_at_the_overhead_limit_without_a_near_wrist_target(self):
        self.start_pick()
        servo = self.servo
        servo.approach = OverheadRun(Mock(), 'X', (1, 1), self.profile.alignment.hover, Mock(),
                                    empirical=True, handoff_reference=(100, 100))
        servo.remaining = 16
        servo.observe_wrist_acquisition = Mock(return_value=WristAcquisition('stable', handle((226, 100)), 'X'))
        piece = OverheadPiece('X', (139.0, 0.0), (1, 1), 100.0)
        with (patch('vision.overhead_pickup.observe_overhead_pieces', return_value=(Mock(), [piece])),
              patch('vision.overhead_pickup.estimate_tcp_from_tag_ray', return_value=((139, 5, 65.5), 210, (125, 5)))):
            servo.approach_step()

        self.assertFalse(self.pick.active)
        self.assertFalse(self.timers)
        self.assertIn('Overhead estimate reached the 5 mm limit', servo.message.set.call_args.args[0])
        servo.settled_step.assert_not_called()
        servo.app.move_cartesian.assert_not_called()
        servo.app.send_joint.assert_not_called()

    def test_requires_center_cell_and_both_teach_references(self):
        self.servo.cell_entry.get.return_value = '0,1'
        self.start_pick()
        self.assertFalse(self.pick.active)
        self.assertIn('center cell 1,1', self.servo.message.set.call_args.args[0])
        self.servo.cell_entry.get.return_value = ''
        self.start_pick(WristProfile(0, (100, 100), None, (640, 480), alignment=self.profile.alignment))
        self.assertFalse(self.pick.active)
        self.assertIn('Save Lower Teach', self.servo.message.set.call_args.args[0])
        self.servo.start_approach.assert_not_called()

    def test_cancel_discards_next_stage_and_late_events(self):
        self.start_pick()
        self.acquire()
        self.servo.finish_alignment('XY alignment complete.')
        self.run_pending()
        self.assertIsNotNone(self.pick.watchdog)
        self.servo.stop('Cancelled by the operator.', hold_for_pick=False)
        self.servo.motion_event('done')
        self.assertFalse(self.pick.active)
        self.assertFalse(self.timers)
        self.servo.app.move_cartesian.assert_called_once()
        self.servo.app.send_joint.assert_not_called()

    def test_rejected_vertical_motion_stops_the_sequence(self):
        self.start_pick()
        self.acquire()
        self.servo.finish_alignment('XY alignment complete.')
        self.run_pending()
        self.servo.app.syncing = False
        self.servo.motion_event('limits')
        self.assertFalse(self.pick.active)
        self.assertFalse(self.timers)
        self.servo.app.move_cartesian.assert_called_once()
        self.servo.app.send_joint.assert_not_called()

    def test_unverified_descent_is_blocked_before_first_segment(self):
        self.start_pick()
        self.acquire()
        self.servo.finish_alignment('XY alignment complete.')
        with patch.object(self.model, 'validate_path', side_effect=(None, ValueError('Table clearance.'))):
            self.run_pending()
        self.assertFalse(self.pick.active)
        self.assertFalse(self.timers)
        self.servo.app.move_cartesian.assert_not_called()

    def test_gripper_acknowledgement_arrives_through_robot_control(self):
        self.start_pick()
        self.servo.app = app = object.__new__(App)
        app.wrist = self.servo
        app.parking = app.syncing = False
        app.client = Mock()
        app.client.log = []
        app.on_view_changed = Mock()
        app.update_output = Mock()
        app.sync_slider_targets = Mock()
        app.rows = {6: {'pulse': 1100, 'busy': False, 'holding': False, 'button': Mock()}}
        self.pick.phase = PickPhase.GRIP
        self.assertFalse(app.send_joint(app.client.move, 6, 1200))
        app.client.move.assert_not_called()
        self.assertTrue(app.send_joint(app.client.move, 6, 1600, pick=True))
        app.on_event({'type': 'state', 'motor': 6, 'pulse': 1500, 'busy': True})
        self.assertIsNone(self.pick.pending)
        app.on_event({'type': 'state', 'motor': 6, 'pulse': 1600, 'busy': False})
        self.assertFalse(app.rows[6]['awaiting'])
        self.assertIsNotNone(self.pick.pending)

    def test_hover_confirms_seven_pixels_without_sending_a_fine_correction(self):
        self.start_pick()
        self.acquire()
        target = handle((100, 107.3))
        self.servo.observe = Mock(return_value=target)
        self.servo.xy_target = Mock()
        self.servo.settled_step = lambda: WristServo.settled_step(self.servo)

        self.servo.step(first_target=target)
        self.assertIsNone(self.pick.pending)
        self.assertEqual(self.timers[self.servo.pending][0], WRIST_XY_CONFIRM_MS)
        for _ in range(WRIST_XY_SETTLE_WINDOWS):
            _, callback = self.timers.pop(self.servo.pending)
            callback()

        self.assertIsNotNone(self.pick.pending)
        self.servo.xy_target.assert_not_called()
        self.servo.app.move_cartesian.assert_not_called()

    def test_lower_precision_limit_requires_a_settled_residual_at_most_five_pixels(self):
        for error, settled, accepted in ((4.6, True, True), (5.0, True, True), (5.1, True, False), (4.6, False, False)):
            with self.subTest(error=error, settled=settled):
                self.setUp()
                self.start_pick()
                self.acquire()
                self.servo.finish_alignment('Hover aligned.')
                self.run_pending()
                self.finish_column()
                self.assertEqual(self.pick.phase, PickPhase.LOWER_ALIGN)
                self.servo.app.move_cartesian.reset_mock()
                target = handle((100, 100 + error))
                self.servo.xy_confirmation_error = error
                self.servo.observe = Mock(return_value=target)
                self.servo.fine_xy_target = Mock(return_value=None)
                self.servo.step(first_target=target if settled else None)
                self.assertEqual(self.pick.active, accepted)
                self.assertEqual(self.pick.pending is not None, accepted)
                self.servo.app.move_cartesian.assert_not_called()
>>>>>>> Stashed changes
