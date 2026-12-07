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
from gui.wrist_servo import OverheadRun, S1Direction, TICKS_PER_US, WristAcquisition, WristServo, pwm_ticks
from config.vision_config import (APPROACH_SETTLE_MS, APPROACH_TAG_RETRIES, PICKUP_COARSE_MIN_PIXELS,
                                  PICKUP_SAMPLE_FRAMES, WRIST_SETTLE_DISCARD_FRAMES, WRIST_SETTLE_MS,
                                  WRIST_XY_CONFIRM_MS, WRIST_XY_SETTLE_RETRIES)
from robot.pick_place import offline_kinematics
from vision.overhead_pickup import ApproachObservation, GripperTagUnavailable, OverheadPiece
from vision.pickup import OrangeComponent, OrangeTargetUnavailable, OrangeTargetUnstable, WristCentroidWindow
from vision.viewer import FrameSource
from vision.wrist_profile import (HoverPose, WristAlignment, WristColor, WristProfile, load_wrist_color,
                                  load_wrist_profile, save_wrist_color, save_wrist_profile)


def handle(center, *, clipped=False):
    return OrangeComponent(center, 1000, clipped, (0, 0, 50, 50))


def make_servo():
    servo = object.__new__(WristServo)
    servo.height_mode = 'Hover'
    servo.saved_profile = None
    servo.xy_reference = None
    servo.s1_direction = S1Direction.UNKNOWN
    servo.backlash = None
    servo.s1_confirmation_center = None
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
    servo.wrist_move = None
    servo.wrist_move_number = 0
    servo.xy_settling = None
    servo.pickup_centroid = None
    servo.remaining = 0
    servo.message = Mock()
    servo.after = Mock()
    return servo


def simulate_base(servo, *, reach_per_us=0.0):
    model = Mock()
    model.lateral_mm = 0.0

    def forward(pwm):
        yaw = math.radians((pwm[0] - 1500) * 0.1)
        radius = 140 + (pwm[1] - 1500) * reach_per_us
        return HoverPose((radius * math.cos(yaw), radius * math.sin(yaw), 100), -80, -90)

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
    def test_inspect_overhead_needs_no_teach_and_displays_ray_when_pnp_fails(self):
        servo = make_servo()
        servo.mapping = servo.reference = None
        servo.overhead_entry = Mock()
        servo.overhead_entry.get.return_value = '300'
        servo.app.rows = {6: {'pulse': 1100}}
        model = Mock(lateral_mm=10.3)
        model.pwm_to_angles.return_value = (20.0, 0, 0, 0, 0)
        servo.pose = Mock(return_value=((1500,) * 5, model, HoverPose((139, 0, 60), -75, -88.4)))
        servo.show_overhead_inspection = Mock()
        tracker = Mock(current_board=True)
        source = Mock()

        with (patch('vision.board.load_layout'),
              patch('vision.tracker.BoardTracker', return_value=tracker),
              patch('vision.viewer.FrameSource', return_value=source) as open_camera,
              patch('vision.overhead_pickup.estimate_tcp_from_tag_ray',
                    side_effect=(((138, -1, 71.6), 216.5, (100, -20)), ((111.9, -9.8, 65.5), 210, (100, -21)),
                                 ((137, -2, 64.0), 205, (98, -21))))
              as estimate,
              patch('vision.camera.locate_effector_from_tag_pose', side_effect=ValueError('Ambiguous tag')),
              patch('vision.overhead_pickup.observe_approach', side_effect=ValueError('Ambiguous tag'))):
            servo.inspect_overhead_pose()
            report, apply_overrides = servo.show_overhead_inspection.call_args.args
            overridden = apply_overrides(205.0, -70.0)

        open_camera.assert_called_once_with(300)
        source.close.assert_called_once()
        self.assertEqual(estimate.call_count, 3)
        self.assertEqual(estimate.call_args_list[0].kwargs['tag_height_mm'], None)
        self.assertEqual(estimate.call_args_list[1].kwargs['tag_height_mm'], 210.0)
        self.assertEqual(estimate.call_args_list[1].kwargs['actual_pitch_deg'], -85.3)
        self.assertEqual(estimate.call_args_list[1].kwargs['tag_to_tcp_mm'], 145.0)
        estimate.assert_called_with(tracker.camera.return_value, tracker.gripper_tag, closed_tcp_z_mm=60, yaw_deg=20.0,
                                    pitch_deg=-75, tag_to_tcp_mm=150.0, lateral_mm=10.3, tag_height_mm=205.0,
                                    actual_pitch_deg=-70.0)
        self.assertIn('Tag ray + FK (calculated)', report)
        self.assertIn('X 100.0   Y -20.0 mm', report)
        self.assertIn('Tag ray (empirical open Hover)', report)
        self.assertIn('Tag height 210.0 mm (empirical)', report)
        self.assertIn('PnP with measured offset unavailable', report)
        self.assertIn('Tag ray + FK (manual overrides)', overridden)
        self.assertIn('X 98.0   Y -21.0 mm', overridden)
        self.assertIn('Tag height 205.0 mm (manual)', overridden)
        servo.app.move_cartesian.assert_not_called()

    def test_busy_linux_wrist_camera_cannot_fall_back_to_firewire(self):
        with patch('vision.viewer.sys.platform', 'linux'), patch('vision.viewer.cv2.VideoCapture') as capture:
            capture.return_value.isOpened.return_value = False
            with self.assertRaisesRegex(SystemExit, '/dev/video0'):
                FrameSource(0, wrist=True)
            capture.assert_called_once_with(0, cv2.CAP_V4L2)
            capture.return_value.release.assert_called_once()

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
        servo.settled_step = Mock()
        with patch("vision.overhead_pickup.observe_overhead_piece", return_value=(Mock(), (155.0, 0.0))), patch(
            "vision.overhead_pickup.observe_approach"
        ) as estimate:
            servo.approach_step()

        estimate.assert_not_called()
        overhead.close.assert_called_once()
        wrist_capture.close.assert_not_called()
        self.assertIsNone(servo.approach)
        servo.settled_step.assert_called_once_with(first_target=wrist_target)

    def test_approach_reports_incomplete_teach_on_a_synchronized_bridge(self):
        servo = make_servo()
        servo.samples = [Mock(), Mock()]
        servo.mapping = None
        servo.pose = Mock()

        servo.start_approach()

        message = servo.message.set.call_args.args[0]
        self.assertIn('Hover Teach incomplete (2/3)', message)
        servo.app.client.log.append.assert_called_once_with(f'[Overhead] {message}')
        servo.pose.assert_not_called()
        self.assertEqual(servo.remaining, 0)

    def test_approach_xy_ignores_occluded_centroid_shift_and_stops_at_5_mm_without_wrist_target(self):
        servo = make_servo()
        servo.mapping = servo.reference = None
        servo.frame_size = None
        servo.camera_index = Mock(return_value=0)
        servo.observe_wrist_acquisition = Mock(return_value=WristAcquisition('Orange target not detected.'))
        servo.try_wrist_handoff = Mock(side_effect=AssertionError('Approach XY does not hand off'))
        servo.app.rows = {6: {'pulse': 1100}}
        servo.overhead_entry = Mock()
        servo.overhead_entry.get.return_value = '300'
        servo.cell_entry = Mock()
        servo.cell_entry.get.return_value = '1,1'
        servo.piece_entry = Mock()
        servo.piece_entry.get.return_value = 'X'
        model = offline_kinematics()
        start = model.inverse_kinematics(139, 12, 60, -75, -88.4)[0].pwm
        servo.pose = Mock(return_value=(start, model, model.forward_pwm(start)))

        def simulate_move(_start, target, *, wrist):
            self.assertFalse(wrist)
            servo.pose.return_value = (target, model, model.forward_pwm(target))
            servo.app.syncing = True

        servo.app.move_cartesian.side_effect = simulate_move
        tracker, source, wrist_source, camera = Mock(), Mock(), Mock(), Mock()
        piece = OverheadPiece('X', (139.0, 25.0), (1, 1), 100.0)
        occluded = OverheadPiece('X', (139.0, 34.0), (1, 1), 40.0)
        estimates = [((139, y, 65.5), 210.0, (127, y + 10.3)) for y in (7.5, 18.1, 20.0)]
        with (patch('vision.board.load_layout'),
              patch('vision.tracker.BoardTracker', return_value=tracker),
              patch('vision.viewer.FrameSource', side_effect=(source, wrist_source)),
              patch('vision.overhead_pickup.observe_overhead_pieces',
                    side_effect=((camera, [piece]), (camera, [occluded]), (camera, []))),
              patch('vision.overhead_pickup.observe_approach', side_effect=AssertionError('Expected Tag ray')),
              patch('vision.overhead_pickup.estimate_tcp_from_tag_ray', side_effect=estimates) as ray,
              patch.object(model, 'validate_path', wraps=model.validate_path) as check_path):
            servo.start_approach(empirical=True)
            for _ in range(2):
                servo.app.syncing = False
                servo.approach_step()

        self.assertEqual(servo.app.move_cartesian.call_count, 2)
        self.assertEqual(check_path.call_count, 2)
        self.assertEqual(ray.call_count, 3)
        self.assertTrue(all(sample.kwargs['actual_pitch_deg'] == -85.3 for sample in ray.call_args_list))
        self.assertTrue(all(sample.kwargs['tag_to_tcp_mm'] == 145.0 for sample in ray.call_args_list))
        self.assertIsNone(servo.approach)
        self.assertEqual(servo.remaining, 0)
        source.close.assert_called_once()
        wrist_source.close.assert_called_once()
        self.assertEqual(servo.observe_wrist_acquisition.call_count, 3)
        message = servo.message.set.call_args.args[0]
        self.assertIn('Wrist target not acquired', message)
        self.assertIn('Overhead error: 5.0 mm', message)

    def test_approach_xy_holds_for_wrist_then_stops_at_hover_despite_overhead_error(self):
        servo = make_servo()
        servo.mapping = servo.reference = None
        servo.try_wrist_handoff = Mock(side_effect=AssertionError('Do not start Align XY'))
        servo.app.rows = {6: {'pulse': 1100}}
        model = Mock(lateral_mm=10.3)
        model.pwm_to_angles.return_value = (0,) * 5
        origin = HoverPose((139, 0, 60), -75, -88.4)
        start = (1500,) * 5
        servo.pose = Mock(return_value=(start, model, origin))
        servo.remaining = 16
        source = Mock()
        servo.approach = OverheadRun(Mock(), 'X', (1, 1), origin, source, empirical=True, wrist_camera=0)
        servo.observe_wrist_acquisition = Mock(side_effect=(
            WristAcquisition('Orange centroid detected but unstable.', retry=True),
            WristAcquisition('stable handle, 1,000 px', handle((80, 90)), 'X'),
        ))
        piece = OverheadPiece('X', (139.0, 25.0), (1, 1), 100.0)
        other = OverheadPiece('O', (139.0, -25.0), (1, 2), 100.0)
        with (patch('vision.overhead_pickup.observe_overhead_pieces', return_value=(Mock(), [piece, other])),
              patch('vision.overhead_pickup.estimate_tcp_from_tag_ray', return_value=((139, 0, 65.5), 210, (125, 0)))):
            servo.approach_step()
            self.assertEqual(servo.approach.target, piece.xy)
            self.assertEqual(servo.remaining, 16)
            servo.after.assert_called_once_with(APPROACH_SETTLE_MS, servo.approach_step)
            self.assertIn('Holding at Hover', servo.message.set.call_args.args[0])
            servo.approach_step()

        self.assertIsNone(servo.approach)
        self.assertEqual(servo.remaining, 0)
        servo.app.move_cartesian.assert_not_called()
        source.close.assert_called_once()
        message = servo.message.set.call_args.args[0]
        self.assertIn('Wrist target acquired', message)
        self.assertIn('Overhead error: 25.0 mm', message)

    def test_approach_xy_rejects_clipped_wrist_components_even_if_stable(self):
        servo = make_servo()
        servo.camera_index = Mock(return_value=0)
        servo.capture = Mock()
        servo.capture.read.return_value = np.zeros((240, 320, 3), dtype=np.uint8)
        servo.frame_size = None
        servo.coarse_min_pixels = 130
        component = handle((10.0, 100.0), clipped=True)
        with (patch('gui.wrist_servo.load_wrist_color', return_value=None),
              patch('vision.pickup.largest_orange_component', return_value=(component, 1))):
            detection = servo.observe_wrist_acquisition(0)
        self.assertIsNone(detection.component)
        self.assertIn('clipped', detection.status)

    def test_approach_xy_does_not_confirm_an_ambiguous_piece_type(self):
        servo = make_servo()
        origin = HoverPose((139, 0, 60), -75, -88.4)
        servo.approach = OverheadRun(Mock(), 'X', (1, 1), origin, Mock(), empirical=True,
                                    piece_count=2, same_kind_count=2)
        detection = WristAcquisition('stable handle, 1,000 px', handle((80, 90)), 'X')
        self.assertFalse(servo.finish_or_hold_for_wrist((1500,) * 5, detection))
        self.assertIn('selected cell cannot be identified', servo.approach.wrist_status)


    def test_neighboring_cell_handoff_reuses_the_original_teach(self):
        servo = make_servo()
        hover = HoverPose((81, -58, 60), -75, -88.4)
        outside = HoverPose((81, -17, 60), -75, -88.4)
        inside = HoverPose((81, -13, 60), -75, -88.4)
        source = Mock()
        servo.approach = OverheadRun(Mock(), 'X', (2, 1), outside, source)
        servo.reference = hover
        model = Mock()
        model.pwm_to_angles.return_value = (0.0,) * 5
        servo.pose = Mock(return_value=((1500,) * 5, model, outside))
        servo.remaining = 16
        servo.move_xy = Mock(return_value=(1501,) * 5)
        servo.camera_index = Mock(return_value=0)
        servo.taught_camera = 0
        target = handle((320, 290))
        servo.observe = Mock(return_value=target)
        servo.settled_step = Mock()
        observation = ApproachObservation((81, 0), (81, -17), 60)
        with (patch('vision.overhead_pickup.observe_overhead_piece', return_value=(Mock(), (81, 0))),
              patch('vision.overhead_pickup.observe_approach',
                    side_effect=(GripperTagUnavailable(), observation)) as observe_overhead):
            servo.approach_step()
            servo.move_xy.assert_not_called()
            servo.after.assert_called_once_with(APPROACH_SETTLE_MS, servo.approach_step)
            self.assertEqual(servo.remaining, 16)
            servo.approach_step()
            servo.move_xy.assert_called_once()
            self.assertEqual(observe_overhead.call_args.kwargs['expected_z'], 60.0)
            self.assertEqual(servo.approach.tag_retries, 0)
            servo.observe.assert_not_called()
            servo.settled_step.assert_not_called()
            servo.pose.return_value = (servo.expected, Mock(), inside)
            servo.approach_step()
        source.close.assert_called_once()
        servo.settled_step.assert_called_once_with(first_target=target)
        self.assertEqual(servo.reference, hover)
        self.assertEqual(servo.xy_reference, inside)
        self.assertIn('1 overhead move', servo.app.client.log.append.call_args.args[0])

    def test_overhead_stops_after_repeated_missing_gripper_tags(self):
        servo = make_servo()
        hover = HoverPose((81, -30, 60), -75, -88.4)
        source = Mock()
        tracker = Mock(gripper_tag=None)
        servo.approach = OverheadRun(tracker, 'X', (2, 1), hover, source, (81, 0))
        servo.reference = hover
        model = Mock()
        model.pwm_to_angles.return_value = (0.0,) * 5
        servo.pose = Mock(return_value=((1500,) * 5, model, hover))
        servo.remaining = 12
        servo.camera_index = Mock(return_value=0)
        servo.taught_camera = 0
        servo.move_xy = Mock()

        with patch('vision.overhead_pickup.observe_overhead_piece', return_value=(Mock(), None)):
            for _ in range(APPROACH_TAG_RETRIES + 1):
                servo.approach_step()

        servo.move_xy.assert_not_called()
        self.assertEqual(servo.after.call_count, APPROACH_TAG_RETRIES)
        self.assertEqual(servo.remaining, 0)
        source.close.assert_called_once()
        self.assertIn('Tag 4 could not be decoded after waiting', servo.message.set.call_args.args[0])

    def test_an_orange_at_old_cell_cannot_trigger_handoff_for_neighbor(self):
        servo = make_servo()
        old_hover = HoverPose((81, -58, 60), -75, -88.4)
        servo.approach = OverheadRun(Mock(), 'X', (2, 1), old_hover, Mock())
        servo.reference = old_hover
        model = Mock()
        model.pwm_to_angles.return_value = (0.0,) * 5
        servo.pose = Mock(return_value=((1500,) * 5, model, old_hover))
        servo.remaining = 16
        servo.camera_index = Mock(return_value=0)
        servo.taught_camera = 0
        servo.observe = Mock(return_value=handle((320, 290)))
        servo.move_xy = Mock(return_value=(1501,) * 5)
        observation = ApproachObservation((81, 0), (81, -58), 60)
        with (patch('vision.overhead_pickup.observe_overhead_piece', return_value=(Mock(), (81, 0))),
              patch('vision.overhead_pickup.observe_approach', return_value=observation)):
            servo.approach_step()
        servo.observe.assert_not_called()
        servo.move_xy.assert_called_once()
        self.assertIn('Overhead approach', servo.message.set.call_args.args[0])

    def test_wrist_correction_rotates_with_base_yaw_in_another_cell(self):
        servo = make_servo()
        # These grip points include a 10 mm lateral offset at 0° and 90° yaw.
        servo.reference = HoverPose((100, -10, 60), -75, -88.4)
        pose = HoverPose((10, 100, 60), -75, -88.4)
        servo.mapping = np.diag([0.1, 0.2])
        servo.pickup_centroid = (100, 100)
        servo.observe = Mock(return_value=handle((70, 100)))
        servo.camera_index = Mock(return_value=0)
        servo.taught_camera = 0
        model = Mock(lateral_mm=10.0)
        model.pwm_to_angles.return_value = (90.0, 0.0, 0.0, 0.0, 0.0)
        start = (1500,) * 5
        target = (1500, 1505, 1500, 1500, 1500)
        servo.pose = Mock(return_value=(start, model, pose))
        servo.xy_target = Mock(return_value=target)
        model.forward_pwm.side_effect = lambda pwm: HoverPose((10, 100.5 if pwm[1] > 1500 else 100, 60), -75, -88.4)
        servo.app.syncing = True
        servo.step_mm.return_value = 0.5

        servo.begin_xy(pose)
        servo.step()

        _, _, x, y, reference = servo.xy_target.call_args.args
        self.assertAlmostEqual(x, 10)
        self.assertAlmostEqual(y, 100.5)
        self.assertEqual(reference, pose)
        np.testing.assert_array_equal(servo.mapping, np.diag([0.1, 0.2]))
        servo.app.move_cartesian.assert_called_once_with(start, target, wrist=True)

    def test_overhead_guides_xy_with_occluded_piece_until_the_wrist_sees_it(self):
        servo = make_servo()
        hover = HoverPose((150.0, 0.0, 55.0), -90.0, 0.0)
        overhead = Mock()
        servo.approach = OverheadRun(Mock(), "X", (1, 1), hover, overhead)
        servo.reference = hover
        servo.remaining = 10
        model = Mock()
        model.pwm_to_angles.return_value = (0.0,) * 5
        servo.pose = Mock(return_value=((1500,) * 5, model, hover))
        servo.camera_index = Mock(return_value=1)
        servo.taught_camera = 1
        servo.observe = Mock(side_effect=OrangeTargetUnavailable('Waiting for the centroid'))
        servo.move_xy = Mock(side_effect=((1501,) * 5, (1502,) * 5))
        servo.settled_step = Mock()
        servo.app.client.log = []
        piece_xy = (150.0, 10.0)
        camera = Mock()
        observations = (
            ApproachObservation(piece_xy, (150.0, 0.0), 55.0),
            ApproachObservation(None, (150.0, 4.0), 55.0),
        )

        with (patch("vision.overhead_pickup.observe_overhead_piece",
                    side_effect=((camera, piece_xy), (camera, None))),
              patch("vision.overhead_pickup.observe_approach", side_effect=observations)):
            servo.approach_step()
            after_first_move = HoverPose((150.0, 4.0, 55.0), -90.0, 0.0)
            servo.pose.return_value = (servo.expected, model, after_first_move)
            servo.approach_step()

        self.assertEqual(servo.approach.target, piece_xy)
        self.assertEqual(servo.move_xy.call_count, 2)
        self.assertAlmostEqual(servo.move_xy.call_args.args[3], 7.6)
        servo.settled_step.assert_not_called()
        overhead.close.assert_not_called()
        self.assertIn('Overhead approach', servo.message.set.call_args.args[0])

        wrist_target = handle((120, 100), clipped=True)
        servo.observe.side_effect = None
        servo.observe.return_value = wrist_target
        after_second_move = HoverPose((150.0, 7.6, 55.0), -90.0, 0.0)
        servo.pose.return_value = (servo.expected, model, after_second_move)
        overhead.read.reset_mock()
        servo.approach_step()
        overhead.read.assert_not_called()
        overhead.close.assert_called_once()
        servo.settled_step.assert_called_once_with(first_target=wrist_target)
        self.assertIn('[Overhead] Saved X', servo.app.client.log[0])
        self.assertIn('2 overhead move(s)', servo.app.client.log[-1])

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
        self.assertEqual(camera.read.call_count, WRIST_SETTLE_DISCARD_FRAMES + PICKUP_SAMPLE_FRAMES)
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

    def test_align_xy_uses_the_taught_reference_at_each_settled_height(self):
        servo = make_servo()
        servo.height_select = Mock()
        servo.fields = [Mock(), Mock()]
        servo.step_entry = Mock()
        servo.offset_entry = Mock()
        servo.offset_entry.get.return_value = '125'
        servo.camera_index = Mock(return_value=1)
        servo.z_rim_radius = Mock(return_value=77.5)
        servo.xy_measurement = Mock()
        servo.samples = []
        hover = WristAlignment(HoverPose((78.2, -48.9, 60.0), -75, -88.4),
                               ((0.1, 0), (0, 0.1)), (334.4, 332.9))
        lower = WristAlignment(HoverPose((78.2, -48.9, 35.0), -75, -88.4),
                               ((0.08, 0), (0, 0.08)), (319.2, 377.1))
        profile = WristProfile(1, (334, 333), 77.5, (640, 480), alignment=hover)
        servo.app.cartesian.current_pose = lower.hover
        pwm = (1500,) * 5
        model = Mock()
        servo.pose = Mock(return_value=(pwm, model, lower.hover))
        servo.observe = Mock()
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'wrist_profile.json'
            save_wrist_profile(profile, path)
            with (patch('gui.wrist_servo.load_wrist_profile', side_effect=lambda: load_wrist_profile(path)),
                  patch('gui.wrist_servo.save_wrist_profile', side_effect=lambda saved: save_wrist_profile(saved, path))):
                servo.load()
                self.assertIsNone(servo.preview_reference()[0])
                servo.start()
                self.assertIn('Pose differs from Teach', servo.message.set.call_args.args[0])
                servo.observe.assert_not_called()
                servo.height_select.get.return_value = 'Lower'
                servo.select_height(None)
                self.assertIsNone(servo.mapping)
                servo.reference = lower.hover
                servo.pickup_centroid = lower.pickup_centroid
                servo.mapping = np.asarray(lower.mapping)
                servo.save()

                servo.height_select.get.return_value = 'Hover'
                servo.select_height(None)
                for mode, alignment in (('Hover', hover), ('Lower', lower), ('Hover', hover)):
                    with self.subTest(mode=mode):
                        servo.pose.return_value = (pwm, model, alignment.hover)
                        servo.app.cartesian.current_pose = alignment.hover
                        servo.observe.return_value = handle(alignment.pickup_centroid)

                        self.assertEqual(servo.preview_reference(), (alignment.pickup_centroid, ''))
                        servo.start()
                        for _ in range(5):
                            servo.settled_step()

                        self.assertEqual(servo.height_mode, mode)
                        self.assertEqual(servo.reference, alignment.hover)
                        np.testing.assert_array_equal(servo.mapping, alignment.mapping)
                        self.assertIn('XY alignment complete within 0.0 px', servo.message.set.call_args.args[0])
                servo.app.move_cartesian.assert_not_called()

            saved = load_wrist_profile(path)
            self.assertEqual(saved.alignment, hover)
            self.assertEqual(saved.lower_alignment, lower)

    def test_lower_alignment_checks_clearance_above_the_handle(self):
        servo = make_servo()
        servo.height_mode = 'Lower'
        servo.reference = HoverPose((78.2, -48.9, 20.0), -75.0, -88.4)
        with self.assertRaisesRegex(ValueError, 'Raise the open jaws above the handle'):
            servo.check_hover(servo.reference)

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

    def test_old_centroid_teach_is_not_loaded_under_the_compensated_model(self):
        servo = make_servo()
        servo.mapping = None
        hover = HoverPose((139.0, 0.0, 50.0), -75.0, -88.4)
        old_alignment = WristAlignment(hover, ((-0.1, 0.0), (0.0, -0.1)),
                                       (110.0, 120.0), kinematics_signature=None)
        profile = WristProfile(1, (110, 120), 20.0, (640, 480), alignment=old_alignment)

        servo.load_alignment(profile)

        self.assertIsNone(servo.mapping)
        self.assertIn('Teach again', servo.message.set.call_args.args[0])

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
        self.assertIn('Teach 1/3 recorded', servo.message.set.call_args.args[0])
        servo.app.client.log.append.assert_called_once_with('[Teach] Hover point 1/3 recorded.')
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
                                        preview_reference=lambda: ((90, 70), ''),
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
        preview.geometry_adjusted = True
        with patch('gui.wrist_preview.tk.PhotoImage'), patch('gui.wrist_preview.orange_rims', return_value=[]):
            for _ in range(3):
                preview.refresh()
            self.assertIn('within XY tolerance', preview.status.configure.call_args.kwargs['text'])
            self.assertIn('Rim unavailable', preview.rim_status.configure.call_args.kwargs['text'])
            self.assertIn('Valid frames 3/', preview.pixel_status.configure.call_args.kwargs['text'])
            preview.panel.z_rim_radius.side_effect = ValueError('Invalid Z radius')
            preview.refresh()
            self.assertIn('within XY tolerance', preview.status.configure.call_args.kwargs['text'])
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
        pose = HoverPose((180.0, 10.0, 50.0), -90.0, 0.0)
        servo.reference = pose
        servo.camera_index = Mock(return_value=1)
        servo.taught_camera = 1
        servo.pickup_centroid = (100, 100)
        # Moving the camera in +X moves the orange image toward -U.
        servo.mapping = np.diag([-0.5, -0.5])
        start = (1500,) * 5
        target = (1500, 1505, 1500, 1500, 1500)
        model = Mock()
        model.inverse_kinematics.return_value = [SimpleNamespace(pwm=target)]
        model.forward_pwm.return_value = SimpleNamespace(tcp=(180.5, 10.0, 50.0))
        servo.pose = Mock(return_value=(start, model, pose))
        servo.observe = Mock(return_value=handle((120.0, 100.0), clipped=True))
        servo.step_mm = Mock(return_value=2.0)
        servo.s1_direction = S1Direction.LEFT
        servo.begin_xy(servo.pose()[2])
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
        servo.after.assert_called_once_with(WRIST_XY_CONFIRM_MS, servo.settled_step)
        self.assertGreater(servo.remaining, 0)
        servo.message.set.assert_called_with('Checking that XY alignment holds.')
        servo.step()

        self.assertEqual(servo.remaining, 0)
        servo.app.move_cartesian.assert_called_once()
        servo.message.set.assert_called_with('XY alignment complete within 2.0 px.')

    def test_hover_align_extends_cumulative_and_local_limits_without_changing_lower(self):
        servo = make_servo()
        servo.step_mm.return_value = 2.0
        start = (1500,) * 5
        target = (1505,) * 5
        hover = HoverPose((139, 0, 60), -75, -88.4)
        model = Mock()
        model.inverse_kinematics.return_value = [SimpleNamespace(pwm=target)]
        servo.reference = hover
        servo.begin_xy(hover)
        self.assertEqual(servo.remaining - 1, 35)
        self.assertEqual(servo.travel_left, 60)
        self.assertEqual(servo.xy_target(start, model, 159, 0, servo.xy_reference), target)
        with self.assertRaisesRegex(ValueError, 'exceed the XY range'):
            servo.xy_target(start, model, 200, 0, servo.xy_reference)

        servo.height_mode = 'Lower'
        servo.reference = HoverPose((139, 0, 35), -75, -88.4)
        servo.begin_xy(servo.reference)
        self.assertEqual(servo.remaining - 1, 8)
        self.assertEqual(servo.travel_left, 15)
        with self.assertRaisesRegex(ValueError, 'exceed the XY range'):
            servo.xy_target(start, model, 159, 0, servo.xy_reference)

    def test_wrist_move_waits_only_after_sync_done_and_logs_the_new_sample(self):
        servo = make_servo()
        model = simulate_base(servo)
        servo.app.client.log = []
        start, _, pose = servo.pose()
        target = (1502, *start[1:])
        servo.begin_xy(pose)
        servo.capture = Mock()
        servo.capture.read.return_value = np.zeros((240, 320, 3), dtype=np.uint8)
        servo.frame_size = None
        servo.coarse_min_pixels = 200
        servo.xy_measurement = Mock()
        servo.backlash = Mock()
        before = handle((100, 118))
        after = handle((100, 114))
        with (patch('gui.wrist_servo.monotonic', side_effect=(10.0, 10.3, 11.6)),
              patch('gui.wrist_servo.load_wrist_color', return_value=None),
              patch('vision.pickup.largest_orange_component', return_value=(after, 1))):
            servo.spend_xy_travel(start, target, model, pose, before)
            servo.motion_event('moving')
            servo.after.assert_not_called()
            servo.capture.read.assert_not_called()
            servo.app.syncing = False
            servo.motion_event('done')
            servo.motion_event('done')
            servo.after.assert_called_once_with(1000, servo.settled_step)
            servo.capture.read.assert_not_called()
            servo.log_wrist_move_result(servo.observe(1))
        self.assertEqual(servo.capture.read.call_count, 8 + PICKUP_SAMPLE_FRAMES)
        log = '\n'.join(servo.app.client.log)
        self.assertIn('S1 backlash probe. Centroid before (100.0, 118.0) px', log)
        self.assertIn(f'PWM {start} -> {target} µs', log)
        self.assertIn('Centroid after (100.0, 114.0) px', log)
        self.assertIn('Error 18.0 -> 14.0 px (-4.0 px)', log)
        self.assertIn('Done to first sampled frame 1300 ms (8 frames discarded)', log)

    def test_reversal_probes_s1_until_vision_sees_movement_then_resumes(self):
        servo = make_servo()
        model = simulate_base(servo)
        servo.mapping = np.diag([0.3, 0.3])
        servo.s1_direction = S1Direction.LEFT
        servo.observe = Mock(return_value=handle((100, 115)))
        servo.begin_xy(servo.pose()[2])
        normal_steps = servo.remaining
        starting_travel = servo.travel_left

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
        self.assertLess(servo.travel_left, starting_travel)

        servo.observe.return_value = handle((100, 110))
        servo.step()
        self.assertEqual(servo.app.move_cartesian.call_count, 4)
        servo.after.assert_called_once_with(WRIST_XY_CONFIRM_MS, servo.settled_step)
        servo.step()
        self.assertEqual(servo.s1_direction, S1Direction.RIGHT)
        self.assertEqual(servo.backlash_steps, 4)
        self.assertEqual(servo.remaining, normal_steps - 1)
        self.assertIn('10.0 px', servo.message.set.call_args.args[0])

    def test_check_after_s1_probe_stops_if_the_centroid_keeps_moving(self):
        servo = make_servo()
        simulate_base(servo)
        servo.mapping = np.diag([0.3, 0.3])
        servo.observe = Mock(side_effect=[handle((100, pixel_y)) for pixel_y in (118.1, 114.9, 125.4)])
        servo.begin_xy(servo.pose()[2])

        for _ in range(3):
            servo.step()

        servo.app.move_cartesian.assert_called_once()
        servo.after.assert_called_once_with(WRIST_XY_CONFIRM_MS, servo.settled_step)
        self.assertEqual(servo.remaining, 0)
        self.assertEqual(servo.s1_direction, S1Direction.UNKNOWN)
        servo.message.set.assert_called_with('Orange center shifted 10.5 px while holding after the S1 probe.')

    def test_unconfirmed_backlash_stops_at_the_shared_travel_limit(self):
        servo = make_servo()
        simulate_base(servo)
        servo.mapping = np.diag([0.3, 0.3])
        servo.observe = Mock(return_value=handle((100, 115)))
        servo.begin_xy(servo.pose()[2])
        servo.travel_left = 0.8
        servo.step()
        servo.step()
        servo.app.syncing = False
        servo.step()

        self.assertEqual(servo.app.move_cartesian.call_count, 2)
        self.assertEqual(servo.remaining, 0)
        self.assertEqual(servo.s1_direction, S1Direction.UNKNOWN)
        self.assertIn('S1 movement unconfirmed', servo.message.set.call_args.args[0])

    def test_small_alignment_does_not_send_an_s1_probe_on_the_same_tick(self):
        servo = make_servo()
        simulate_base(servo)
        servo.app.client.log = []
        servo.mapping = np.diag([1 / 12, 1 / 12])
        servo.xy_target.side_effect = lambda start, *_: (start[0] - 1, *start[1:])
        servo.observe = Mock(side_effect=lambda camera, **_: handle((100, 104.5 + 12 * servo.pose()[2].tcp[1])))
        servo.begin_xy(servo.pose()[2])

        servo.step()
        servo.app.move_cartesian.assert_not_called()
        servo.step()
        servo.app.move_cartesian.assert_not_called()
        self.assertEqual(servo.remaining, 0)
        self.assertIn('XY precision limit reached', servo.message.set.call_args.args[0])

    def test_alignment_stops_if_the_handle_drifts_farther_away(self):
        servo = make_servo()
        simulate_base(servo)
        servo.mapping = np.diag([0.3, 0.3])
        servo.s1_direction = S1Direction.RIGHT
        servo.observe = Mock(side_effect=[handle((100, pixel_y)) for pixel_y in (108, 110, 112, 112)])
        servo.begin_xy(servo.pose()[2])

        for _ in range(3):
            servo.step()

        self.assertEqual(servo.app.move_cartesian.call_count, 2)
        servo.after.assert_called_once_with(WRIST_XY_CONFIRM_MS, servo.settled_step)
        servo.step()
        self.assertEqual(servo.app.move_cartesian.call_count, 2)
        self.assertEqual(servo.remaining, 0)
        servo.message.set.assert_called_with('XY error grew from 8.0 to 12.0 px. See Serial log for the last move.')

    def test_alignment_resumes_after_the_error_recovers_while_holding(self):
        servo = make_servo()
        simulate_base(servo)
        servo.mapping = np.diag([0.1, 0.1])
        servo.s1_direction = S1Direction.RIGHT
        servo.observe = Mock(side_effect=[handle((100, pixel_y)) for pixel_y in (135.9, 141.4, 136.0)])
        servo.begin_xy(servo.pose()[2])

        servo.step()
        servo.step()

        servo.app.move_cartesian.assert_called_once()
        servo.after.assert_called_once_with(WRIST_XY_CONFIRM_MS, servo.settled_step)
        servo.step()

        self.assertEqual(servo.app.move_cartesian.call_count, 2)
        self.assertGreater(servo.remaining, 0)
        self.assertAlmostEqual(servo.best_xy_error, 35.9)

    def test_alignment_rechecks_a_transient_unstable_reading_without_moving(self):
        servo = make_servo()
        simulate_base(servo)
        servo.mapping = np.diag([0.1, 0.1])
        servo.observe = Mock(side_effect=(OrangeTargetUnstable('Deviation 3.3 px.'),
                                          handle((100, 103.4)), handle((100, 103.7))))
        servo.begin_xy(servo.pose()[2])
        move_budget = servo.remaining

        servo.step()

        servo.after.assert_called_once_with(WRIST_SETTLE_MS, servo.step)
        self.assertEqual(servo.remaining, move_budget)
        servo.app.move_cartesian.assert_not_called()

        servo.step()
        self.assertEqual(servo.remaining, move_budget)
        servo.after.assert_called_with(WRIST_XY_CONFIRM_MS, servo.settled_step)
        servo.step()

        servo.app.move_cartesian.assert_not_called()
        self.assertEqual(servo.remaining, 0)
        servo.message.set.assert_called_with('XY alignment complete within 3.7 px.')

    def test_alignment_stops_if_in_tolerance_target_drifts_while_holding(self):
        servo = make_servo()
        simulate_base(servo)
        servo.observe = Mock(side_effect=(handle((100, 102.5)), handle((100, 120.2))))
        servo.begin_xy(servo.pose()[2])

        servo.step()
        servo.after.assert_called_once_with(WRIST_XY_CONFIRM_MS, servo.settled_step)
        servo.message.set.assert_called_with('Checking that XY alignment holds.')
        servo.step()

        servo.app.move_cartesian.assert_not_called()
        self.assertEqual(servo.remaining, 0)
        servo.message.set.assert_called_with('XY error drifted from 2.5 to 20.2 px while holding position.')

    def test_near_alignment_skips_correction_that_keeps_the_same_pwm_ticks(self):
        servo = make_servo()
        model = simulate_base(servo, reach_per_us=0.05)
        start = (1186, 1815, 1674, 2480, 1000)
        same_ticks = (1186, 1817, 1675, 2481, 1000)
        servo.reference = pose = model.forward_pwm(start)
        servo.pose.return_value = (start, model, pose)
        servo.xy_target.side_effect = None
        servo.xy_target.return_value = same_ticks
        angle = math.radians(model.pwm_to_angles(start)[0])
        servo.observe = Mock(return_value=handle((100 - 4.4 * math.cos(angle), 100 - 4.4 * math.sin(angle))))
        servo.mapping = np.diag([0.1, 0.1])
        servo.begin_xy(servo.pose()[2])

        servo.step()
        servo.step()

        servo.app.move_cartesian.assert_called_once()
        chosen = servo.app.move_cartesian.call_args.args[1]
        self.assertEqual(chosen[0], start[0])
        self.assertNotEqual(pwm_ticks(chosen), pwm_ticks(same_ticks))

    def test_fine_correction_rejects_the_large_nominal_move_and_chooses_a_smaller_tick(self):
        servo = make_servo()
        model = simulate_base(servo, reach_per_us=0.05)
        start = (1500,) * 5
        oversized = (1500, 1480, 1500, 1500, 1500)
        pose = model.forward_pwm(start)
        mapping = np.diag([0.292 / 6.2, 0.292 / 6.2])
        pixel_error = np.array((-6.2, 0.382))
        limit = math.hypot(*(pixel_error @ mapping))
        selected = servo.fine_xy_target(start, oversized, model, pose, pose, pixel_error, mapping, limit)

        self.assertIsNotNone(selected)
        self.assertEqual(pwm_ticks(selected)[1], pwm_ticks(start)[1] - 1)
        before = model.forward_pwm(tuple(tick / TICKS_PER_US for tick in pwm_ticks(start)))
        after = model.forward_pwm(tuple(tick / TICKS_PER_US for tick in pwm_ticks(selected)))
        motion = np.subtract(after.tcp[:2], before.tcp[:2])
        self.assertLessEqual(math.hypot(*motion), limit)
        self.assertLess(math.hypot(*(pixel_error - motion @ np.linalg.inv(mapping))), 1.2)

    def test_fine_alignment_searches_nearby_ticks_when_nominal_moves_fail(self):
        servo = make_servo()
        model = offline_kinematics()
        start = model.inverse_kinematics(139, 0, 35, -75, -88.4)[0].pwm
        pose = model.forward_pwm(start)
        servo.reference = pose
        servo.height_mode = 'Lower'
        servo.mapping = np.diag([0.06, 0.06])
        servo.pickup_centroid = (100.0, 100.0)
        yaw = math.radians(model.pwm_to_angles(start)[0])
        center = (100 + 6.2 * math.cos(yaw), 100 + 6.2 * math.sin(yaw))
        servo.pose = Mock(return_value=(start, model, pose))
        servo.observe = Mock(return_value=handle(center))
        servo.xy_target = Mock(side_effect=ValueError('Nominal IK rounds to the starting PWM.'))
        servo.camera_index = Mock(return_value=0)
        servo.taught_camera = 0
        servo.app.syncing = True
        servo.step_mm.return_value = 2.0

        servo.begin_xy(pose)
        servo.step()
        servo.step()

        servo.app.move_cartesian.assert_called_once()
        candidate = servo.app.move_cartesian.call_args.args[1]
        self.assertEqual((candidate[0], candidate[4]), (start[0], start[4]))
        before = model.forward_pwm(tuple(tick / TICKS_PER_US for tick in pwm_ticks(start)))
        after = model.forward_pwm(tuple(tick / TICKS_PER_US for tick in pwm_ticks(candidate)))
        delta = np.subtract(after.tcp[:2], before.tcp[:2])
        mapping = servo.mapping_at(pose.tcp[:2], model)
        pixel_error = np.subtract(servo.pickup_centroid, servo.observe.return_value.center)
        self.assertLess(math.hypot(*(pixel_error - np.linalg.solve(mapping.T, delta))), 6.2 - 1.5)
        self.assertLessEqual(math.hypot(*delta), 6.2 * 0.06)

    def test_near_alignment_stops_when_the_full_correction_keeps_the_same_ticks(self):
        servo = make_servo()
        model = simulate_base(servo)
        start = (1186, 1815, 1674, 2480, 1000)
        same_ticks = (1186, 1817, 1675, 2481, 1000)
        servo.reference = pose = model.forward_pwm(start)
        servo.pose.return_value = (start, model, pose)
        servo.xy_target.side_effect = None
        servo.xy_target.return_value = same_ticks
        servo.observe = Mock(return_value=handle((100, 104.4)))
        servo.mapping = np.diag([0.1, 0.1])
        servo.begin_xy(servo.pose()[2])

        servo.step()
        servo.step()

        servo.app.move_cartesian.assert_not_called()
        self.assertEqual(servo.remaining, 0)
        self.assertIn('XY precision limit reached', servo.message.set.call_args.args[0])

    def test_adaptive_settle_discards_the_drifting_centroid_before_accepting_three_series(self):
        servo = make_servo()
        simulate_base(servo)
        servo.begin_xy(servo.pose()[2])
        servo.step = Mock()
        servo.observe = Mock(side_effect=map(handle, ((338.8, 385.9), (339.6, 379.8),
                                                     (339.5, 379.7), (339.7, 379.9))))
        with patch('gui.wrist_servo.monotonic', return_value=10.0):
            for _ in range(3):
                servo.settled_step()
                servo.step.assert_not_called()
            servo.settled_step()
        self.assertEqual(servo.step.call_args.kwargs['first_target'].center, (339.6, 379.8))
        self.assertIsNone(servo.xy_settling)

    def test_adaptive_settle_times_out_without_a_correction_if_the_centroid_keeps_drifting(self):
        servo = make_servo()
        simulate_base(servo)
        servo.begin_xy(servo.pose()[2])
        servo.step = Mock()
        servo.observe = Mock(side_effect=map(handle, ((338, 386), (339, 383), (340, 379))))
        with patch('gui.wrist_servo.monotonic') as clock:
            clock.return_value = 10.0
            servo.schedule_settled_step(1000)
            for now in (11.0, 13.0, 15.0, 16.0):
                clock.return_value = now
                servo.settled_step()
        servo.step.assert_not_called()
        self.assertEqual(servo.observe.call_count, 3)
        servo.app.move_cartesian.assert_not_called()
        self.assertEqual(servo.remaining, 0)
        self.assertIn('did not settle within 6 s', servo.message.set.call_args.args[0])

    def test_alignment_rechecks_a_near_miss_before_commanding_a_move(self):
        servo = make_servo()
        simulate_base(servo)
        servo.app.client.log = []
        servo.observe = Mock(side_effect=(handle((100, 104.2)), handle((100, 111.2))))
        servo.begin_xy(servo.pose()[2])

        servo.step()
        servo.after.assert_called_once_with(WRIST_XY_CONFIRM_MS, servo.settled_step)
        servo.step()

        servo.app.move_cartesian.assert_not_called()
        self.assertEqual(servo.remaining, 0)
        servo.message.set.assert_called_with('XY error drifted from 4.2 to 11.2 px while holding position.')
        self.assertIn('Error 4.2 px at PWM (1500, 1500, 1500, 1500, 1500)', servo.app.client.log[0])
        self.assertIn('Error 11.2 px at PWM (1500, 1500, 1500, 1500, 1500)', servo.app.client.log[1])

    def test_alignment_stops_if_the_centroid_stays_unstable(self):
        servo = make_servo()
        simulate_base(servo)
        servo.observe = Mock(side_effect=OrangeTargetUnstable('Deviation 3.3 px.'))
        servo.begin_xy(servo.pose()[2])

        for _ in range(WRIST_XY_SETTLE_RETRIES + 1):
            servo.step()

        self.assertEqual(servo.after.call_count, WRIST_XY_SETTLE_RETRIES)
        servo.app.move_cartesian.assert_not_called()
        self.assertEqual(servo.remaining, 0)
        servo.message.set.assert_called_with('Deviation 3.3 px.')

    def test_alignment_can_move_in_reach_without_probing_a_tiny_base_correction(self):
        servo = make_servo()
        start = (1500,) * 5
        pose = HoverPose((140, 0, 60), -75, 0)
        servo.reference = pose
        servo.camera_index = Mock(return_value=1)
        servo.taught_camera = 1
        servo.pickup_centroid = (100, 100)
        servo.mapping = np.diag([0.1, 0.1])
        servo.observe = Mock(return_value=handle((80, 98)))
        model = Mock()
        model.pwm_to_angles.return_value = (0, 0, 0, 0, 0)
        model.inverse_kinematics.side_effect = (
            [SimpleNamespace(pwm=(1501, 1510, 1500, 1500, 1500))],
            [SimpleNamespace(pwm=(1500, 1510, 1500, 1500, 1500))],
        )
        model.forward_pwm.return_value = HoverPose((141, 0, 60), -75, 0)
        servo.pose = Mock(return_value=(start, model, pose))
        servo.app.syncing = True
        servo.begin_xy(servo.pose()[2])

        servo.step()

        servo.app.move_cartesian.assert_called_once_with(start, (1500, 1510, 1500, 1500, 1500), wrist=True)
        self.assertEqual(servo.backlash_steps, 0)

    def test_alignment_stops_if_a_full_handle_becomes_clipped(self):
        servo = make_servo()
        simulate_base(servo)
        servo.mapping = np.diag([0.3, 0.3])
        servo.s1_direction = S1Direction.RIGHT
        servo.observe = Mock(side_effect=(handle((100, 109)), handle((100, 108)), handle((100, 102), clipped=True)))
        servo.begin_xy(servo.pose()[2])

        for _ in range(3):
            servo.step()

        self.assertEqual(servo.app.move_cartesian.call_count, 2)
        self.assertEqual(servo.remaining, 0)
        servo.message.set.assert_called_with('The orange handle became partly hidden during XY alignment. Restore it to view.')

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
