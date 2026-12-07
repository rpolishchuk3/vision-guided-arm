"""Offline checks for the taught poses and serial completion gates."""

from collections import deque
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from gui.teach_replay import TeachReplay
from robot.gripper import GripperCalibration
from robot.pick_place import offline_kinematics
from robot.teach_replay import (
    CELL_POSES, POSE_NAMES, TRANSIT, Command, load_poses, replay_command, save_poses,
    transfer_commands, validate_commands,
)


GRIPPER = GripperCalibration(1100, 1400, 1600)
# Distinguishable test fixtures for the fake controller only.
POSES = {name: (1200 + i, 1300, 1400, 1500, 1100) for i, name in enumerate(POSE_NAMES)}


class TeachPlanTests(unittest.TestCase):
    def test_partial_file_round_trips_and_rejects_invalid_pulses(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'poses.json'
            self.assertEqual(load_poses(path), {})
            poses = {TRANSIT: POSES[TRANSIT]}
            save_poses(poses, path)
            self.assertEqual(load_poses(path), poses)
            save_poses({TRANSIT: (True, *POSES[TRANSIT][1:])}, path)
            with self.assertRaisesRegex(ValueError, 'Invalid taught PWM'):
                load_poses(path)

    def test_both_directions_use_exact_taught_and_calibrated_pulses(self):
        for source, destination in (('A', 'B'), ('B', 'A')):
            with self.subTest(source=source):
                hover, grasp = CELL_POSES[source]
                other_hover, other_grasp = CELL_POSES[destination]
                steps = transfer_commands(POSES, source, destination, GRIPPER)
                self.assertEqual([step.pwm for step in steps], [
                    POSES[TRANSIT], GRIPPER.release_us, POSES[hover], POSES[grasp],
                    GRIPPER.firm_us, GRIPPER.hold_us, POSES[hover], POSES[TRANSIT],
                    POSES[other_hover], POSES[other_grasp], GRIPPER.release_us, POSES[other_hover],
                    POSES[TRANSIT],
                ])
                self.assertEqual([step for step in steps if not step.confirm], [steps[5]])
                self.assertEqual([step.pwm for step in steps if step.transit], [
                    POSES[TRANSIT], POSES[hover], POSES[TRANSIT], POSES[other_hover], POSES[TRANSIT],
                ])

    def test_replaying_grasp_requires_the_matching_hover(self):
        hover, grasp = CELL_POSES['A']
        with self.assertRaisesRegex(ValueError, 'Replay Cell A Hover'):
            replay_command(POSES, grasp, POSES[TRANSIT])
        self.assertFalse(replay_command(POSES, grasp, POSES[hover]).transit)
        self.assertFalse(replay_command(POSES, hover, POSES[grasp]).transit)

    def test_validation_rejects_unsafe_intermediate_pose_with_safe_endpoints(self):
        model = offline_kinematics()
        roll = sum(model.angle_limits[4]) / 2
        start = model.angles_to_pwm((0, 0, -100, -100, roll))
        target = model.angles_to_pwm((0, 0, -20, 30, roll))
        model.check_table(model.forward_pwm(start))
        model.check_table(model.forward_pwm(target))
        with self.assertRaisesRegex(ValueError, 'TCP.*table clearance'):
            validate_commands(model, (*start, GRIPPER.release_us),
                              (Command('Taught path', target),), (500, 2500))


class TeachRunnerTests(unittest.TestCase):
    def setUp(self):
        self.runner = runner = TeachReplay.__new__(TeachReplay)
        runner.poses = POSES
        runner.gripper = GRIPPER
        runner.total = 10
        runner.run_id = 'offline-test'
        runner.run_started = 0
        runner.transfer_started = None
        runner.direction = ('A', 'B')
        runner.commands = deque(transfer_commands(POSES, *runner.direction, GRIPPER))
        runner.command = None
        runner.phase = None
        runner.timer = None
        runner.stop_acks = 0
        runner.completed = runner.picks = runner.placements = runner.successes = 0
        runner.expected = (*POSES[TRANSIT], GRIPPER.release_us)
        runner.detail = Mock()
        runner.pick = Mock()
        runner.place = Mock()
        runner.refresh = Mock()
        runner.stepwise = Mock()
        runner.stepwise.get.return_value = True
        runner.set_timer = Mock()
        runner.log = Mock()
        self.client = Mock()
        runner.app = SimpleNamespace(
            client=self.client, ready=True, wrist=Mock(), sync_slider_targets=Mock(),
            rows={i: dict(pulse=pulse, job=None, busy=False, awaiting=False)
                  for i, pulse in enumerate(runner.expected, 1)},
        )

    def complete_command(self):
        runner = self.runner
        command = runner.command
        if runner.phase == 'confirm':
            runner.send_command()
        if isinstance(command.pwm, tuple):
            runner.motion_event(dict(type='sync', stage='moving', motors=[]))
            for i, pulse in enumerate(command.pwm, 1):
                runner.app.rows[i]['pulse'] = pulse
            runner.motion_event(dict(type='sync', stage='done', motors=[]))
        else:
            runner.app.rows[6]['pulse'] = command.pwm
            runner.motion_event(dict(type='state', motor=6, busy=False, pulse=command.pwm))
        self.assertEqual(runner.phase, 'settling')
        runner.set_timer.call_args.args[1]()

    def test_step_confirmation_waits_for_sync_and_gripper_completion(self):
        runner = self.runner
        runner.advance()
        self.client.move_group.assert_not_called()
        self.complete_command()
        self.assertEqual(runner.phase, 'confirm')
        self.client.move.assert_not_called()

        runner.send_command()
        runner.motion_event(dict(type='state', motor=6, busy=True, pulse=GRIPPER.release_us))
        self.assertEqual(runner.phase, 'moving')
        self.assertEqual(self.client.move_group.call_count, 1)
        runner.motion_event(dict(type='state', motor=6, busy=False, pulse=GRIPPER.release_us))
        self.assertEqual(runner.phase, 'settling')
        runner.set_timer.call_args.args[1]()
        self.assertEqual(runner.phase, 'confirm')
        self.assertEqual(self.client.move_group.call_count, 1)

    def test_batch_waits_for_manual_results_and_alternates_ten_transfers(self):
        runner = self.runner
        runner.stepwise.get.return_value = False
        runner.advance()
        for transfer in range(1, 11):
            direction = ('A', 'B') if transfer % 2 else ('B', 'A')
            self.assertEqual(runner.direction, direction)
            for index in range(13):
                self.complete_command()
            self.assertEqual(runner.phase, 'outcome')
            self.assertEqual(runner.completed, transfer)
            self.assertEqual(runner.successes, transfer - 1)
            runner.pick.get.return_value = 'Pending'
            runner.place.get.return_value = 'Yes'
            runner.record_result()
            self.assertEqual(runner.phase, 'outcome')
            runner.pick.get.return_value = 'Yes'
            runner.record_result()
        self.assertFalse(runner.active)
        self.assertEqual((runner.picks, runner.placements, runner.successes), (10, 10, 10))

    def test_stop_waits_for_ack_and_never_advances_after_late_done(self):
        runner = self.runner
        runner.advance()
        runner.send_command()
        runner.stop('Stopped by operator.')
        self.client.hold.assert_called_once()
        self.client.request_pose.assert_called_once()
        runner.motion_event(dict(type='sync', stage='done', motors=[]))
        self.assertTrue(runner.active)
        current = {i: row['pulse'] for i, row in runner.app.rows.items()}
        runner.motion_event(dict(type='pose', current=current))
        self.assertFalse(runner.active)
        self.assertEqual(self.client.move_group.call_count, 1)
        self.client.move.assert_not_called()

    def test_batch_ends_after_operator_reports_failed_placement(self):
        runner = self.runner
        runner.stepwise.get.return_value = False
        runner.advance()
        for index in range(13):
            self.complete_command()
        runner.pick.get.return_value = 'Yes'
        runner.place.get.return_value = 'No'
        command_count = len(self.client.mock_calls)
        runner.record_result()
        self.assertFalse(runner.active)
        self.assertEqual(len(self.client.mock_calls), command_count)
        self.assertEqual((runner.completed, runner.picks, runner.placements, runner.successes), (1, 1, 0, 0))

    def test_dry_run_with_disconnected_arm_sends_no_commands(self):
        runner = self.runner
        runner.app.ready = False
        runner.require_idle = Mock()
        with patch('gui.teach_replay.validate_commands') as validate:
            runner.dry_run()
        self.assertEqual(validate.call_count, 2)
        self.assertEqual(self.client.mock_calls, [])
