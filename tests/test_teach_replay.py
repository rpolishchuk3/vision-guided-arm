"""Offline checks for the taught poses and serial completion gates."""

from collections import deque
from itertools import permutations
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from gui.teach_replay import TeachReplay
from robot.gripper import GripperCalibration
from robot.pick_place import offline_kinematics
from robot.teach_replay import (
    BOARD_POSE_NAMES, CELLS, CELL_POSES, DEFAULT_ROUTE, FEEDING, FEED_POSES, LEGACY_POSE_NAMES,
    OBSERVATION, POSE_NAMES, TRANSIT, Command, feeding_commands, game_commands, load_poses, observation_commands,
    replay_command, save_poses, taught_cells, transfer_commands, validate_commands, validate_feeding_routes,
    validate_game_routes, validate_taught_routes,
)


GRIPPER = GripperCalibration(1100, 1400, 1600)
# Distinguishable test fixtures for the fake controller only.
POSES = {name: (1200 + i, 1300, 1400, 1500, 1100) for i, name in enumerate(POSE_NAMES)}
TEST_ROUTE = ((2, 2), (0, 1))


class TeachPlanTests(unittest.TestCase):
    def test_partial_file_round_trips_and_rejects_invalid_pulses(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'poses.json'
            self.assertEqual(load_poses(path), {})
            poses = {TRANSIT: POSES[TRANSIT]}
            save_poses(poses, path)
            self.assertEqual(load_poses(path), poses)
            invalid = {TRANSIT: (True, *POSES[TRANSIT][1:])}
            with self.assertRaisesRegex(ValueError, 'Invalid taught PWM'):
                save_poses(invalid, path)
            self.assertEqual(load_poses(path), poses)
            path.write_text(json.dumps({'version': 2, 'poses': invalid}), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Invalid taught PWM'):
                load_poses(path)

    def test_migrates_legacy_poses_once_with_a_byte_exact_backup(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'poses.json'
            expected = {name: POSES[name] for name in LEGACY_POSE_NAMES.values()}
            original = json.dumps({'version': 1, 'poses': {old: expected[new]
                                  for old, new in LEGACY_POSE_NAMES.items()}}, indent=2).encode()
            path.write_bytes(original)
            self.assertEqual(load_poses(path), expected)
            backup = path.with_name('poses.json.v1.bak')
            self.assertEqual(backup.read_bytes(), original)
            self.assertEqual(json.loads(path.read_bytes())['version'], 4)
            self.assertEqual(taught_cells(load_poses(path)), DEFAULT_ROUTE)
            self.assertEqual(load_poses(path), expected)
            self.assertEqual(backup.read_bytes(), original)

    def test_migration_does_not_replace_a_different_existing_backup(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'poses.json'
            original = json.dumps({'version': 1, 'poses': {'Safe Transit': POSES[TRANSIT]}}).encode()
            path.write_bytes(original)
            backup = path.with_name('poses.json.v1.bak')
            backup.write_bytes(b'existing backup')
            with self.assertRaisesRegex(ValueError, 'differs from its existing backup'):
                load_poses(path)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(backup.read_bytes(), b'existing backup')

    def test_migration_of_version_two_preserves_all_cells_and_transit(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'poses.json'
            expected = {name: POSES[name] for name in BOARD_POSE_NAMES}
            original = json.dumps({'version': 2, 'poses': expected}).encode()
            path.write_bytes(original)
            self.assertEqual(load_poses(path), expected)
            self.assertEqual(path.with_name('poses.json.v2.bak').read_bytes(), original)
            self.assertTrue(all(name not in load_poses(path) for name in FEED_POSES))

    def test_migration_preserves_all_twenty_one_poses_before_teaching_observation(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'poses.json'
            existing = {name: pwm for name, pwm in POSES.items() if name != OBSERVATION}
            original = json.dumps({'version': 3, 'poses': existing}).encode()
            path.write_bytes(original)
            self.assertEqual(load_poses(path), existing)
            save_poses({**existing, OBSERVATION: POSES[OBSERVATION]}, path)
            self.assertEqual(load_poses(path), POSES)
            self.assertEqual(path.with_name('poses.json.v3.bak').read_bytes(), original)

    def test_saves_all_twenty_two_positions(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'poses.json'
            self.assertEqual(len(POSES), 22)
            save_poses(POSES, path)
            self.assertEqual(load_poses(path), POSES)
            self.assertEqual(taught_cells(load_poses(path)), CELLS)

    def test_game_routes_wrap_existing_commands_and_validate_both_observation_paths(self):
        with patch('robot.teach_replay.check_transit') as check:
            model = Mock()
            start = (*POSES[CELL_POSES[TEST_ROUTE[0]][0]], GRIPPER.release_us)
            initial = observation_commands(POSES, start[:-1])
            self.assertEqual([command.label for command in initial], [TRANSIT, OBSERVATION])
            self.assertTrue(all(command.transit for command in initial))
            self.assertEqual(validate_commands(model, start, initial, (400, 2600))[:-1], POSES[OBSERVATION])

            def reject_return(_model, _start, _target, label):
                if label == OBSERVATION:
                    raise ValueError('observation return rejected')

            check.side_effect = reject_return
            results = validate_game_routes(model, POSES, GRIPPER, (400, 2600))
            self.assertEqual(set(results), {(OBSERVATION, cell) for cell in CELLS})
            self.assertEqual(set(results.values()), {'observation return rejected'})
            check.assert_any_call(model, POSES[OBSERVATION], POSES[TRANSIT], TRANSIT)
            check.assert_any_call(model, POSES[TRANSIT], POSES[OBSERVATION], OBSERVATION)
        for cell in CELLS:
            route = game_commands(POSES, cell, GRIPPER)
            self.assertEqual(route[:-1], feeding_commands(POSES, cell, GRIPPER))
            self.assertEqual(route[-1].pwm, POSES[OBSERVATION])
            self.assertGreater(route[-1].settle_s, 0)

    def test_game_validation_requires_every_position(self):
        for name in POSE_NAMES:
            missing = {key: value for key, value in POSES.items() if key != name}
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'Teach these poses first'):
                validate_game_routes(Mock(), missing, GRIPPER, (400, 2600))

    def test_all_directions_use_exact_taught_and_calibrated_pulses(self):
        for source, destination in permutations(CELLS, 2):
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

    def test_transfer_requires_distinct_taught_cells_and_safe_transit(self):
        source, target = TEST_ROUTE
        with self.assertRaisesRegex(ValueError, 'different cells'):
            transfer_commands(POSES, source, source, GRIPPER)
        for missing in (*CELL_POSES[source], *CELL_POSES[target], TRANSIT):
            with self.subTest(missing=missing):
                partial = {name: value for name, value in POSES.items() if name != missing}
                with self.assertRaisesRegex(ValueError, 'Teach these poses') as error:
                    transfer_commands(partial, source, target, GRIPPER)
                self.assertIn(missing, str(error.exception))

    def test_feeding_uses_shared_transfer_sequence_for_each_destination(self):
        for cell in CELLS:
            commands = feeding_commands(POSES, cell, GRIPPER)
            hover, grasp = CELL_POSES[cell]
            self.assertEqual([c.pwm for c in commands], [
                POSES[TRANSIT], GRIPPER.release_us, POSES[FEED_POSES[0]], POSES[FEED_POSES[1]],
                GRIPPER.firm_us, GRIPPER.hold_us, POSES[FEED_POSES[0]], POSES[TRANSIT],
                POSES[hover], POSES[grasp], GRIPPER.release_us, POSES[hover], POSES[TRANSIT],
            ])
        missing = {name: pwm for name, pwm in POSES.items() if name != FEED_POSES[1]}
        with self.assertRaisesRegex(ValueError, 'Feeding Grasp'):
            feeding_commands(missing, CELLS[0], GRIPPER)

    def test_validates_all_seventy_two_routes_and_reports_rejected_paths(self):
        # Bench poses repeated as test data to exercise the real clearance checks across all routes.
        hover = (1613, 1494, 1555, 2297, 1104)
        grasp = (1575, 1252, 1460, 2306, 1104)
        poses = dict.fromkeys((names[0] for names in CELL_POSES.values()), hover)
        poses.update(dict.fromkeys((names[1] for names in CELL_POSES.values()), grasp))
        poses[TRANSIT] = (1537, 1513, 1498, 2242, 857)
        model = offline_kinematics()
        results = validate_taught_routes(model, poses, GRIPPER, (400, 2600))
        self.assertEqual(results, dict.fromkeys(permutations(CELLS, 2)))
        blocked = (2, 2)
        poses[CELL_POSES[blocked][0]] = grasp
        results = validate_taught_routes(model, poses, GRIPPER, (400, 2600))
        self.assertEqual(len(results), 72)
        self.assertEqual(sum(error is not None for error in results.values()), 16)
        self.assertIn('minimum', results[((0, 0), blocked)])
        self.assertIsNone(results[((0, 0), (0, 1))])

        poses.update(zip(FEED_POSES, (hover, grasp)))
        feeding = validate_feeding_routes(model, poses, GRIPPER, (400, 2600))
        self.assertEqual(len(feeding), 9)
        self.assertIn('minimum', feeding[(FEEDING, blocked)])
        self.assertTrue(all(error is None for route, error in feeding.items() if route[1] != blocked))

    def test_replaying_grasp_requires_the_matching_hover(self):
        hover, grasp = CELL_POSES[TEST_ROUTE[0]]
        with self.assertRaisesRegex(ValueError, 'Replay Cell .* Hover'):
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
        runner.direction = TEST_ROUTE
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
            manual_motion_locked=False, await_pose=False, sync_supported=True,
            rows={i: dict(pulse=pulse, job=None, busy=False, awaiting=False)
                  for i, pulse in enumerate(runner.expected, 1)},
        )
        runner.app.wrist.remaining = 0
        runner.app.wrist.wrist_jog = runner.app.wrist.pending = None
        runner.pick_cell = Mock()
        runner.place_cell = Mock()
        runner.pick_cell.get.return_value = CELLS.index(TEST_ROUTE[0])
        runner.place_cell.get.return_value = CELLS.index(TEST_ROUTE[1])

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
            direction = TEST_ROUTE if transfer % 2 else TEST_ROUTE[::-1]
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
        results = [call.kwargs for call in runner.log.call_args_list if call.args == ('physical_result',)]
        self.assertEqual(len(results), 10)
        self.assertEqual(results[1], dict(direction=TEST_ROUTE[::-1], transfer=2, picked=True, placed=True))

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
        validate.assert_called_once()
        self.assertEqual(validate.call_args.args[2][2].pwm, POSES[CELL_POSES[TEST_ROUTE[0]][0]])
        self.assertEqual(self.client.mock_calls, [])

    def test_offline_report_lists_passed_and_rejected_routes_without_movement(self):
        runner = self.runner
        runner.run_id = None
        runner.show_route_results = Mock()
        results = {TEST_ROUTE: None, TEST_ROUTE[::-1]: 'Safe Transit: insufficient clearance.'}
        with patch('gui.teach_replay.validate_taught_routes', return_value=results):
            runner.validate_all()
        summary, lines = runner.show_route_results.call_args.args
        self.assertIn('1/2', summary)
        self.assertIn('Passed', lines[0])
        self.assertIn('Rejected — Safe Transit: insufficient clearance.', lines[1])
        self.assertEqual(self.client.mock_calls, [])

    def test_selecting_cells_performs_no_movement(self):
        runner = self.runner
        for source, destination in permutations(range(len(CELLS)), 2):
            runner.pick_cell.get.return_value = source
            runner.place_cell.get.return_value = destination
            self.assertEqual(runner.selected_route(), (CELLS[source], CELLS[destination]))
        self.assertEqual(self.client.mock_calls, [])

    def test_start_rejects_unknown_pwm_and_an_active_transfer(self):
        runner = self.runner
        runner.start(direction=TEST_ROUTE)
        self.assertIn('Wait for the current robot operation', runner.detail.set.call_args.args[0])
        runner.run_id = None
        runner.app.rows[1]['pulse'] = None
        runner.start(direction=TEST_ROUTE)
        self.assertIn('Enable the required joints', runner.detail.set.call_args.args[0])
        self.assertEqual(self.client.mock_calls, [])

    def test_disconnection_cancels_the_remaining_transfer(self):
        runner = self.runner
        runner.advance()
        runner.send_command()
        runner.transport_lost('Controller disconnected.')
        self.assertFalse(runner.active)
        self.assertEqual(len(runner.commands), 0)
        self.assertEqual(self.client.move_group.call_count, 1)
        self.client.move.assert_not_called()
        self.assertEqual(runner.log.call_args.args, ('interrupted',))

    def test_run_log_records_coordinates_and_manual_results(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / 'runs.jsonl'
            with patch('gui.teach_replay.LOG_PATH', path):
                TeachReplay.log(self.runner, 'physical_result', direction=TEST_ROUTE, picked=True, placed=False)
            record = json.loads(path.read_bytes())
        self.assertEqual(record['source_cell'], list(TEST_ROUTE[0]))
        self.assertEqual(record['target_cell'], list(TEST_ROUTE[1]))
        self.assertTrue(record['picked'])
        self.assertFalse(record['placed'])

    def test_feeding_launch_uses_existing_executor_and_records_only_one_transfer(self):
        runner = self.runner
        runner.run_id = None
        runner.batch = Mock()
        runner.batch.get.return_value = True
        runner.game_controls = Mock(pending=True, playing=False)
        runner.model_and_limits = Mock(return_value=(Mock(), (400, 2600)))
        cell = (2, 2)
        with patch('gui.teach_replay.gripper_calibration', return_value=GRIPPER), \
                patch('gui.teach_replay.validate_commands') as validate:
            self.assertTrue(runner.start(feeding=cell))
        runner.game_controls.check_launch.assert_called_once_with(cell)
        runner.game_controls.started.assert_called_once()
        self.assertEqual(validate.call_args.args[2], feeding_commands(POSES, cell, GRIPPER))
        for _ in range(13):
            self.complete_command()
        runner.game_controls.verify.assert_called_once()
        self.assertEqual(runner.phase, 'outcome')
        runner.pick.get.return_value = runner.place.get.return_value = 'Yes'
        runner.record_result()
        runner.game_controls.record.assert_called_once_with(True, True)
        self.assertFalse(runner.active)
        self.assertEqual(runner.completed, 1)

    def test_game_transfer_verifies_only_after_return_sync_and_settle(self):
        runner = self.runner
        runner.run_id = None
        runner.game_controls = Mock(pending=True, playing=True)
        runner.model_and_limits = Mock(return_value=(Mock(), (400, 2600)))
        cell = (2, 2)
        with patch('gui.teach_replay.gripper_calibration', return_value=GRIPPER), \
                patch('gui.teach_replay.validate_commands') as validate:
            self.assertTrue(runner.start(feeding=cell))
        self.assertEqual(validate.call_args.args[2], game_commands(POSES, cell, GRIPPER))
        for _ in range(13):
            self.complete_command()
        self.assertEqual(runner.command.label, OBSERVATION)
        self.assertEqual(runner.phase, 'moving')
        runner.game_controls.verify.assert_not_called()
        self.complete_command()
        runner.game_controls.verify.assert_called_once()
        runner.record_result()
        runner.game_controls.record.assert_not_called()
        runner.verified_game_placement()
        self.assertFalse(runner.active)

    def test_stop_and_disconnect_during_game_return_never_verify_or_send_more(self):
        runner = self.runner
        for lost in (False, True):
            with self.subTest(disconnected=lost):
                runner.run_id = 'return'
                runner.game_transfer = True
                runner.direction = FEEDING, (2, 2)
                runner.game_controls = Mock(pending=False, playing=True)
                runner.command = observation_commands(POSES, POSES[TRANSIT])[-1]
                runner.phase = 'moving'
                self.client.reset_mock()
                if lost:
                    runner.transport_lost('Disconnected.')
                else:
                    runner.stop('Stopped.')
                    self.client.hold.assert_called_once()
                    runner.motion_event(dict(type='pose', current={i: row['pulse']
                                                                  for i, row in runner.app.rows.items()}))
                if runner.active:
                    runner.motion_event(dict(type='sync', stage='done', motors=[]))
                self.assertFalse(runner.active)
                runner.game_controls.abort.assert_called_once()
                runner.game_controls.verify.assert_not_called()
                self.client.move_group.assert_not_called()
