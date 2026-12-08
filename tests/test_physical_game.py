import time
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from gui.physical_game import PhysicalGame
from robot.physical_game import (
    EMPTY_BOARD, LINES, FeedingSupply, Phase, PlacementStatus, TicTacToe, outcome, winning_line, with_move,
)
from robot.teach_replay import CELLS, FEED_POSES, OBSERVATION, POSE_NAMES
from vision.feeding import (
    STABLE_FRAMES, FeedingROI, Observation, OverheadFeed, StableFrames, classify_feeding, load_roi, save_roi, thumbnail,
)
from vision.pickup import colored_pieces


class FeedingVisionTests(unittest.TestCase):
    def test_feeding_can_be_classified_when_a_board_tag_is_occluded(self):
        frame = np.full((120, 180, 3), 200, np.uint8)
        polygon = np.float32(((100, 10), (170, 10), (170, 100), (100, 100)))
        roi = FeedingROI.from_empty_frame(300, frame, (5, 10, 85, 100), polygon)
        cv2.line(frame, (30, 40), (64, 74), (0, 0, 255), 10)
        cv2.line(frame, (30, 74), (64, 40), (0, 0, 255), 10)
        cv2.circle(frame, (47, 57), 9, (0, 140, 255), -1)
        stream = OverheadFeed.__new__(OverheadFeed)
        stream.roi, stream.camera = roi, 300
        stream.done = Mock()
        stream.done.is_set.side_effect = [False, True]
        stream.publish = Mock()
        with patch('vision.feeding.BoardTracker'), patch('vision.feeding.load_layout'), \
                patch('vision.feeding.board_polygon', return_value=None), \
                patch('vision.feeding.FrameSource', return_value=Mock(read=Mock(return_value=frame))):
            stream.capture()
        view = stream.publish.call_args.args[0]
        self.assertIsNone(view.board)
        self.assertEqual(view.feeding, 'Piece detected')

    def test_feeding_uses_full_frame_color_when_analysis_disk_crosses_roi(self):
        image = np.full((150, 150, 3), 70, np.uint8)
        bounds = np.s_[34:104, 40:111]
        empty = thumbnail(image[bounds])
        cv2.line(image, (60, 44), (92, 76), (0, 0, 255), 10)
        cv2.line(image, (60, 76), (92, 44), (0, 0, 255), 10)
        cv2.circle(image, (76, 60), 11, (0, 140, 255), -1)
        crop = image[bounds]
        self.assertEqual(colored_pieces(crop), [])
        self.assertEqual(classify_feeding(crop, thumbnail(crop), empty, None,
                                          pieces=colored_pieces(image)), 'Piece detected')

    def test_empty_x_o_motion_and_hand_at_boundary(self):
        empty = np.full((180, 180, 3), 70, np.uint8)
        reference = thumbnail(empty)
        cross = empty.copy()
        for start, end in (((62, 62), (118, 118)), ((118, 62), (62, 118))):
            cv2.line(cross, start, end, (0, 0, 255), 16)
        cv2.circle(cross, (90, 90), 11, (0, 140, 255), -1)
        other = empty.copy()
        cv2.circle(other, (90, 90), 30, (255, 0, 0), 12)
        cv2.circle(other, (90, 90), 11, (0, 140, 255), -1)
        hand = cross.copy()
        cv2.rectangle(hand, (0, 0), (45, 79), (110, 144, 200), -1)
        shaded_cross = cross.copy()
        shaded_cross[:, :36] = (35, 35, 35)
        shaded_empty = empty.copy()
        shaded_empty[:, :36] = (35, 35, 35)
        self.assertEqual(classify_feeding(empty, reference, reference, None), 'Empty')
        self.assertEqual(classify_feeding(cross, thumbnail(cross), reference, None), 'Piece detected')
        self.assertIsNone(classify_feeding(other, thumbnail(other), reference, None))
        self.assertIsNone(classify_feeding(hand, thumbnail(hand), reference, None))
        self.assertIsNone(classify_feeding(cross, thumbnail(cross), reference, reference))
        self.assertEqual(classify_feeding(shaded_cross, thumbnail(shaded_cross), reference, None), 'Piece detected')
        self.assertIsNone(classify_feeding(shaded_empty, thumbnail(shaded_empty), reference, None))

    def test_roi_persists_and_stable_frames_reset_on_unknown(self):
        image = np.zeros((120, 120, 3), np.uint8)
        polygon = np.float32(((0, 0), (50, 0), (50, 50), (0, 50)))
        with self.assertRaisesRegex(ValueError, 'outside the board'):
            FeedingROI.from_empty_frame(300, image, (10, 10, 60, 60), polygon)
        roi = FeedingROI.from_empty_frame(300, image, (65, 65, 45, 45), polygon)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / 'roi.json'
            save_roi(roi, path)
            saved = load_roi(path)
        self.assertEqual((saved.camera, saved.bounds), (300, (65, 65, 45, 45)))
        np.testing.assert_array_equal(roi.empty, saved.empty)
        frames = StableFrames()
        for _ in range(3):
            self.assertIsNone(frames.add('Piece detected'))
        self.assertEqual(frames.add('Piece detected'), 'Piece detected')
        self.assertIsNone(frames.add(None))
        self.assertIsNone(frames.add('Piece detected'))

    def test_latch_requires_a_new_empty_observation_after_consumption(self):
        supply = FeedingSupply()
        stamp = time.monotonic()
        supply.consume()
        supply.observe('Piece detected', time.monotonic() + 1)
        supply.observe('Empty', stamp)
        self.assertFalse(supply.available)
        supply.observe('Empty', time.monotonic() + 1)
        self.assertTrue(supply.available)


class RulesTests(unittest.TestCase):
    def test_alternation_and_terminal_game(self):
        game = TicTacToe()
        self.assertEqual(game.choose_x(), (1, 1))
        for robot, human in (((1, 1), 0), ((0, 2), 8)):
            game.verify_x(robot, game.expected_x(robot))
            with self.assertRaisesRegex(ValueError, 'not the robot'):
                game.expected_x((1, 2))
            self.assertFalse(game.observe_o(game.board))
            self.assertTrue(game.observe_o(with_move(game.board, human, 'O')))
        game.verify_x((2, 0), game.expected_x((2, 0)))
        self.assertEqual(game.result, 'X')
        self.assertFalse(game.observe_o(with_move(game.board, 7, 'O')))
        self.assertEqual(outcome(tuple('XOXOXOOXX')), 'X')
        self.assertEqual(outcome(tuple('XOXXXOOXO')), 'Draw')
        with self.assertRaises(ValueError):
            game.choose_x()

    def test_forced_win_block_and_defense_against_fork(self):
        def board(text):
            return tuple('' if char == '.' else char for char in text)

        self.assertEqual(TicTacToe(board('XX.OO....')).choose_x(), (0, 2))
        self.assertEqual(TicTacToe(board('OO..X....')).choose_x(), (0, 2))
        self.assertIn(TicTacToe(board('O...X...O')).choose_x(), ((0, 1), (1, 0), (1, 2), (2, 1)))

    def test_optimal_x_completes_games_against_every_legal_o(self):
        def play(game):
            if game.result is not None:
                return {game.result}
            cell = game.choose_x()
            game.verify_x(cell, game.expected_x(cell))
            if game.result is not None:
                return {game.result}
            results = set()
            for i, mark in enumerate(game.board):
                if not mark:
                    response = TicTacToe(game.board, 'O')
                    response.observe_o(with_move(game.board, i, 'O'))
                    results.update(play(response))
            return results

        self.assertEqual(play(TicTacToe()), {'X', 'Draw'})
        for line in LINES:
            self.assertEqual(winning_line(tuple('O' if i in line else '' for i in range(9))), line)


class PlacementTests(unittest.TestCase):
    def setUp(self):
        ui = self.ui = PhysicalGame.__new__(PhysicalGame)
        ui.runner = SimpleNamespace(active=False, app=SimpleNamespace(ready=True, sync_supported=True),
                                    require_idle=Mock(), settled_pose=Mock(), detail=Mock(), log=Mock(),
                                    start=Mock(return_value=True), stop=Mock(), phase=None,
                                    model_and_limits=Mock(return_value=(Mock(), (400, 2600))),
                                    verified_game_placement=Mock(),
                                    poses={name: (1500,) * 5 for name in POSE_NAMES})
        self.arm = ui.runner.poses[OBSERVATION]
        ui.runner.settled_pose.side_effect = lambda motors=None: self.arm if motors else (*self.arm, 1400)
        ui.refresh = Mock()
        ui.manual = Mock()
        ui.manual.get.return_value = False
        ui.status = PlacementStatus()
        ui.game = None
        ui.game_error = ui.authorized = ui.manual_piece = ui.request_manual = False
        ui.manual_board = ui.board = EMPTY_BOARD
        ui.feeding = 'Empty'
        ui.supply = FeedingSupply()
        ui.stream = Mock(camera=300)
        self.frame = np.zeros((120, 200, 3), np.uint8)
        self.polygon = np.float32(((10, 10), (90, 10), (90, 100), (10, 100)))
        ui.roi = FeedingROI.from_empty_frame(300, self.frame, (110, 20, 35, 35), self.polygon)
        ui.expected = None
        ui.after_motion = 0.0
        ui.board_frames, ui.feeding_frames = StableFrames(), StableFrames()
        ui.camera_started = time.monotonic() - 2
        ui.last_stamp, ui.last_sequence = None, 0
        ui.camera_text = Mock()
        ui.fresh_view = Mock(side_effect=lambda: Observation(time.monotonic(), self.frame, self.polygon,
                                                            ui.board, ui.feeding))

    def camera_frame(self, board, *, feeding='Empty', stamp=None, polygon=True):
        ui = self.ui
        sequence = ui.last_sequence + 1
        view = Observation(time.monotonic() if stamp is None else stamp, self.frame, self.polygon if polygon else None,
                           board, feeding, sequence=sequence)
        ui.fresh_view = Mock(return_value=view)
        ui.stream.snapshot.return_value = view
        ui.read_observation()
        ui.advance()

    def begin_game(self):
        ui = self.ui
        with patch('gui.physical_game.Thread',
                   side_effect=lambda target, **kwargs: SimpleNamespace(start=target)), \
                patch('gui.physical_game.gripper_calibration'), \
                patch('gui.physical_game.validate_commands'), \
                patch('gui.physical_game.validate_game_routes', return_value={(OBSERVATION, cell): None for cell in CELLS}), \
                patch('gui.physical_game.messagebox.askyesno', return_value=True):
            ui.new_game()
            ui.finish_preflight()

    def test_waiting_request_ready_only_on_piece_and_explicit_clearance(self):
        ui = self.ui
        self.assertEqual(ui.place_x(2, 2).phase, Phase.WAITING_FOR_PIECE)
        with self.assertRaisesRegex(ValueError, 'already active'):
            ui.place_x(0, 0)
        ui.feeding = 'Piece detected'
        ui.advance()
        self.assertEqual(ui.status.phase, Phase.READY)
        ui.runner.start.assert_not_called()
        with self.assertRaisesRegex(ValueError, 'work zone'):
            ui.check_launch((2, 2))
        with patch('gui.physical_game.messagebox.askyesno', return_value=True):
            ui.authorize()
        ui.runner.start.assert_called_once_with(feeding=(2, 2))

    def test_prefilled_piece_does_not_start_without_request_or_during_o_turn(self):
        ui = self.ui
        ui.feeding = 'Piece detected'
        ui.advance()
        ui.game = TicTacToe(turn='O')
        ui.advance()
        self.assertEqual(ui.status.phase, Phase.HUMAN_TURN)
        with self.assertRaisesRegex(ValueError, 'not the robot'):
            ui.place_x(0, 0, game_move=True)
        ui.runner.start.assert_not_called()

    def test_occupation_or_missing_pwm_refuses_request(self):
        ui = self.ui
        ui.board = with_move(EMPTY_BOARD, 0, 'O')
        with self.assertRaisesRegex(ValueError, 'occupied'):
            ui.place_x(0, 0)
        del ui.runner.poses[FEED_POSES[1]]
        with self.assertRaisesRegex(ValueError, 'Feeding Grasp'):
            ui.place_x(2, 2)
        ui.runner.start.assert_not_called()

    def test_stop_while_waiting_and_video_loss_require_new_request(self):
        ui = self.ui
        ui.place_x(2, 2)
        ui.cancel('Stopped')
        ui.feeding = 'Piece detected'
        ui.advance()
        self.assertEqual(ui.status.phase, Phase.CANCELLED)
        ui.place_x(2, 2)
        ui.fresh_view = Mock(return_value=None)
        ui.stream.snapshot.return_value = Observation(time.monotonic(), error='Disconnected camera')
        ui.read_observation()
        self.assertEqual(ui.status.phase, Phase.ERROR)
        ui.runner.start.assert_not_called()

    def test_manual_fallback_and_failure_do_not_assert_a_pick(self):
        ui = self.ui
        ui.manual.get.return_value = True
        ui.stream = ui.board = None
        ui.fresh_view = Mock(return_value=None)
        ui.place_x(2, 2)
        ui.confirm_piece()
        self.assertEqual(ui.status.phase, Phase.READY)
        ui.started()
        self.assertFalse(ui.supply.available)
        ui.record(False, False)
        self.assertEqual(ui.status.phase, Phase.ERROR)
        self.assertEqual(ui.manual_board, EMPTY_BOARD)

    def test_game_commits_x_only_after_return_and_fresh_stable_frames(self):
        ui = self.ui
        ui.game = TicTacToe()
        ui.feeding = 'Piece detected'
        ui.place_x(2, 2, game_move=True)
        ui.started()
        with self.assertRaisesRegex(ValueError, 'verified by the overhead'):
            ui.record(True, True)
        expected = ui.expected
        ui.runner.active = True
        ui.runner.phase = 'moving'
        old_stamp = time.monotonic()
        for _ in range(STABLE_FRAMES):
            self.camera_frame(expected)
        self.assertEqual(ui.game.board, EMPTY_BOARD)
        ui.runner.phase = 'outcome'
        ui.verify()
        self.camera_frame(expected, stamp=old_stamp)
        self.camera_frame(None, polygon=False)
        for _ in range(STABLE_FRAMES - 1):
            self.camera_frame(expected)
        self.assertEqual(ui.game.board, EMPTY_BOARD)
        self.camera_frame(expected)
        self.assertEqual(ui.game.turn, 'O')
        self.assertEqual(ui.game.board, expected)
        self.assertEqual(ui.status.phase, Phase.HUMAN_TURN)
        ui.runner.verified_game_placement.assert_called_once()
        ui.runner.start.assert_not_called()

    def test_new_game_keeps_teaching_and_queues_x_only_after_stable_empty_board(self):
        ui = self.ui
        original = ui.runner.poses.copy()
        ui.place_x(2, 2)
        self.begin_game()
        self.assertEqual(ui.status.phase, Phase.MOVING_TO_OBSERVATION)
        ui.runner.start.assert_called_once_with(initial_observation=True)
        ui.observe_initial_board()
        for _ in range(STABLE_FRAMES):
            self.camera_frame(with_move(EMPTY_BOARD, 8, 'O'))
        self.assertIsNone(ui.game)
        for _ in range(STABLE_FRAMES):
            self.camera_frame(EMPTY_BOARD)
        self.assertEqual(ui.runner.poses, original)
        self.assertEqual(ui.status.destination, (1, 1))
        self.assertEqual(ui.status.move_number, 1)
        self.assertEqual(ui.status.phase, Phase.WAITING_FOR_PIECE)
        ui.runner.start.assert_called_once()

    def test_start_requires_observation_and_rejects_unsafe_routes(self):
        ui = self.ui
        del ui.runner.poses[OBSERVATION]
        self.begin_game()
        self.assertIn('Observation Pose', ui.status.detail)
        ui.runner.start.assert_not_called()
        ui.runner.poses[OBSERVATION] = self.arm
        with patch('gui.physical_game.Thread',
                   side_effect=lambda target, **kwargs: SimpleNamespace(start=target)), \
                patch('gui.physical_game.gripper_calibration'), \
                patch('gui.physical_game.validate_commands', side_effect=ValueError('transit too low')):
            ui.new_game()
            with self.assertRaisesRegex(ValueError, 'transit too low'):
                ui.finish_preflight()
        ui.runner.start.assert_not_called()

    def test_invalid_human_board_can_be_corrected_without_motion(self):
        ui = self.ui
        initial = with_move(EMPTY_BOARD, 4, 'X')
        ui.game = TicTacToe(initial, 'O')
        invalid = with_move(with_move(initial, 0, 'O'), 8, 'O')
        for _ in range(STABLE_FRAMES):
            self.camera_frame(invalid)
        self.assertEqual(ui.game.board, initial)
        self.assertIn('Invalid move', ui.status.detail)
        corrected = with_move(initial, 8, 'O')
        for _ in range(STABLE_FRAMES):
            self.camera_frame(corrected)
        self.assertEqual(ui.game.board, corrected)
        self.assertEqual(ui.status.phase, Phase.WAITING_FOR_PIECE)
        self.assertTrue(ui.at_observation)
        ui.runner.start.assert_not_called()

    def test_unexpected_board_change_while_waiting_cancels_request(self):
        ui = self.ui
        ui.game = TicTacToe()
        ui.place_x(*ui.game.choose_x(), game_move=True)
        for _ in range(STABLE_FRAMES):
            self.camera_frame(with_move(EMPTY_BOARD, 0, 'O'))
        self.assertEqual(ui.status.phase, Phase.ERROR)
        self.assertEqual(ui.game.board, EMPTY_BOARD)
        self.assertIsNone(ui.status.destination)
        self.camera_frame(EMPTY_BOARD, feeding='Piece detected')
        ui.runner.start.assert_not_called()

    def test_wrong_placement_never_commits_or_retries(self):
        ui = self.ui
        ui.game = TicTacToe()
        ui.place_x(*ui.game.choose_x(), game_move=True)
        ui.started()
        ui.verify()
        for _ in range(STABLE_FRAMES):
            self.camera_frame(with_move(EMPTY_BOARD, 0, 'X'))
        ui.verify_deadline = 0
        ui.advance()
        self.assertIn('Placement verification failed for (1, 1)', ui.status.detail)
        self.assertEqual(ui.game.board, EMPTY_BOARD)
        self.assertEqual(ui.status.phase, Phase.ERROR)
        ui.runner.start.assert_not_called()
        ui.runner.verified_game_placement.assert_not_called()

    def test_human_game_over_stays_at_pose_and_does_not_queue_x(self):
        ui = self.ui
        initial = tuple('' if char == '.' else char for char in 'OO.XX.X..')
        ui.game = TicTacToe(initial, 'O')
        for _ in range(STABLE_FRAMES):
            self.camera_frame(with_move(initial, 2, 'O'), feeding='Piece detected')
        self.assertEqual(ui.status.phase, Phase.GAME_OVER)
        self.assertTrue(ui.at_observation)
        self.assertIsNone(ui.status.destination)
        ui.authorize()
        ui.runner.start.assert_not_called()

    def test_full_game_with_mocked_camera_and_motion_executor(self):
        ui = self.ui
        self.begin_game()
        ui.observe_initial_board()

        def observe(board, feeding='Empty'):
            for _ in range(STABLE_FRAMES):
                self.camera_frame(board, feeding=feeding)

        def return_after_placing():
            cell = ui.status.destination
            observe(ui.game.board, feeding='Piece detected')
            self.assertEqual(ui.status.phase, Phase.READY)
            with patch('gui.physical_game.messagebox.askyesno', return_value=True):
                ui.authorize()
            ui.runner.start.assert_called_with(feeding=cell)
            expected = ui.expected
            ui.started()
            ui.runner.active = True
            ui.runner.phase = 'moving'
            ui.step(OBSERVATION)
            self.assertEqual(ui.status.phase, Phase.RETURNING)
            self.assertFalse(ui.at_observation)
            observe(None)
            ui.runner.phase = 'outcome'
            ui.verify()
            observe(expected)
            ui.runner.active = False
            self.assertEqual(ui.game.board, expected)
            self.assertTrue(ui.at_observation)

        observe(EMPTY_BOARD)
        for o in (0, 8):
            self.assertTrue(ui.at_observation)
            return_after_placing()
            self.assertEqual(ui.status.phase, Phase.HUMAN_TURN)
            observe(with_move(ui.game.board, o, 'O'))
        return_after_placing()
        self.assertEqual(ui.game.result, 'X')
        self.assertEqual(ui.status.phase, Phase.GAME_OVER)
        self.assertEqual(ui.runner.verified_game_placement.call_count, 3)
        self.assertEqual(ui.runner.start.call_count, 4)  # One initial route and three transfers.

    def test_video_loss_blocks_next_automatic_motion_step(self):
        ui = self.ui
        ui.place_x(2, 2)
        ui.started()
        ui.runner.active = True
        ui.fresh_view = Mock(return_value=None)
        ui.stream.snapshot.return_value = Observation(time.monotonic(), error='Lost camera')
        with self.assertRaisesRegex(ValueError, 'Camera lost'):
            ui.check_motion_view()
        ui.read_observation()
        ui.runner.stop.assert_called_once_with('Lost camera', event='error')
