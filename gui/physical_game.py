"""Operator and camera gates for one taught-PWM X placement at a time."""

from dataclasses import replace
from queue import Empty, SimpleQueue
from threading import Thread
import time
import tkinter as tk
from tkinter import messagebox, ttk
from uuid import uuid4

import cv2

from config.geometry_config import JOINTS
from config import vision_config as cfg
from robot.physical_game import EMPTY_BOARD, FeedingSupply, Phase, PlacementStatus, TicTacToe, board_text, with_move
from robot.teach_replay import (
    CELLS, FEEDING, OBSERVATION, POSE_NAMES, check_feeding_route, gripper_calibration,
    observation_commands, require_poses, validate_commands, validate_game_routes,
)
from vision.feeding import FeedingROI, MAX_FRAME_AGE, OverheadFeed, StableFrames, load_roi, outside_board, save_roi


WAITING = (Phase.WAITING_FOR_PIECE, Phase.READY)
RUNNING = (Phase.PICKING, Phase.TRANSFERRING, Phase.PLACING, Phase.RETURNING, Phase.VERIFYING)
VERIFY_TIMEOUT = 8.0
RESULT_TEXT = {'X': 'Robot wins!', 'O': 'Human wins!', 'Draw': 'It’s a draw!'}


class PhysicalGame(ttk.Frame):
    view = None
    setup = False
    game_id = None
    preflight = None
    authorized_start = None

    def __init__(self, parent, runner):
        super().__init__(parent, padding=6)
        self.runner = runner
        self.status = PlacementStatus()
        self.game = None
        self.game_error = False
        self.manual_board = EMPTY_BOARD
        self.request_manual = False
        self.manual_piece = False
        self.authorized = False
        self.supply = FeedingSupply()
        self.stream = None
        self.camera_started = None
        self.timer = None
        self.last_stamp = None
        self.last_sequence = 0
        self.after_motion = 0.0
        self.board_frames, self.feeding_frames = StableFrames(), StableFrames()
        self.board = self.feeding = None
        self.expected = None
        self.verify_deadline = None
        self.wait_started = None
        self.goal = tk.IntVar(value=4)
        self.manual = tk.BooleanVar(value=False)
        self.feeding_text = tk.StringVar(value='Feeding Point: Unknown / Error')
        self.game_text = tk.StringVar()
        self.camera_text = tk.StringVar()
        self.roi = None
        try:
            self.roi = load_roi()
        except (OSError, ValueError) as exc:
            self.camera_text.set(str(exc))
        self.camera_index = tk.StringVar(value=str(self.roi.camera if self.roi else cfg.CAMERA_INDEX))

        top = ttk.Frame(self)
        top.pack(fill='x')
        self.cells = runner.cell_grid(top, 'Destination / board', self.goal)
        settings = ttk.Frame(top)
        settings.pack(side='left', fill='both', expand=True)
        ttk.Label(settings, textvariable=self.feeding_text).pack(anchor='w')
        ttk.Label(settings, textvariable=self.game_text, wraplength=480).pack(anchor='w')
        camera_row = ttk.Frame(settings)
        camera_row.pack(anchor='w', pady=2)
        ttk.Label(camera_row, text='Overhead camera').pack(side='left')
        self.index_entry = ttk.Entry(camera_row, textvariable=self.camera_index, width=5)
        self.index_entry.pack(side='left', padx=4)
        self.camera_button = ttk.Button(camera_row, text='Start camera', command=self.toggle_camera)
        self.camera_button.pack(side='left')
        self.roi_button = ttk.Button(camera_row, text='Set empty feeding ROI…', command=self.select_roi)
        self.roi_button.pack(side='left', padx=4)
        ttk.Label(settings, textvariable=self.camera_text, wraplength=480).pack(anchor='w')
        self.manual_toggle = ttk.Checkbutton(settings, text='Confirm piece manually', variable=self.manual,
                                             command=self.refresh)
        self.manual_toggle.pack(anchor='w')
        actions = ttk.Frame(self)
        actions.pack(fill='x', pady=(5, 0))
        for attr, label, callback in (
            ('place_button', 'Place X', self.request_manual_move),
            ('piece_button', 'Confirm X present', self.confirm_piece),
            ('clear_button', 'Confirm work zone clear', self.authorize),
            ('dry_button', 'Dry Run', lambda: runner.dry_run(feeding=self.cell())),
            ('validate_button', 'Validate feeding routes', runner.validate_feeding),
            ('new_button', 'New Game', self.new_game),
        ):
            button = ttk.Button(actions, text=label, command=callback)
            setattr(self, attr, button)
            button.pack(side='left', padx=(0, 3))
        self.game_dry_button = ttk.Button(self, text='Dry Run game route for selected cell',
                                          command=lambda: runner.dry_run(feeding=self.cell(), game=True))
        self.game_dry_button.pack(anchor='w', pady=(4, 0))

    def cell(self):
        return CELLS[self.goal.get()]

    @property
    def pending(self):
        return self.status.phase in WAITING

    @property
    def playing(self):
        return self.setup or (self.game is not None and self.game.result is None and not self.game_error)

    @property
    def at_observation(self):
        taught = self.runner.poses.get(OBSERVATION)
        if taught is None or (self.runner.active and self.runner.phase != 'outcome'):
            return False
        try:
            return self.runner.settled_pose(JOINTS) == taught
        except ValueError:
            return False

    def set_status(self, phase, detail):
        if self.status.phase == phase and self.status.detail == detail:
            return
        self.status = replace(self.status, phase=phase, detail=detail)
        self.runner.detail.set(detail)
        self.refresh()

    def refresh(self):
        active = self.runner.active or self.pending
        idle = not active and not self.runner.app.manual_motion_locked
        board = self.game.board if self.game is not None else self.board or self.manual_board
        for i, button in enumerate(self.cells):
            cell = CELLS[i]
            button.config(text=f'{cell} {board[i] or "·"}', state='normal' if idle and not self.playing else 'disabled')
        if self.status.phase in (Phase.PICKING, Phase.TRANSFERRING, Phase.PLACING):
            feeding = 'Picking'
        elif not self.supply.available:
            feeding = 'Waiting for empty'
        elif self.status.phase == Phase.READY:
            feeding = 'Ready'
        else:
            feeding = self.feeding or 'Unknown / Error'
        self.feeding_text.set(f'Feeding Point: {feeding}  |  {self.status.phase.value}')
        if self.setup:
            game_info = 'Preparing to observe the board'
        elif self.game_error:
            game_info = 'Game stopped. Check the board before New Game.'
        elif self.game is None:
            game_info = 'Manual placement'
        elif self.game.result:
            game_info = f'Game over: {self.game.result}'
        else:
            game_info = f'Move {self.game.move_number}: {self.game.turn} to move'
        self.game_text.set(f'{game_info}  |  Board: {board_text(board)}\nObserved: {board_text(self.board)}')
        can_configure = idle and not self.playing
        camera_open = self.stream is not None and not self.stream.done.is_set() and self.stream.thread.is_alive()
        self.camera_button.config(state='normal' if can_configure else 'disabled',
                                  text='Stop camera' if camera_open else 'Start camera')
        self.index_entry.config(state='normal' if can_configure else 'disabled')
        self.roi_button.config(state='normal' if can_configure and self.fresh_view() else 'disabled')
        self.manual_toggle.config(state='normal' if can_configure else 'disabled')
        self.place_button.config(state='normal' if idle and not self.playing and self.runner.app.ready else 'disabled')
        self.piece_button.config(state='normal' if self.pending and self.request_manual else 'disabled')
        self.clear_button.config(state='normal' if self.status.phase == Phase.READY else 'disabled')
        self.new_button.config(state='normal' if not self.runner.active and not self.setup else 'disabled')
        self.dry_button.config(state='normal' if idle else 'disabled')
        self.game_dry_button.config(state='normal' if idle else 'disabled')
        if self.view is not None:
            self.view.refresh()
        self.validate_button.config(state='normal' if idle else 'disabled')
        can_stop = self.pending or self.playing or (self.runner.active and not self.runner.stop_acks)
        self.runner.stop_button.config(state='normal' if can_stop else 'disabled')

    def fresh_view(self):
        view = self.stream.snapshot() if self.stream is not None and not self.stream.done.is_set() else None
        return view if view is not None and not view.error and time.monotonic() - view.stamp <= MAX_FRAME_AGE else None

    def toggle_camera(self):
        if self.pending or self.runner.active or self.playing:
            return
        if self.stream is not None and not self.stream.done.is_set() and self.stream.thread.is_alive():
            self.close_camera()
            self.camera_text.set('Camera stopped.')
            self.refresh()
        else:
            self.start_camera()

    def start_camera(self):
        if self.pending or self.runner.active or self.playing:
            return
        if self.stream is not None:
            self.stream.stop()
            if self.stream.thread.is_alive():
                self.camera_text.set('Previous camera capture is closing. Try again when it has stopped.')
                return
        try:
            camera = int(self.camera_index.get())
        except ValueError:
            self.camera_text.set('Enter a numeric overhead camera index.')
            return
        self.board_frames.clear()
        self.feeding_frames.clear()
        self.board = self.feeding = self.last_stamp = None
        self.last_sequence = 0
        self.camera_started = time.monotonic()
        self.stream = OverheadFeed(camera, self.roi)
        self.camera_text.set('Opening overhead camera…')
        if self.timer is None:
            self.timer = self.after(90, self.poll)

    def open(self):
        if self.roi is not None and (self.stream is None or self.stream.done.is_set()):
            self.start_camera()

    def close_camera(self):
        if self.timer is not None:
            self.after_cancel(self.timer)
            self.timer = None
        if self.stream is not None:
            self.stream.stop()
        self.board = self.feeding = None

    def select_roi(self):
        view = self.fresh_view()
        if view is None or view.polygon is None:
            self.camera_text.set('Show all four board tags and keep the feeding area visible.')
            return
        width, height = view.frame.shape[1::-1]
        scale = min(1., 900 / width, 650 / height)
        try:
            image = cv2.resize(view.frame, (round(width * scale), round(height * scale)))
            encoded_ok, encoded = cv2.imencode('.ppm', image)
            if not encoded_ok:
                raise ValueError('Could not encode the camera image.')
            photo = tk.PhotoImage(master=self, data=encoded.tobytes(), format='PPM')
        except (cv2.error, tk.TclError, ValueError) as exc:
            self.camera_text.set(f'Cannot display the feeding reference: {exc}')
            return

        window = tk.Toplevel(self)
        window.title('Empty feeding area')
        ttk.Label(window, text='Remove the cross and keep hands clear before taking this reference. '
                 'Drag around the whole position outside the board.', wraplength=photo.width()).pack()
        canvas = tk.Canvas(window, width=photo.width(), height=photo.height(), highlightthickness=0)
        canvas.image = photo
        canvas.create_image(0, 0, image=photo, anchor='nw')
        canvas.pack()
        result = tk.StringVar()
        ttk.Label(window, textvariable=result, wraplength=700).pack()
        corner = []

        def press(event):
            corner[:] = [event.x, event.y]
            canvas.delete('selection')
            canvas.create_rectangle(*corner, *corner, outline='lime', width=2, tags='selection')

        def drag(event):
            if corner:
                canvas.coords('selection', *corner, event.x, event.y)

        def save():
            try:
                display = canvas.coords('selection')
                if len(display) != 4:
                    raise ValueError('Draw the feeding rectangle first.')
                x, y, u, v = (round(value / scale) for value in display)
                bounds = min(x, u), min(y, v), abs(u-x), abs(v-y)
                roi = FeedingROI.from_empty_frame(self.stream.camera, view.frame, bounds, view.polygon)
                save_roi(roi)
            except (OSError, ValueError) as exc:
                result.set(str(exc))
                return
            self.roi = self.stream.roi = roi
            self.feeding_frames.clear()
            self.feeding = None
            window.destroy()

        canvas.bind('<Button-1>', press)
        canvas.bind('<B1-Motion>', drag)
        ttk.Button(window, text='Save empty ROI', command=save).pack(pady=5)
        window.transient(self.winfo_toplevel())
        window.grab_set()

    def poll(self):
        self.timer = None
        if self.stream is None or self.stream.done.is_set():
            return
        try:
            self.read_observation()
            self.finish_preflight()
            self.advance()
        except (OSError, ValueError) as exc:
            self.fail(str(exc))
        finally:
            self.refresh()
            self.timer = self.after(90, self.poll)

    def read_observation(self):
        latest = self.stream.snapshot()
        view = self.fresh_view()
        if view is None:
            self.board_frames.clear()
            self.feeding_frames.clear()
            self.board = self.feeding = None
            error = latest.error if latest is not None else None
            if error or time.monotonic() - self.camera_started > MAX_FRAME_AGE:
                self.camera_text.set(error or 'Camera frames are stale.')
                if self.playing or (not self.request_manual and (self.pending or self.status.phase in RUNNING)):
                    self.fail(error or 'Camera frames are stale. Start a new request after checking the scene.')
            return
        if view.stamp == self.last_stamp or view.stamp <= self.after_motion:
            return
        self.last_stamp = view.stamp
        if view.sequence != self.last_sequence + 1:
            self.board_frames.clear()
            self.feeding_frames.clear()
        self.last_sequence = view.sequence
        configured = self.roi is not None and self.roi.camera == self.stream.camera
        if view.polygon is None:
            self.camera_text.set('Show all four board tags and the entire grid.')
        elif not configured or not outside_board(self.roi.bounds, view.polygon):
            self.camera_text.set('Select an empty Feeding Point ROI outside the current board view.')
        else:
            self.camera_text.set('Feeding ROI loaded.')
        self.feeding = self.feeding_frames.add(view.feeding)
        if self.runner.active and self.runner.phase != 'outcome':
            return
        self.supply.observe(self.feeding, view.stamp)
        if self.playing and not self.at_observation:
            self.board_frames.clear()
            self.board = None
            return
        self.board = self.board_frames.add(view.board)

    def place_x(self, row, col, *, game_move=False):
        cell = (row, col)
        if self.pending or self.status.phase in RUNNING or self.runner.active:
            raise ValueError('One placement request is already active.')
        self.runner.require_idle(feeding=True)
        if not self.runner.app.ready or not self.runner.app.sync_supported:
            raise ValueError('Connect to a synchronized arm controller before requesting X.')
        check_feeding_route(self.runner.poses, cell)
        self.runner.settled_pose()
        if self.playing != game_move:
            raise ValueError('The active game controls whose turn it is.')
        if game_move:
            if self.game is None or not self.at_observation:
                raise ValueError('The board must be observed while stopped at Observation Pose.')
            self.expected = self.game.expected_x(cell)
        else:
            self.expected = None
        self.request_manual = self.manual.get() and not game_move
        if not self.request_manual and (self.stream is None or self.roi is None
                                        or self.roi.camera != self.stream.camera or self.fresh_view() is None):
            raise ValueError('Start the camera and set the feeding ROI, or choose manual confirmation.')
        board = self.game.board if game_move else self.board if self.board is not None else self.manual_board
        if board[CELLS.index(cell)]:
            raise ValueError(f'Cell {cell} is occupied.')
        self.manual_piece = False
        self.wait_started = time.monotonic()
        self.status = PlacementStatus(destination=cell, move_number=self.game.move_number if game_move else None)
        detail = 'Place one red X at the Feeding Point.' if game_move else f'Waiting for an X for cell {cell}.'
        self.set_status(Phase.WAITING_FOR_PIECE, detail)
        self.update_controls()
        try:
            self.log('placement_requested', manual=self.request_manual, feeding=self.feeding or 'Unknown / Error')
            self.advance()
        except (OSError, ValueError) as exc:
            self.abort(str(exc), Phase.ERROR)
            raise
        return self.status

    def request_manual_move(self):
        try:
            self.place_x(*self.cell())
        except (OSError, ValueError) as exc:
            self.runner.detail.set(str(exc))

    def confirm_piece(self):
        if not self.pending or not self.request_manual:
            return
        if not self.supply.available:
            if not messagebox.askyesno('Check previous X', 'Confirm the previous X was removed before this X was loaded.',
                                       parent=self):
                return
            if not self.pending or not self.request_manual:
                return
            self.supply.consumed_at = None
        self.manual_piece = True
        self.log('feeding_detected', feeding='Piece detected', method='operator')
        self.advance()

    def piece_ready(self):
        if self.request_manual:
            return self.manual_piece and self.supply.available
        view = self.fresh_view()
        return (view is not None and view.feeding == 'Piece detected' and self.feeding == 'Piece detected'
                and self.supply.available and self.board is not None and view.board == self.board)

    def advance(self):
        if self.setup:
            if self.status.phase == Phase.OBSERVING:
                self.advance_initial_board()
            return
        if self.playing and (not self.runner.active or self.status.phase == Phase.VERIFYING) and not self.at_observation:
            self.fail('Arm position changed. Check the arm and explicitly start a new game.')
            return
        if self.pending:
            i = CELLS.index(self.status.destination)
            if self.board is not None and self.board[i]:
                self.fail(f'Cell {self.status.destination} is occupied.')
            elif self.playing and self.board is not None and self.board != self.game.board:
                self.fail(f'Expected {board_text(self.game.board)}. Camera saw {board_text(self.board)}.')
            elif self.piece_ready() and self.status.phase != Phase.READY:
                self.set_status(Phase.READY, 'X ready. Confirm the work zone is clear.')
                self.log('feeding_detected', feeding='Ready', method='operator' if self.request_manual else 'camera')
            elif not self.piece_ready() and self.status.phase == Phase.READY:
                self.set_status(Phase.WAITING_FOR_PIECE, 'Waiting for a fresh, stable view of the X.')
        elif self.status.phase == Phase.VERIFYING and not self.request_manual:
            if self.visual_match():
                if self.playing:
                    self.commit_robot_move()
                else:
                    self.runner.detail.set('Camera verified the X placement. Record Picked and Placed.')
            elif time.monotonic() > self.verify_deadline:
                self.fail(f'Placement verification failed for {self.status.destination}. '
                          f'Expected {board_text(self.expected)}. '
                          f'Camera saw {board_text(self.board)}.')
        elif self.playing and self.game.turn == 'O':
            self.advance_human_turn()

    def advance_human_turn(self):
        view = self.fresh_view()
        if view is None or self.board is None or view.board != self.board:
            self.set_status(Phase.HUMAN_TURN, 'Your turn. Keep the board visible for the camera.')
            return
        previous = self.game.board
        try:
            changed = self.game.observe_o(self.board)
        except ValueError:
            detail = 'Invalid move. Restore the existing pieces and leave exactly one new blue O.'
            if self.status.detail != detail:
                self.log('invalid_human_move', previous=previous, observed=self.board)
            self.set_status(Phase.HUMAN_TURN, detail)
            return
        if not changed:
            self.set_status(Phase.HUMAN_TURN, 'Your turn. Place one blue O in an empty cell.')
            return
        self.log('human_move_verified', player='O', previous=previous, observed=self.game.board,
                 move_number=self.game.move_number - 1)
        if not self.finish_if_terminal():
            self.place_x(*self.game.choose_x(), game_move=True)

    def authorize(self):
        if self.status.phase != Phase.READY or not self.piece_ready():
            return
        cell = self.status.destination
        request = self.wait_started
        if not messagebox.askyesno('Confirm work zone clear',
                                   f'Confirm cell {cell} is empty and hands are outside the arm’s path.',
                                   parent=self.dialog_parent()):
            return
        if self.status.phase != Phase.READY or self.wait_started != request or not self.piece_ready():
            return
        self.authorized = True
        try:
            if not self.runner.start(feeding=cell):
                self.fail('Placement did not start. Check the Teach & Replay message and request it again.')
        finally:
            self.authorized = False

    def check_launch(self, cell):
        if self.status.phase != Phase.READY or not self.authorized or cell != self.status.destination or not self.piece_ready():
            raise ValueError('Recheck the X and confirm the work zone is clear.')
        board = self.board if self.board is not None else self.manual_board
        if board[CELLS.index(cell)]:
            raise ValueError(f'Cell {cell} is occupied.')
        if self.playing and board != self.game.board:
            raise ValueError('The observed board differs from the current game.')
        if self.playing and not self.at_observation:
            raise ValueError('The move must start from the settled Observation Pose.')
        self.expected = with_move(board, CELLS.index(cell), 'X')

    def started(self):
        self.log('feeding_motion_authorized', wait_s=time.monotonic() - self.wait_started)
        self.supply.consume()
        if self.playing:
            self.log('observation_departure_authorized', player='X')
            self.set_status(Phase.PICKING, 'Leaving Observation Pose for the Feeding Point.')
        else:
            self.set_status(Phase.PICKING, 'Picking up the X from Feeding Point.')

    def check_motion_view(self):
        if not self.request_manual and self.fresh_view() is None:
            raise ValueError('Camera lost during placement. Check the scene and start a new request.')

    def step(self, label):
        phase = self.status.phase
        if phase == Phase.PICKING and label == 'Feeding Hover':
            if self.playing:
                self.log('observation_departed', player='X')
            self.set_status(Phase.PICKING, 'Picking up the X from Feeding Point.')
        elif phase == Phase.PICKING and label == 'Back off to calibrated hold':
            self.set_status(Phase.TRANSFERRING, 'Carrying the X to the board.')
        elif phase == Phase.TRANSFERRING and label == f'Cell {self.status.destination} Hover':
            self.set_status(Phase.PLACING, f'Placing X at {self.status.destination}.')
        elif self.playing and label == OBSERVATION:
            self.set_status(Phase.RETURNING, 'Returning to Observation Pose.')

    def verify(self):
        if self.playing:
            if not self.at_observation:
                raise ValueError('The arm did not settle at Observation Pose.')
            self.log('observation_returned', player='X', settled=True)
        self.reset_observations()
        self.verify_deadline = time.monotonic() + VERIFY_TIMEOUT
        self.set_status(Phase.VERIFYING, 'Verifying the X placement from fresh camera frames.')

    def reset_observations(self):
        self.after_motion = time.monotonic()
        self.board_frames.clear()
        self.feeding_frames.clear()
        self.board = self.feeding = None

    def visual_match(self):
        view = self.fresh_view()
        return (view is not None and view.stamp > self.after_motion and self.expected is not None
                and view.board == self.board == self.expected)

    def record(self, picked, placed):
        if self.playing:
            raise ValueError('Game moves are verified by the overhead camera.')
        if picked and placed:
            if not self.request_manual and not self.visual_match():
                raise ValueError('Wait for the camera to verify the expected board, or record a failed placement.')
            self.log('placement_result', picked=picked, placed=placed, visual_board=self.board,
                     expected=self.expected, visually_verified=not self.request_manual)
            self.manual_board = self.expected
            if self.request_manual:
                self.supply.consumed_at = None
            self.set_status(Phase.COMPLETED, 'X placement confirmed.')
        else:
            self.log('placement_result', picked=picked, placed=placed, visual_board=self.board,
                     expected=self.expected, visually_verified=False)
            self.game_error = self.game is not None
            self.set_status(Phase.ERROR, 'Physical placement failed. Check the piece and board.')

    def commit_robot_move(self):
        previous = self.game.board
        self.log('robot_move_verified', player='X', previous=previous, observed=self.board,
                 expected=self.expected, visually_verified=True)
        self.game.verify_x(self.status.destination, self.board)
        self.runner.verified_game_placement()
        self.status = PlacementStatus()
        self.expected = None
        if not self.finish_if_terminal():
            self.set_status(Phase.HUMAN_TURN, 'Your turn. Place one blue O in an empty cell.')

    def finish_if_terminal(self):
        result = self.game.result
        if result is None:
            return False
        self.log('game_finished', board=self.game.board, result=result)
        self.status = PlacementStatus()
        self.set_status(Phase.GAME_OVER, RESULT_TEXT[result])
        self.update_controls()
        return True

    def dialog_parent(self):
        return self.view.window if self.view is not None and self.view.window.winfo_viewable() else self

    def update_controls(self):
        update = getattr(self.runner.app, 'update_motion_controls', None)
        if update is not None:
            update()

    def new_game(self):
        if self.runner.active or self.setup:
            return
        try:
            self.runner.require_idle(feeding=True)
            if not self.runner.app.ready or not self.runner.app.sync_supported:
                raise ValueError('Connect a synchronized robot controller first.')
            require_poses(self.runner.poses, (OBSERVATION,))
            require_poses(self.runner.poses, POSE_NAMES)
            start = self.runner.settled_pose()
            view = self.fresh_view()
            if view is None:
                raise ValueError('Start the overhead camera and wait for fresh frames.')
            if self.roi is None or self.roi.camera != self.stream.camera:
                raise ValueError('Set the empty Feeding Point area in Advanced before starting.')
            self.roi.crop(view.frame)
            model, limits = self.runner.model_and_limits()
            gripper = gripper_calibration(limits)
            poses = self.runner.poses.copy()
        except (OSError, ValueError) as exc:
            if not self.playing and not self.pending:
                self.abort(str(exc), Phase.ERROR)
            else:
                self.runner.detail.set(str(exc))
            return
        self.cancel('Previous game or placement cancelled for New Game.')
        self.game_id = uuid4().hex
        self.setup = True
        self.game_error = self.request_manual = self.manual_piece = False
        self.status = PlacementStatus()
        self.expected = None
        self.set_status(Phase.INITIALIZING, 'Checking the path to Observation Pose and all nine game routes.')
        self.update_controls()
        results = SimpleQueue()
        self.preflight = results, start

        def validate():
            try:
                validate_commands(model, start, observation_commands(poses, start[:-1]), limits)
                routes = validate_game_routes(model, poses, gripper, limits)
                results.put((None, routes))
            except (OSError, ValueError) as exc:
                results.put((str(exc), {}))

        Thread(target=validate, daemon=True, name='validate game routes').start()

    def finish_preflight(self):
        if self.preflight is None:
            return
        results, start = self.preflight
        try:
            error, routes = results.get_nowait()
        except Empty:
            return
        self.preflight = None
        for route, rejection in routes.items():
            self.log('game_route_validation', route=route, passed=rejection is None, rejection=rejection)
        if error:
            raise ValueError(f'Initial route to Observation Pose rejected. {error}')
        rejected = [(cell, reason) for (_, cell), reason in routes.items() if reason is not None]
        if rejected:
            cell, reason = rejected[0]
            raise ValueError(f'Game route to {cell} rejected. {reason} See Advanced for all routes.')
        game_id = self.game_id
        if not messagebox.askyesno('Start physical game',
                                   'Clear the board and confirm that everyone is outside the arm’s path. '
                                   'The arm will go to Observation Pose. The robot plays X first.',
                                   parent=self.dialog_parent()):
            if self.setup and game_id == self.game_id:
                self.cancel('Game start cancelled.')
            return
        if not self.setup or game_id != self.game_id:
            return
        self.authorized_start = start
        try:
            self.set_status(Phase.MOVING_TO_OBSERVATION, 'Moving to Observation Pose.')
            if not self.runner.start(initial_observation=True):
                self.fail('Observation Pose move did not start. Check the Teach & Replay log.')
        finally:
            self.authorized_start = None

    def check_initial_launch(self, start):
        if (not self.setup or self.status.phase != Phase.MOVING_TO_OBSERVATION or start != self.authorized_start
                or self.fresh_view() is None):
            raise ValueError('Starting PWM, camera, or operator clearance changed. Start a new game.')

    def observe_initial_board(self):
        self.reset_observations()
        self.verify_deadline = time.monotonic() + VERIFY_TIMEOUT
        self.log('initial_observation_reached', settled=True)
        self.set_status(Phase.OBSERVING, 'Checking that the whole board is visible and empty.')

    def advance_initial_board(self):
        if not self.at_observation:
            raise ValueError('The arm did not settle at Observation Pose.')
        view = self.fresh_view()
        if (view is not None and view.stamp > self.after_motion and view.board == self.board == EMPTY_BOARD
                and self.feeding in ('Empty', 'Piece detected') and view.feeding == self.feeding
                and outside_board(self.roi.bounds, view.polygon)):
            self.game = TicTacToe()
            self.setup = False
            self.game_error = False
            self.manual_board = EMPTY_BOARD
            self.log('new_game', observed=self.board, board=self.game.board)
            self.place_x(*self.game.choose_x(), game_move=True)
        elif time.monotonic() > self.verify_deadline:
            raise ValueError(f'Could not confirm an empty board and a clear view of the Feeding Point. '
                             f'Camera saw {board_text(self.board)}. Check both areas and start again.')

    def log(self, event, **fields):
        fields.setdefault('move_number', self.status.move_number)
        fields.setdefault('feeding', self.feeding or 'Unknown / Error')
        self.runner.log(event, game_id=self.game_id, direction=(FEEDING, self.status.destination), **fields)

    def cancel(self, message):
        if self.pending or self.playing:
            self.abort(message, Phase.CANCELLED)

    def abort(self, message, phase):
        wait_s = time.monotonic() - self.wait_started if self.pending and self.wait_started is not None else None
        self.authorized = False
        self.authorized_start = self.preflight = None
        self.setup = False
        self.game_error = self.game is not None
        self.set_status(phase, message)
        try:
            self.log('placement_ended', phase=phase.value, message=message, expected=self.expected, actual=self.board,
                     wait_s=wait_s, feeding=self.feeding or 'Unknown / Error')
        except OSError:
            pass
        self.status = PlacementStatus(phase=phase, detail=message)
        self.expected = None
        self.update_controls()

    def fail(self, message):
        if self.status.phase == Phase.ERROR and self.game_error:
            return
        if self.runner.active:
            self.runner.stop(message, event='error')
        else:
            self.abort(message, Phase.ERROR)
