"""Teach and replay commanded PWM poses with the Robot Control serial client."""

from collections import deque
from datetime import datetime, timezone
import json
import time
import tkinter as tk
from tkinter import messagebox, ttk
from uuid import uuid4

from config.geometry_config import JOINTS
from config.motion_config import MOVE_TIMEOUT_S
from gui.physical_game import PhysicalGame
from robot.gripper import GRIPPER_MOTOR
from robot.kinematics import ArmKinematics
from robot.pick_place import offline_kinematics, read_servo_config
from robot.physical_game import Phase, PlacementStatus
from robot.teach_replay import (
    CELLS, CELL_POSES, DEFAULT_ROUTE, FEEDING, FEED_POSES, LOG_PATH, OBSERVATION, TRANSIT,
    check_feeding_route, check_route, feeding_commands, game_commands, gripper_calibration,
    load_poses, observation_commands, replay_command, save_poses, taught_cells, transfer_commands,
    validate_commands, validate_feeding_routes, validate_game_routes, validate_taught_routes,
)

POSE_TYPES = ('Hover', 'Grasp')


class TeachReplay(ttk.LabelFrame):
    game_controls = None
    initial_observation = False
    game_transfer = False

    def __init__(self, parent, app):
        super().__init__(parent, text='Teach & Replay', padding=6)
        self.app = app
        self.poses = {}
        self.load_error = None
        self.run_id = None
        self.commands = deque()
        self.command = None
        self.timer = None
        self.phase = None
        self.stop_acks = 0
        self.transfer_started = None
        self.completed = self.picks = self.placements = self.successes = 0
        self.detail = tk.StringVar(value='Teach Hover and Grasp for each cell and a shared Safe Transit pose.')
        self.counts = tk.StringVar()
        self.progress = tk.StringVar()
        self.selected_cell = tk.StringVar()
        self.feed_progress = tk.StringVar()
        self.route_status = tk.StringVar()
        self.teach_cell = tk.IntVar(value=CELLS.index(DEFAULT_ROUTE[0]))
        self.pick_cell = tk.IntVar(value=CELLS.index(DEFAULT_ROUTE[0]))
        self.place_cell = tk.IntVar(value=CELLS.index(DEFAULT_ROUTE[1]))
        self.stepwise = tk.BooleanVar(value=True)
        self.batch = tk.BooleanVar(value=False)
        self.pick = tk.StringVar(value='Pending')
        self.place = tk.StringVar(value='Pending')
        try:
            self.poses = load_poses()
        except (OSError, ValueError) as exc:
            self.load_error = str(exc)
            self.detail.set(f'Cannot load poses. {exc}')

        ttk.Button(self, text='Open controls', command=self.open).pack(side='left')
        ttk.Label(self, textvariable=self.progress).pack(side='left', padx=8)
        self.window = tk.Toplevel(app.root)
        self.window.title('Teach & Replay')
        self.window.withdraw()
        self.window.protocol('WM_DELETE_WINDOW', self.close_window)
        panel = ttk.Frame(self.window, padding=12)
        panel.pack(fill='both', expand=True)

        training = ttk.LabelFrame(panel, text='Teach positions', padding=6)
        training.pack(fill='x')
        self.teach_buttons = self.cell_grid(training, 'Select cell', self.teach_cell)
        positions = ttk.Frame(training)
        positions.pack(side='left', fill='x', expand=True, padx=(8, 0))
        ttk.Label(positions, textvariable=self.selected_cell).grid(row=0, column=0, sticky='w')
        ttk.Label(positions, text='Saved S1–S5 (µs)').grid(row=0, column=1, sticky='w', padx=8)
        self.pose_rows = {kind: self.pose_row(positions, index, kind)
                          for index, kind in enumerate(POSE_TYPES, 1)}
        transit = ttk.LabelFrame(panel, text=TRANSIT, padding=6)
        transit.pack(fill='x', pady=4)
        self.pose_rows[TRANSIT] = self.pose_row(transit, 0, TRANSIT)
        observation = ttk.LabelFrame(panel, text=OBSERVATION, padding=6)
        observation.pack(fill='x', pady=(0, 4))
        self.pose_rows[OBSERVATION] = self.pose_row(observation, 0, OBSERVATION)
        ttk.Button(observation, text='Dry Run to Pose', command=self.dry_observation).grid(row=0, column=4, padx=4)
        ttk.Button(observation, text='Validate game routes',
                   command=lambda: self.validate_all(game=True)).grid(row=0, column=5)

        feeding = ttk.LabelFrame(panel, text=FEEDING, padding=6)
        feeding.pack(fill='x', pady=(0, 4))
        ttk.Label(feeding, textvariable=self.feed_progress).grid(row=0, column=0, sticky='w')
        ttk.Label(feeding, text='Saved S1–S5 (µs)').grid(row=0, column=1, sticky='w', padx=8)
        self.pose_rows.update({name: self.pose_row(feeding, i, name) for i, name in enumerate(FEED_POSES, 1)})

        modes = ttk.Notebook(panel)
        modes.pack(fill='x')
        self.game_controls = PhysicalGame(modes, self)
        modes.add(self.game_controls, text='Place X / New Game')
        transfer = ttk.Frame(modes, padding=6)
        modes.add(transfer, text='Board transfer diagnostics')
        selectors = ttk.Frame(transfer)
        selectors.pack(fill='x')
        self.route_buttons = [*self.cell_grid(selectors, 'Pick from', self.pick_cell),
                              *self.cell_grid(selectors, 'Place to', self.place_cell)]
        ttk.Label(transfer, textvariable=self.route_status, wraplength=720).pack(anchor='w', pady=(4, 0))

        actions = ttk.Frame(transfer)
        actions.pack(fill='x')
        self.start_button = ttk.Button(actions, text='Pick & Place',
                                       command=lambda: self.start(direction=self.selected_route()))
        self.start_button.pack(side='left', padx=(0, 4))
        self.dry_button = ttk.Button(actions, text='Dry Run selected route', command=self.dry_run)
        self.dry_button.pack(side='left', padx=(0, 4))
        self.validate_button = ttk.Button(actions, text='Validate all taught routes', command=self.validate_all)
        self.validate_button.pack(side='left', padx=(0, 4))
        self.batch_button = ttk.Checkbutton(actions, text='10 alternating transfers', variable=self.batch)
        self.batch_button.pack(side='left', padx=8)

        common = ttk.Frame(panel)
        common.pack(fill='x', pady=(5, 0))
        self.stepwise_button = ttk.Checkbutton(common, text='Confirm each step', variable=self.stepwise)
        self.stepwise_button.pack(side='left', padx=(0, 6))
        self.stop_button = ttk.Button(common, text='Stop', command=lambda: self.stop('Stopped by operator.'))
        self.stop_button.pack(side='left')
        self.next_button = ttk.Button(common, text='Confirm step', command=self.send_command)
        self.next_button.pack(side='left', padx=4)

        outcomes = ttk.Frame(panel)
        outcomes.pack(fill='x', pady=(8, 2))
        self.outcome_fields = []
        for label, value in (('Picked', self.pick), ('Placed', self.place)):
            ttk.Label(outcomes, text=label).pack(side='left')
            field = ttk.Combobox(outcomes, textvariable=value, values=('Pending', 'Yes', 'No'),
                                 state='disabled', width=8)
            field.pack(side='left', padx=(4, 8))
            self.outcome_fields.append(field)
        self.record_button = ttk.Button(outcomes, text='Record result', command=self.record_result)
        self.record_button.pack(side='left')

        ttk.Label(panel, textvariable=self.counts).pack(anchor='w')
        ttk.Label(panel, textvariable=self.detail, wraplength=650).pack(anchor='w', pady=(4, 0))
        self.refresh()

    def cell_grid(self, parent, label, variable):
        frame = ttk.LabelFrame(parent, text=label, padding=4)
        frame.pack(side='left', anchor='n', padx=(0, 6))
        buttons = []
        for index, cell in enumerate(CELLS):
            button = ttk.Radiobutton(frame, text=str(cell), variable=variable, value=index, command=self.refresh)
            button.grid(row=cell[0], column=cell[1], sticky='nsew', padx=2, pady=2)
            buttons.append(button)
        return buttons

    def pose_row(self, frame, index, kind):
        label = 'Saved S1–S5 (µs)' if kind in (TRANSIT, OBSERVATION) else kind
        ttk.Label(frame, text=label).grid(row=index, column=0, sticky='w')
        pwm = ttk.Label(frame, width=27)
        pwm.grid(row=index, column=1, sticky='w', padx=8)
        teach = ttk.Button(frame, text='Teach / Overwrite', command=lambda: self.teach(self.selected_pose(kind)))
        teach.grid(row=index, column=2, pady=2)
        replay = ttk.Button(frame, text='Replay…', command=lambda: self.start(replay=self.selected_pose(kind)))
        replay.grid(row=index, column=3, padx=(6, 0))
        return pwm, teach, replay

    def selected_pose(self, kind):
        if kind in (TRANSIT, OBSERVATION, *FEED_POSES):
            return kind
        return CELL_POSES[CELLS[self.teach_cell.get()]][POSE_TYPES.index(kind)]

    def selected_route(self):
        return CELLS[self.pick_cell.get()], CELLS[self.place_cell.get()]

    @property
    def active(self):
        return self.run_id is not None

    def open(self):
        self.refresh()
        self.window.deiconify()
        self.window.lift()
        self.game_controls.open()

    def close_window(self):
        game = self.game_controls
        shared_preview = game.view is not None
        if shared_preview and (game.playing or self.game_transfer or self.initial_observation):
            self.window.withdraw()
            return
        if self.active:
            self.stop('Stopped by closing the Teach & Replay controls.')
        else:
            game.cancel('Teach & Replay controls were closed.')
            if not shared_preview:
                game.close_camera()
            self.window.withdraw()

    @property
    def placement_pending(self):
        return self.game_controls is not None and self.game_controls.pending

    @property
    def feeding_run(self):
        return self.active and self.direction is not None and self.direction[0] == FEEDING

    def place_x(self, row, col):
        """Queue one placement and return its initial status; read placement_status for updates."""
        try:
            return self.game_controls.place_x(row, col, game_move=self.game_controls.playing)
        except (ValueError, OSError) as exc:
            return PlacementStatus(Phase.ERROR, (row, col), detail=str(exc))

    @property
    def placement_status(self):
        return self.game_controls.status

    def refresh(self):
        idle = (not self.active and not self.placement_pending and not self.game_controls.playing
                and not self.app.manual_motion_locked)
        can_teach = self.app.ready and idle and self.load_error is None
        can_run = can_teach and self.app.sync_supported
        complete = taught_cells(self.poses)
        self.progress.set(f'{len(complete)}/{len(CELLS)} cells taught')
        self.feed_progress.set(('Not taught', 'Partially taught', 'Ready')[sum(name in self.poses for name in FEED_POSES)])
        self.selected_cell.set(f'Cell {CELLS[self.teach_cell.get()]}')
        statuses = ('Not taught', 'Partially taught', 'Ready')
        for cell, button in zip(CELLS, self.teach_buttons):
            taught = sum(name in self.poses for name in CELL_POSES[cell])
            button.config(text=f'{cell}\n{statuses[taught]}')
        for button in (*self.teach_buttons, *self.route_buttons):
            button.config(state='normal' if idle else 'disabled')
        for kind, (pwm, teach, replay) in self.pose_rows.items():
            value = self.poses.get(self.selected_pose(kind))
            pwm.config(text='  '.join(map(str, value)) if value else 'Not taught')
            teach.config(state='normal' if can_teach else 'disabled')
            replay.config(state='normal' if can_run and value else 'disabled')
        source, destination = self.selected_route()
        try:
            check_route(self.poses, source, destination)
        except ValueError as exc:
            ready = False
            self.route_status.set(str(exc))
        else:
            ready = True
            self.route_status.set(f'{source} → {destination}')
        self.start_button.config(state='normal' if can_run and ready else 'disabled')
        self.dry_button.config(state='normal' if idle and ready and self.load_error is None else 'disabled')
        can_validate = idle and self.load_error is None and len(complete) >= 2 and TRANSIT in self.poses
        self.validate_button.config(state='normal' if can_validate else 'disabled')
        for button in (self.stepwise_button, self.batch_button):
            button.config(state='disabled' if self.active else 'normal')
        can_stop = self.active or self.placement_pending or self.game_controls.playing
        self.stop_button.config(state='normal' if can_stop and not self.stop_acks else 'disabled')
        self.next_button.config(state='normal' if self.phase == 'confirm' else 'disabled')
        recording = self.phase == 'outcome' and not self.game_transfer
        for field in self.outcome_fields:
            field.config(state='readonly' if recording else 'disabled')
        self.record_button.config(state='normal' if recording else 'disabled')
        self.counts.set(f'Commands completed for {self.completed} transfer(s)  |  '
                        f'Observed picks {self.picks}  |  placements {self.placements}  |  both {self.successes}')
        self.game_controls.refresh()

    def require_idle(self, *, feeding=False):
        wrist = self.app.wrist
        game_playing = self.game_controls is not None and self.game_controls.playing
        locked = self.app.manual_motion_locked
        if feeding:
            locked = getattr(self.app, 'external_motion_locked', locked)
        if (self.active or ((self.placement_pending or game_playing) and not feeding)
                or locked or self.app.await_pose
                or wrist.remaining or wrist.wrist_jog is not None or wrist.pending is not None):
            raise ValueError('Wait for the current robot operation to finish.')

    def settled_pose(self, motors=(*JOINTS, GRIPPER_MOTOR)):
        if not self.app.ready:
            raise ValueError('Connect to the controller first.')
        if any(row['busy'] or row['awaiting'] or row['job'] is not None for row in self.app.rows.values()):
            raise ValueError('Wait for the current joint commands to settle.')
        pwm = tuple(self.app.rows[i]['pulse'] for i in motors)
        if None in pwm:
            raise ValueError('Enable the required joints and wait for them to settle.')
        return pwm

    def teach(self, name):
        try:
            self.require_idle()
            if self.load_error is not None:
                raise ValueError(self.load_error)
            pwm = self.settled_pose(JOINTS)
            if name in self.poses and not messagebox.askyesno(
                'Overwrite taught PWM', f'Replace {name} with {pwm} µs?', parent=self.window,
            ):
                return
            self.require_idle()
            if self.settled_pose(JOINTS) != pwm:
                raise ValueError('PWM changed during confirmation. Teach again.')
            poses = {**self.poses, name: pwm}
            save_poses(poses)
            self.poses = poses
            self.detail.set(f'Saved {name}.')
            self.refresh()
        except (OSError, ValueError) as exc:
            self.detail.set(str(exc))

    def model_and_limits(self):
        limits = {i: (row['lo'], row['hi']) for i, row in self.app.rows.items()}
        # The existing FK table/transit checks evaluate clearance without changing PWM.
        return ArmKinematics(self.app.calibrations, limits), limits[GRIPPER_MOTOR]

    @staticmethod
    def offline_model_and_limits():
        servo = read_servo_config()['SERVOS'][GRIPPER_MOTOR]
        return offline_kinematics(), (servo['min_us'], servo['max_us'])

    def dry_observation(self):
        try:
            self.require_idle()
            start = self.settled_pose()
            model, limits = self.model_and_limits()
            commands = observation_commands(self.poses, start[:-1])
            validate_commands(model, start, commands, limits)
            self.log('observation_dry_run', start_pwm=start, steps=[command.label for command in commands])
            self.detail.set('Dry Run to Observation Pose passed from the current reported PWM.')
        except (OSError, ValueError) as exc:
            self.report_failure('observation_dry_run_error', str(exc))

    def dry_run(self, *, feeding=None, game=False):
        run_id = uuid4().hex
        started = time.monotonic()
        direction = (FEEDING, feeding) if feeding is not None else self.selected_route()
        try:
            self.require_idle()
            if feeding is not None:
                check_feeding_route(self.poses, feeding)
            else:
                check_route(self.poses, *direction)
            if game:
                model, limits = self.model_and_limits() if self.app.ready else self.offline_model_and_limits()
                gripper = gripper_calibration(limits)
                commands = game_commands(self.poses, feeding, gripper)
                start = (*self.poses[OBSERVATION], gripper.release_us)
                origin = OBSERVATION
            elif self.app.ready:
                model, limits = self.model_and_limits()
                start = self.settled_pose()
                origin = 'current commanded PWM'
            else:
                model, limits = self.offline_model_and_limits()
                origin = 'taught Safe Transit and calibrated open gripper'
            if not game:
                gripper = gripper_calibration(limits)
                if not self.app.ready:
                    start = (*self.poses[TRANSIT], gripper.release_us)
                commands = (feeding_commands(self.poses, feeding, gripper) if feeding is not None
                            else transfer_commands(self.poses, *direction, gripper))
            self.log('dry_run_started', run_id=run_id, direction=direction, start_pwm=start, origin=origin)
            validate_commands(model, start, commands, limits)
            for command in commands:
                self.log('dry_run_validated', run_id=run_id, direction=direction,
                         step=command.label, requested_pwm=command.pwm)
            self.log('dry_run_completed', run_id=run_id, direction=direction, elapsed_s=time.monotonic() - started)
            self.detail.set(f'Dry Run passed {direction[0]} → {direction[1]} from {origin}. '
                            'See Serial log for the PWM sequence.')
        except (OSError, ValueError) as exc:
            self.report_failure('dry_run_error', str(exc), run_id=run_id, direction=direction)

    def validate_feeding(self):
        self.validate_all(feeding=True)

    def validate_all(self, *, feeding=False, game=False):
        run_id = uuid4().hex
        started = time.monotonic()
        try:
            self.require_idle()
            model, limits = self.offline_model_and_limits()
            gripper = gripper_calibration(limits)
            if game:
                validate = validate_game_routes
            else:
                validate = validate_feeding_routes if feeding else validate_taught_routes
            results = validate(model, self.poses, gripper, limits)
            lines = []
            for route, error in results.items():
                status = 'Passed' if error is None else 'Rejected'
                detail = '' if error is None else f' — {error}'
                lines.append(f'{route[0]} → {route[1]}  {status}{detail}')
                self.log('route_validation', run_id=run_id, direction=route, passed=error is None, message=error)
            passed = sum(error is None for error in results.values())
            origin = OBSERVATION if game else TRANSIT
            summary = f'{passed}/{len(results)} taught routes passed the offline check from {origin}.'
            self.log('all_routes_validated', run_id=run_id, passed=passed, total=len(results),
                     elapsed_s=time.monotonic() - started)
            self.detail.set(summary)
            self.show_route_results(summary, lines)
        except (OSError, ValueError) as exc:
            self.report_failure('route_validation_error', str(exc), run_id=run_id)

    def show_route_results(self, summary, lines):
        window = tk.Toplevel(self.window)
        window.title('Taught route validation')
        panel = ttk.Frame(window, padding=10)
        panel.pack(fill='both', expand=True)
        ttk.Label(panel, text=summary, wraplength=700).pack(anchor='w')
        ttk.Label(panel, text='Use Confirm each step for the first physical tests of new routes.').pack(anchor='w')
        result = tk.Text(panel, width=90, height=min(18, len(lines)), wrap='word')
        scrollbar = ttk.Scrollbar(panel, command=result.yview)
        result.config(yscrollcommand=scrollbar.set)
        scrollbar.pack(side='right', fill='y')
        result.pack(side='left', fill='both', expand=True, pady=(6, 0))
        result.insert('1.0', '\n'.join(lines))
        result.config(state='disabled')

    def start(self, *, direction=None, replay=None, feeding=None, initial_observation=False):
        started = False
        if feeding is not None:
            direction = FEEDING, feeding
        session_move = feeding is not None or initial_observation
        try:
            self.require_idle(feeding=session_move)
            if not self.app.sync_supported:
                raise ValueError('The controller must support synchronized motion.')
            start = self.settled_pose()
            model, limits = self.model_and_limits()
            game_transfer = feeding is not None and self.game_controls.playing
            total = 0 if replay or initial_observation else (10 if feeding is None and self.batch.get() else 1)
            if replay or initial_observation:
                if initial_observation:
                    self.game_controls.check_initial_launch(start)
                commands = (observation_commands(self.poses, start[:-1]) if initial_observation or replay == OBSERVATION
                            else (replay_command(self.poses, replay, start[:-1]),))
                validate_commands(model, start, commands, limits)
            else:
                gripper = gripper_calibration(limits)
                if feeding is not None:
                    self.game_controls.check_launch(feeding)
                    build_route = game_commands if game_transfer else feeding_commands
                    commands = build_route(self.poses, feeding, gripper)
                else:
                    commands = transfer_commands(self.poses, *direction, gripper)
                final = validate_commands(model, start, commands, limits)
                if total > 1:
                    validate_commands(model, final, transfer_commands(self.poses, *direction[::-1], gripper), limits)
            replay_detail = f'Replay {replay} through the validated path?'
            if not session_move and not messagebox.askyesno(
                'Confirm motion',
                (replay_detail if replay else
                 f'Start {total} transfer(s), beginning {direction[0]} → {direction[1]}?')
                + '\nCheck clearance and keep Stop within reach.',
                parent=self.window,
            ):
                return
            self.require_idle(feeding=session_move)
            if self.settled_pose() != start:
                raise ValueError('Starting PWM changed during confirmation. Recheck the plan.')
            run_id = uuid4().hex
            self.log('run_started', run_id=run_id, direction=direction, replay=replay,
                     transfers_requested=total, start_pwm=start,
                     stepwise=bool(direction is not None and self.stepwise.get() and not game_transfer))
            self.run_id = run_id
            self.initial_observation = initial_observation
            self.game_transfer = game_transfer
            started = True
            self.expected = start
            self.direction = direction
            self.total = total
            self.gripper = None if total == 0 else gripper
            self.completed = self.picks = self.placements = self.successes = 0
            self.run_started = time.monotonic()
            self.commands = deque(commands)
            self.app.wrist.set_pick_controls(active=True)
            if feeding is not None:
                self.game_controls.started()
            self.advance()
            return True
        except (OSError, ValueError) as exc:
            if started and self.active:
                self.stop(str(exc), event='error')
            else:
                self.report_failure('start_error', str(exc), direction=direction, replay=replay)
            return False

    def log(self, event, **data):
        direction = data.get('direction')
        if direction is not None:
            data['source_cell'], data['target_cell'] = direction
            if direction[0] == FEEDING:
                data['source'] = FEEDING
                data['source_cell'] = None
                if self.game_controls is not None:
                    data.setdefault('move_number', self.game_controls.status.move_number)
        if self.game_controls is not None and (self.game_controls.playing or self.game_transfer):
            data.setdefault('game_id', self.game_controls.game_id)
        record = {
            'time': datetime.now(timezone.utc).isoformat(timespec='milliseconds'),
            'run_id': self.run_id, 'event': event, **data,
        }
        line = json.dumps(record, ensure_ascii=False)
        LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
        with LOG_PATH.open('a', encoding='utf-8') as output:
            output.write(line + '\n')
        self.app.client.log.append('[Teach & Replay] ' + line)

    def report_failure(self, event, message, **data):
        try:
            self.log(event, message=message, **data)
        except OSError as exc:
            message += f' Log write failed. {exc}'
        self.detail.set(message)

    def set_timer(self, seconds, action):
        self.cancel_timer()
        self.timer = self.after(round(seconds * 1000), action)

    def cancel_timer(self):
        if self.timer is not None:
            self.after_cancel(self.timer)
            self.timer = None

    def advance(self):
        self.cancel_timer()
        try:
            if not self.commands:
                self.command = None
                if self.direction is None:
                    initial = self.initial_observation
                    self.end_run('Observation Pose reached.' if initial else 'Replay complete.')
                    if initial:
                        self.game_controls.observe_initial_board()
                else:
                    self.completed += 1
                    self.log('transfer_commands_completed', transfer=self.completed, direction=self.direction,
                             elapsed_s=time.monotonic() - self.transfer_started)
                    self.pick.set('Pending')
                    self.place.set('Pending')
                    self.phase = 'outcome'
                    if not self.game_transfer:
                        self.detail.set('Record whether the piece was picked and placed in the intended cell.')
                    if self.feeding_run:
                        self.game_controls.verify()
                    self.refresh()
                return
            self.command = self.commands.popleft()
            self.phase = 'confirm'
            axis = 'S1–S5' if isinstance(self.command.pwm, tuple) else 'S6'
            self.detail.set(f'{self.command.label} | {axis} {self.command.pwm} µs')
            self.refresh()
            if self.game_transfer or not self.stepwise.get() or not self.command.confirm or self.direction is None:
                self.send_command()
        except (OSError, ValueError) as exc:
            self.stop(str(exc), event='error')

    def send_command(self):
        if self.phase != 'confirm':
            return
        try:
            start = self.settled_pose()
            if start != self.expected:
                raise ValueError('Commanded PWM changed since path validation.')
            command = self.command
            target = command.resulting_pose(start)
            if self.initial_observation:
                self.game_controls.check_motion_view()
            if self.feeding_run:
                self.game_controls.check_motion_view()
                self.game_controls.step(command.label)
            self.log('step_requested', step=command.label, start_pwm=start, requested_pwm=command.pwm,
                     direction=self.direction, transfer=self.completed + 1 if self.direction else None)
            self.phase = 'moving'
            self.command_started = time.monotonic()
            if self.direction is not None and self.transfer_started is None:
                self.transfer_started = self.command_started
            self.expected = target
            self.saw_sync_start = False
            self.refresh()
            if command.label == OBSERVATION and start == target:
                self.phase = 'settling'
                self.set_timer(command.settle_s, self.advance)
                return
            if isinstance(command.pwm, tuple):
                if start[0] != target[0]:
                    self.app.wrist.forget_s1_direction()
                sent = self.app.client.move_group(start[:-1], command.pwm)
            else:
                sent = self.app.client.move(GRIPPER_MOTOR, command.pwm)
            if not sent:
                raise ValueError('Could not send the PWM command.')
            self.set_timer(MOVE_TIMEOUT_S, lambda: self.stop('Timed out waiting for motion.', event='error'))
        except (OSError, ValueError) as exc:
            if self.active:
                self.stop(str(exc), event='error')

    def motion_event(self, event):
        kind = event['type']
        if self.stop_acks:
            if kind == 'pose':
                self.stop_acks -= 1
                if not self.stop_acks:
                    if any(row['busy'] or row['pulse'] != event['current'].get(i)
                           for i, row in self.app.rows.items()):
                        self.app.client.disconnect('Controller state disagrees with the stop response.')
                        return
                    self.app.sync_slider_targets(self.app.rows)
                    self.finish()
            return
        if kind == 'error':
            self.stop(event['message'], event='error')
            return
        if kind == 'state' and event['pulse'] is None:
            self.stop(f'S{event["motor"]} PWM was disabled during the run.', event='error')
            return
        if self.phase != 'moving':
            return
        command = self.command
        if isinstance(command.pwm, tuple):
            if kind != 'sync':
                return
            stage = event['stage']
            if stage == 'moving':
                self.saw_sync_start = True
                return
            if stage != 'done' or not self.saw_sync_start:
                self.stop(f'Synchronized move failed ({stage}, motors {event["motors"]}).', event='error')
                return
        elif (kind != 'state' or event['motor'] != GRIPPER_MOTOR
              or event['busy'] or event['pulse'] != command.pwm):
            return

        try:
            reported = self.settled_pose()
            if reported != self.expected:
                raise ValueError(f'Controller reported {reported} instead of {self.expected}.')
            self.app.sync_slider_targets(JOINTS if isinstance(command.pwm, tuple) else (GRIPPER_MOTOR,))
            self.log('step_completed', step=command.label, requested_pwm=command.pwm, reported_pwm=reported,
                     direction=self.direction, transfer=self.completed + 1 if self.direction else None,
                     elapsed_s=time.monotonic() - self.command_started)
            self.phase = 'settling'
            self.set_timer(command.settle_s, self.advance)
        except (OSError, ValueError) as exc:
            self.stop(str(exc), event='error')

    def record_result(self):
        if self.phase != 'outcome' or self.game_transfer:
            return
        pick, place = self.pick.get(), self.place.get()
        if 'Pending' in (pick, place):
            self.detail.set('Choose Yes or No for both observations before recording.')
            return
        picked, placed = pick == 'Yes', place == 'Yes'
        if self.feeding_run:
            try:
                self.game_controls.record(picked, placed)
            except ValueError as exc:
                self.detail.set(str(exc))
                return
            except OSError as exc:
                self.stop(str(exc), event='error')
                return
        try:
            self.log('physical_result', direction=self.direction, transfer=self.completed,
                     picked=picked, placed=placed)
            self.picks += picked
            self.placements += placed
            self.successes += picked and placed
            if not (picked and placed):
                self.end_run('Run ended after an unsuccessful physical transfer.')
            elif self.completed == self.total:
                self.end_run('Run complete. Physical results recorded.')
            else:
                self.direction = self.direction[::-1]
                self.commands.extend(transfer_commands(self.poses, *self.direction, self.gripper))
                self.transfer_started = None
                self.advance()
        except (OSError, ValueError) as exc:
            self.stop(str(exc), event='error')

    def end_run(self, message):
        self.log('run_finished', direction=self.direction, transfers_completed=self.completed, picks=self.picks,
                 placements=self.placements, successful_transfers=self.successes,
                 elapsed_s=time.monotonic() - self.run_started)
        self.detail.set(message)
        self.finish()

    def verified_game_placement(self):
        self.picks = self.placements = self.successes = 1
        self.end_run('X placement verified by camera.')

    def stop(self, message, *, hold=True, event='stopped'):
        if not self.active and self.game_controls is not None:
            self.game_controls.cancel(message)
            return
        if not self.active or (self.stop_acks and hold):
            return
        self.cancel_timer()
        self.phase = 'stopping'
        if self.feeding_run or self.initial_observation:
            self.game_controls.abort(message, Phase.ERROR if event == 'error' else Phase.CANCELLED)
        self.stop_acks += 1
        # The pose response is ordered after the stop command and its state/sync frames.
        sent = (self.app.client.hold if hold else self.app.client.stop)() and self.app.client.request_pose()
        if not self.active:
            return
        self.report_failure(event, message, step=self.command.label if self.command else None,
                            direction=self.direction, transfers_completed=self.completed,
                            elapsed_s=time.monotonic() - self.run_started)
        self.refresh()
        if not sent:
            self.app.client.disconnect('Could not confirm Teach & Replay stop.')
            return
        self.set_timer(MOVE_TIMEOUT_S, lambda: self.app.client.disconnect('Timed out confirming Teach & Replay stop.'))

    def transport_lost(self, message):
        if self.game_controls is not None and (self.feeding_run or self.placement_pending or self.game_controls.playing):
            self.game_controls.abort(message, Phase.ERROR)
        if self.active:
            self.report_failure('interrupted', message, step=self.command.label if self.command else None,
                                direction=self.direction, transfers_completed=self.completed,
                                elapsed_s=time.monotonic() - self.run_started)
            self.finish()

    def finish(self):
        self.cancel_timer()
        self.run_id = None
        self.phase = None
        self.initial_observation = self.game_transfer = False
        self.stop_acks = 0
        self.command = None
        self.commands.clear()
        self.transfer_started = None
        self.app.wrist.set_pick_controls(active=False)
