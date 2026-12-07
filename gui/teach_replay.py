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
from robot.gripper import GRIPPER_MOTOR
from robot.kinematics import ArmKinematics
from robot.pick_place import offline_kinematics, read_servo_config
from robot.teach_replay import (
    CELLS, LOG_PATH, POSE_NAMES, TRANSIT, gripper_calibration, load_poses, replay_command,
    save_poses, transfer_commands, validate_commands,
)


class TeachReplay(ttk.LabelFrame):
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
        self.detail = tk.StringVar(value='Teach the five PWM positions to begin.')
        self.counts = tk.StringVar()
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
        ttk.Label(self, text=f'Cell A {CELLS["A"]}  •  Cell B {CELLS["B"]}').pack(side='left', padx=8)
        self.window = tk.Toplevel(app.root)
        self.window.title('Teach & Replay')
        self.window.withdraw()
        self.window.protocol('WM_DELETE_WINDOW', self.close_window)
        panel = ttk.Frame(self.window, padding=12)
        panel.pack(fill='both', expand=True)

        grid = ttk.Frame(panel)
        grid.pack(fill='x')
        ttk.Label(grid, text='Position').grid(row=0, column=0, sticky='w')
        ttk.Label(grid, text='Saved S1–S5 (µs)').grid(row=0, column=1, sticky='w', padx=12)
        self.pose_rows = {}
        for index, name in enumerate(POSE_NAMES, 1):
            ttk.Label(grid, text=name).grid(row=index, column=0, sticky='w')
            pwm = ttk.Label(grid, width=31)
            pwm.grid(row=index, column=1, sticky='w', padx=12)
            teach = ttk.Button(grid, text='Teach / Overwrite', command=lambda name=name: self.teach(name))
            teach.grid(row=index, column=2, pady=2)
            replay = ttk.Button(grid, text='Replay…', command=lambda name=name: self.start(replay=name))
            replay.grid(row=index, column=3, padx=(6, 0))
            self.pose_rows[name] = (pwm, teach, replay)

        options = ttk.Frame(panel)
        options.pack(fill='x', pady=(10, 2))
        self.stepwise_button = ttk.Checkbutton(options, text='Confirm each step', variable=self.stepwise)
        self.stepwise_button.pack(side='left')
        self.batch_button = ttk.Checkbutton(options, text='10 alternating transfers', variable=self.batch)
        self.batch_button.pack(side='left', padx=8)

        actions = ttk.Frame(panel)
        actions.pack(fill='x')
        self.start_buttons = []
        for source, destination in (('A', 'B'), ('B', 'A')):
            button = ttk.Button(
                actions, text=f'Pick & Place {source} → {destination}',
                command=lambda s=source, d=destination: self.start(direction=(s, d)),
            )
            button.pack(side='left', padx=(0, 4))
            self.start_buttons.append(button)
        self.dry_button = ttk.Button(actions, text='Dry Run', command=self.dry_run)
        self.dry_button.pack(side='left', padx=(0, 4))
        self.stop_button = ttk.Button(actions, text='Stop', command=lambda: self.stop('Stopped by operator.'))
        self.stop_button.pack(side='left')
        self.next_button = ttk.Button(actions, text='Confirm step', command=self.send_command)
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

    @property
    def active(self):
        return self.run_id is not None

    def open(self):
        self.refresh()
        self.window.deiconify()
        self.window.lift()

    def close_window(self):
        if self.active:
            self.stop('Stopped by closing the Teach & Replay controls.')
        else:
            self.window.withdraw()

    def refresh(self):
        can_teach = self.app.ready and not self.app.manual_motion_locked and self.load_error is None
        can_run = can_teach and self.app.sync_supported
        for name, (pwm, teach, replay) in self.pose_rows.items():
            value = self.poses.get(name)
            pwm.config(text='  '.join(map(str, value)) if value else 'Not taught')
            teach.config(state='normal' if can_teach else 'disabled')
            replay.config(state='normal' if can_run and value else 'disabled')
        complete = len(self.poses) == len(POSE_NAMES)
        for button in self.start_buttons:
            button.config(state='normal' if can_run and complete else 'disabled')
        self.dry_button.config(state='normal' if complete and not self.active else 'disabled')
        for button in (self.stepwise_button, self.batch_button):
            button.config(state='disabled' if self.active else 'normal')
        self.stop_button.config(state='normal' if self.active and not self.stop_acks else 'disabled')
        self.next_button.config(state='normal' if self.phase == 'confirm' else 'disabled')
        recording = self.phase == 'outcome'
        for field in self.outcome_fields:
            field.config(state='readonly' if recording else 'disabled')
        self.record_button.config(state='normal' if recording else 'disabled')
        self.counts.set(f'Commands completed for {self.completed} transfer(s)  |  '
                        f'Observed picks {self.picks}  |  placements {self.placements}  |  both {self.successes}')

    def require_idle(self):
        wrist = self.app.wrist
        if (self.app.manual_motion_locked or self.app.await_pose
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

    def dry_run(self):
        run_id = uuid4().hex
        started = time.monotonic()
        try:
            self.require_idle()
            if self.app.ready:
                model, limits = self.model_and_limits()
                start = self.settled_pose()
                origin = 'current commanded PWM'
            else:
                model = offline_kinematics()
                servo = read_servo_config()['SERVOS'][GRIPPER_MOTOR]
                limits = servo['min_us'], servo['max_us']
                origin = 'taught Safe Transit and calibrated open gripper'
            gripper = gripper_calibration(limits)
            if not self.app.ready:
                if TRANSIT not in self.poses:
                    raise ValueError(f'Teach {TRANSIT} first.')
                start = (*self.poses[TRANSIT], gripper.release_us)
            self.log('dry_run_started', run_id=run_id, start_pwm=start, origin=origin)
            for direction in (('A', 'B'), ('B', 'A')):
                commands = transfer_commands(self.poses, *direction, gripper)
                validate_commands(model, start, commands, limits)
                for command in commands:
                    self.log('dry_run_validated', run_id=run_id, direction=direction,
                             step=command.label, requested_pwm=command.pwm)
            self.log('dry_run_completed', run_id=run_id, elapsed_s=time.monotonic() - started)
            self.detail.set(f'Dry Run passed both directions from {origin}. See Serial log for the PWM sequence.')
        except (OSError, ValueError) as exc:
            self.report_failure('dry_run_error', str(exc), run_id=run_id)

    def start(self, *, direction=None, replay=None):
        try:
            self.require_idle()
            if not self.app.sync_supported:
                raise ValueError('The controller must support synchronized motion.')
            start = self.settled_pose()
            model, limits = self.model_and_limits()
            total = 0 if replay else (10 if self.batch.get() else 1)
            if replay:
                commands = (replay_command(self.poses, replay, start[:-1]),)
                validate_commands(model, start, commands, limits)
            else:
                gripper = gripper_calibration(limits)
                commands = transfer_commands(self.poses, *direction, gripper)
                final = validate_commands(model, start, commands, limits)
                if total > 1:
                    validate_commands(model, final, transfer_commands(self.poses, *direction[::-1], gripper), limits)
            if not messagebox.askyesno(
                'Confirm motion',
                (f'Replay {replay} at {commands[0].pwm} µs?' if replay else
                 f'Start {total} transfer(s), beginning {direction[0]} → {direction[1]}?')
                + '\nCheck clearance and keep Stop within reach.',
                parent=self.window,
            ):
                return
            self.require_idle()
            if self.settled_pose() != start:
                raise ValueError('Starting PWM changed during confirmation. Recheck the plan.')
            run_id = uuid4().hex
            self.log('run_started', run_id=run_id, direction=direction, replay=replay,
                     transfers_requested=total, start_pwm=start, stepwise=self.stepwise.get())
            self.run_id = run_id
            self.expected = start
            self.direction = direction
            self.total = total
            self.gripper = None if replay else gripper
            self.completed = self.picks = self.placements = self.successes = 0
            self.run_started = time.monotonic()
            self.commands = deque(commands)
            self.app.wrist.set_pick_controls(active=True)
            self.advance()
        except (OSError, ValueError) as exc:
            if self.active:
                self.stop(str(exc), event='error')
            else:
                self.report_failure('start_error', str(exc), direction=direction, replay=replay)

    def log(self, event, **data):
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
                    self.end_run('Replay complete.')
                else:
                    self.completed += 1
                    self.log('transfer_commands_completed', transfer=self.completed, direction=self.direction,
                             elapsed_s=time.monotonic() - self.transfer_started)
                    self.pick.set('Pending')
                    self.place.set('Pending')
                    self.phase = 'outcome'
                    self.detail.set('Record whether the piece was picked and placed in the intended cell.')
                    self.refresh()
                return
            self.command = self.commands.popleft()
            self.phase = 'confirm'
            axis = 'S1–S5' if isinstance(self.command.pwm, tuple) else 'S6'
            self.detail.set(f'{self.command.label} | {axis} {self.command.pwm} µs')
            self.refresh()
            if not self.stepwise.get() or not self.command.confirm or self.direction is None:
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
            self.log('step_requested', step=command.label, start_pwm=start, requested_pwm=command.pwm,
                     direction=self.direction, transfer=self.completed + 1 if self.direction else None)
            self.phase = 'moving'
            self.command_started = time.monotonic()
            if self.direction is not None and self.transfer_started is None:
                self.transfer_started = self.command_started
            self.expected = target
            self.saw_sync_start = False
            self.refresh()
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
        if self.phase != 'outcome':
            return
        pick, place = self.pick.get(), self.place.get()
        if 'Pending' in (pick, place):
            self.detail.set('Choose Yes or No for both observations before recording.')
            return
        picked, placed = pick == 'Yes', place == 'Yes'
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
        self.log('run_finished', transfers_completed=self.completed, picks=self.picks,
                 placements=self.placements, successful_transfers=self.successes,
                 elapsed_s=time.monotonic() - self.run_started)
        self.detail.set(message)
        self.finish()

    def stop(self, message, *, hold=True, event='stopped'):
        if not self.active or (self.stop_acks and hold):
            return
        self.cancel_timer()
        self.phase = 'stopping'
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
        if self.active:
            self.report_failure('interrupted', message, step=self.command.label if self.command else None,
                                direction=self.direction, transfers_completed=self.completed,
                                elapsed_s=time.monotonic() - self.run_started)
            self.finish()

    def finish(self):
        self.cancel_timer()
        self.run_id = None
        self.phase = None
        self.stop_acks = 0
        self.command = None
        self.commands.clear()
        self.transfer_started = None
        self.app.wrist.set_pick_controls(active=False)
