"""Cartesian preview and controls for the desktop GUI."""

import json
import math
import tkinter as tk
from tkinter import ttk

from config.geometry_config import JOINTS, TABLE_CLEARANCE_MM
from robot.kinematic_correction import load_kinematic_correction
from robot.kinematics import ArmKinematics


def parse_pose_json(text):
    """Read X, Y, Z, pitch and optional roll from a pasted JSON object."""

    def unique_fields(pairs):
        fields = dict(pairs)
        if len(fields) != len(pairs):
            raise ValueError('Use each pose field only once.')
        return fields

    try:
        pose = json.loads(text, parse_int=float, object_pairs_hook=unique_fields)
    except json.JSONDecodeError as exc:
        raise ValueError('Use a JSON object such as {"x":139,"y":-30,"z":60,"pitch":-75,"roll":null}.') from exc

    required = ('x', 'y', 'z', 'pitch')
    fields = (*required, 'roll')
    if not isinstance(pose, dict) or not all(field in pose for field in required) or set(pose) - set(fields):
        raise ValueError('Use x, y, z and pitch in the pose object. Roll is optional.')

    values = []
    for field in fields:
        value = pose.get(field)
        if field == 'roll' and value is None:
            values.append(None)
        elif type(value) is not float or not math.isfinite(value):
            raise ValueError(f'Pose field "{field}" must be a finite number.')
        else:
            values.append(value)
    return tuple(values)


class CartesianControl(ttk.LabelFrame):
    def __init__(self, parent, app):
        super().__init__(parent, text='Cartesian Control', padding=8)
        self.app = app
        self.solution = None
        self.preview_start = None
        self.current_pose = None
        self.estimate = tk.StringVar(value='Current estimate unavailable. Connect to load joint limits.')
        self.result = tk.StringVar(value='Enter a target. Leave roll blank to keep the current roll.')
        ttk.Label(self, textvariable=self.estimate).pack(anchor='w')
        fields = ttk.Frame(self)
        fields.pack(fill='x', pady=5)
        self.inputs = []
        for label, default in (('X (mm)', ''), ('Y (mm)', ''), ('Z (mm)', ''),
                               ('Pitch (°)', '0'), ('Roll (°)', '')):
            ttk.Label(fields, text=label).pack(side='left', padx=(0, 3))
            value = tk.StringVar(value=default)
            ttk.Entry(fields, textvariable=value, width=7).pack(side='left', padx=(0, 8))
            self.inputs.append(value)
        self.calculate_button = ttk.Button(fields, text='Calculate IK', command=self.calculate, state='disabled')
        self.calculate_button.pack(side='left')
        self.move_button = ttk.Button(fields, text='Move to Target', command=self.move, state='disabled')
        self.move_button.pack(side='left', padx=(6, 0))
        paste_row = ttk.Frame(self)
        paste_row.pack(fill='x', pady=(0, 5))
        ttk.Label(paste_row, text='Paste pose (JSON)').pack(side='left', padx=(0, 8))
        self.pose_json = tk.StringVar()
        pose_entry = ttk.Entry(paste_row, textvariable=self.pose_json)
        pose_entry.pack(side='left', fill='x', expand=True)
        pose_entry.bind('<Return>', self.calculate)
        ttk.Label(self, textvariable=self.result, wraplength=740).pack(anchor='w')
        ttk.Label(self, text=f'Modeled table clearance: {TABLE_CLEARANCE_MM} mm. Other collisions are unchecked.').pack(anchor='w')
        for value in (*self.inputs, self.pose_json):
            value.trace_add('write', self.invalidate)

    def invalidate(self, *_):
        self.solution = None
        self.preview_start = None
        self.move_button.config(state='disabled')
        self.result.set('Calculate IK to preview the target.')

    def model(self):
        # Use the camera calibration from scripts/calibrate_kinematics.py when it has been saved
        return ArmKinematics(self.app.calibrations,
                             {i: (self.app.rows[i]['lo'], self.app.rows[i]['hi']) for i in JOINTS},
                             load_kinematic_correction())

    def settled_pwm(self):
        if not self.app.ready or self.app.motion_locked:
            return None
        if any(row['busy'] or row['awaiting'] or row['job'] is not None for row in self.app.rows.values()):
            return None
        pwm = tuple(self.app.rows[i]['pulse'] for i in JOINTS)
        return pwm if None not in pwm else None

    def refresh(self):
        self.current_pose = None
        available = self.app.ready and not self.app.manual_motion_locked
        self.calculate_button.config(state='normal' if available else 'disabled')
        start = self.settled_pwm()
        can_move = (available and self.solution and start is not None
                    and start == self.preview_start and self.app.sync_supported)
        self.move_button.config(state='normal' if can_move else 'disabled')
        if start is None:
            if not self.app.ready:
                detail = 'Connect to load joint limits.'
            elif self.app.motion_locked or any(row['busy'] or row['awaiting'] for row in self.app.rows.values()):
                detail = 'Waiting for motion to settle.'
            else:
                detail = 'S1–S5 must have known, settled PWM commands.'
            self.estimate.set('Current estimate unavailable. ' + detail)
            return
        try:
            pose = self.model().forward_pwm(start)
        except ValueError as exc:
            self.estimate.set('Current estimate unavailable. ' + str(exc))
            return
        self.current_pose = pose
        self.estimate.set('Current estimate  X {:.1f}   Y {:.1f}   Z {:.1f} mm   |   Pitch {:.1f}°   Roll {:.1f}°'.format(
            *pose.tcp, pose.pitch_deg, pose.roll_deg))

    def calculate(self, _event=None):
        if not self.app.ready or self.app.manual_motion_locked:
            return
        self.solution = None
        self.preview_start = None
        try:
            pasted = self.pose_json.get().strip()
            if pasted:
                for field, value in zip(self.inputs, parse_pose_json(pasted)):
                    field.set('' if value is None else str(value))
                self.pose_json.set('')
            values = [var.get().strip().replace(',', '.') for var in self.inputs]
            try:
                x, y, z, pitch = map(float, values[:4])
                roll = float(values[4]) if values[4] else None
            except ValueError as exc:
                raise ValueError('Enter numbers for X, Y, Z and pitch. Roll is optional.') from exc
            model = self.model()
            start = self.settled_pwm()
            current = None if start is None else model.pwm_to_angles(start)
            candidates = model.inverse_kinematics(x, y, z, pitch, roll, current=current)
            blocked = []
            for candidate in candidates:
                try:
                    if start is None:
                        model.check_table(model.forward_pwm(candidate.pwm))
                    else:
                        model.validate_path(start, candidate.pwm)
                except ValueError as exc:
                    blocked.append(str(exc))
                else:
                    self.solution = candidate
                    break
            if self.solution is None:
                raise ValueError('No solution passed the table check. ' + blocked[0])
            self.preview_start = start
            angles = model.pwm_to_angles(self.solution.pwm)
            joints = '  |  '.join(f'S{i} {angle:.2f}° / {pulse} µs'
                                  for i, angle, pulse in zip(JOINTS, angles, self.solution.pwm))
            result = f'{self.solution.elbow}: {joints}'
            if start is None:
                result += '\nA settled starting pose is required to check the path.'
            if not self.app.sync_supported:
                result += '\nInstall a bridge with synchronized motion support to move.'
            self.result.set(result)
        except ValueError as exc:
            self.result.set(str(exc))
        self.refresh()

    def move(self):
        start = self.settled_pwm()
        if not self.solution or not self.app.sync_supported or start is None or start != self.preview_start:
            self.result.set('Calculate IK again from the current settled commanded pose.')
            self.refresh()
            return
        try:
            self.model().validate_path(start, self.solution.pwm)
        except ValueError as exc:
            self.result.set('Move blocked. ' + str(exc))
            return
        self.app.move_cartesian(start, self.solution.pwm)
