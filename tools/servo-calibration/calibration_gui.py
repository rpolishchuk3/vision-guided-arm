"""Standalone GUI for recording measured joint angles."""

from pathlib import Path
import sys
import tkinter as tk
from tkinter import messagebox, ttk

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from config import motion_config
from gui.joint_controls import JointControlApp
from robot.gripper import (GRIPPER_MOTOR, GripperCalibration, firmware_limit_message, load_gripper_calibration,
                           save_gripper_calibration, suggest_firm)
from robot.joint_calibration import ANGLE_JOINTS, CALIBRATION_PATH, JointCalibration, save_calibrations


GRIPPER_INSTRUCTIONS = (
    "1. Enable motor 6 in the main window at a pulse close to where the jaws are now.\n"
    "2. Optional: step until the jaws are fully open, without pushing against the end stop\n"
    "   (a buzzing servo is stalling). Press Mark wide open.\n"
    "3. Step to the narrowest opening that still lets go of a piece and lifts clear of it.\n"
    "   This is also the approach opening. Press Mark release.\n"
    "4. Hold a piece with its orange cylinder between the jaws. Step toward closed until both\n"
    "   fingers just touch the cylinder. Press Mark touching.\n"
    "5. Press Go to suggested firm grip. Check the piece cannot be pulled out easily and the\n"
    "   servo is not buzzing loudly. Adjust with the step buttons, then press Mark firm grip.\n"
    "6. Optional: remove the piece, step until the jaws are fully closed, Mark fully closed.\n"
    "7. Press Save. grip() and release() use the release, touching and firm grip pulses."
)


class App(JointControlApp):
    def __init__(self, root):
        self.calibration_window = None
        self.gripper_window = None
        super().__init__(root, title='Servo calibration',
                         subtitle='Set PWM and record measured joint angles', size='900x540', minsize=(720, 450))

    def on_disconnected(self):
        self.close_calibration()
        self.close_gripper()

    def add_row_action(self, parent, motor):
        if motor == GRIPPER_MOTOR:
            button = ttk.Button(parent, text='Gripper', command=self.open_gripper)
            button.pack(side='left', padx=(4, 0))
            return button
        if motor not in ANGLE_JOINTS:
            return None
        button = ttk.Button(parent, text='Calibrate', command=lambda: self.open_calibration(motor))
        button.pack(side='left', padx=(4, 0))
        return button

    def open_calibration(self, i):
        if self.calibration_window is not None:
            self.calibration_window.destroy()
        row = self.rows[i]
        if row['degrees']:
            pulse = row['angle_calibration'].angle_to_pwm(row['value'].get())
            self.set_units(i, False, pulse)
        win = self.calibration_window = tk.Toplevel(self.root)
        win.title('Angle calibration | {}'.format(row['name']))
        panel = ttk.Frame(win, padding=12)
        panel.pack(fill='both', expand=True)
        ttk.Label(panel, text='Set PWM in the main window, wait for motion to stop,\n'
                              'then measure the joint angle and record it.').pack(anchor='w')
        live_state = ttk.Label(panel, textvariable=row['state'])
        live_state.pack(anchor='w', pady=4)
        points = tk.Listbox(panel, height=6, exportselection=False)
        points.pack(fill='both', expand=True)
        angle = ttk.Entry(panel)
        angle.pack(fill='x', pady=5)
        ttk.Label(panel, text='Measured angle (°)').pack(anchor='w')
        feedback = tk.StringVar()
        ttk.Label(panel, textvariable=feedback, wraplength=380).pack(anchor='w', pady=5)
        original = self.calibrations.get(i, JointCalibration())
        draft = original.points

        def refresh():
            points.delete(0, 'end')
            for pulse, degrees in draft:
                points.insert('end', '{} us   →   {:g}°'.format(pulse, degrees))
            feedback.set('{} point(s). At least two are required for degree control.'.format(len(draft)))

        def record():
            nonlocal draft
            if self.motion_locked:
                feedback.set('Wait until motion is finished before recording.')
                return
            if row['pulse'] is None or row['busy'] is not False or row['awaiting'] or row['job'] is not None:
                feedback.set('Wait for a confirmed, stationary PWM output before recording.')
                return
            try:
                value = float(angle.get().strip().replace(',', '.'))
                draft = JointCalibration((*draft, (row['pulse'], value)), (row['lo'], row['hi'])).points
            except ValueError as exc:
                feedback.set(str(exc))
                return
            angle.delete(0, 'end')
            refresh()

        def remove():
            nonlocal draft
            selection = points.curselection()
            if selection:
                index = selection[0]
                draft = draft[:index] + draft[index + 1:]
                refresh()

        def save():
            if self.motion_locked:
                feedback.set('Wait until motion is finished before saving.')
                return
            try:
                calibration = JointCalibration(draft, (row['lo'], row['hi']),
                                               extrapolation_pwm=original.extrapolation_pwm)
                if self.calibration_load_error:
                    if not messagebox.askyesno('Replace calibration file',
                                              'Replace the unreadable calibration file?', parent=win):
                        return
                updated = dict(self.calibrations)
                if calibration.points:
                    updated[i] = calibration
                else:
                    updated.pop(i, None)
                save_calibrations(updated)
            except (OSError, ValueError) as exc:
                feedback.set(str(exc))
                return
            if row['degrees']:
                pulse = row['angle_calibration'].angle_to_pwm(row['value'].get())
                self.set_units(i, False, pulse)
            self.calibrations = updated
            self.calibration_load_error = None
            self.update_output(i)
            feedback.set('Saved to ' + CALIBRATION_PATH.name)

        buttons = ttk.Frame(panel)
        buttons.pack(fill='x')
        for label, command in (('Record point', record), ('Remove selected', remove), ('Save', save)):
            ttk.Button(buttons, text=label, command=command).pack(side='left', padx=(0, 5))
        refresh()
        win.protocol('WM_DELETE_WINDOW', self.close_calibration)

    def close_calibration(self):
        if self.calibration_window is not None:
            self.calibration_window.destroy()
            self.calibration_window = None

    def open_gripper(self):
        """Guided window that steps the gripper pulse and records open, touching and firm grip."""

        self.close_gripper()
        row = self.rows[GRIPPER_MOTOR]
        limits = (row['lo'], row['hi'])

        # Gripper pulses are set in microseconds, so leave degree mode if it was on
        if row['degrees'] and row['pulse'] is not None:
            self.set_units(GRIPPER_MOTOR, False, row['pulse'])

        win = self.gripper_window = tk.Toplevel(self.root)
        win.title('Gripper calibration')
        panel = ttk.Frame(win, padding=12)
        panel.pack(fill='both', expand=True)
        ttk.Label(panel, text=GRIPPER_INSTRUCTIONS, justify='left').pack(anchor='w')
        ttk.Label(panel, text='Firmware limits: {} to {} us'.format(limits[0], limits[1])).pack(anchor='w', pady=(6, 0))
        ttk.Label(panel, textvariable=row['state']).pack(anchor='w', pady=4)

        # Start from the values saved last time, if any
        marks = {'wide': None, 'release': None, 'touch': None, 'firm': None, 'closed': None}
        try:
            saved = load_gripper_calibration()
        except (OSError, ValueError, KeyError) as exc:
            saved = None
            self.status.set('Could not read the saved gripper calibration: ' + str(exc))
        if saved is not None:
            marks['wide'] = saved.wide_open_us
            marks['release'] = saved.release_us
            marks['touch'] = saved.touch_us
            marks['firm'] = saved.firm_us
            marks['closed'] = saved.closed_empty_us

        step_text = tk.StringVar(value=str(motion_config.GRIPPER_STEP_US))
        marks_text = tk.StringVar()
        feedback = tk.StringVar()

        def show_marks():
            parts = []
            for key, label in (('wide', 'Wide open'), ('release', 'Release'), ('touch', 'Touching'),
                               ('firm', 'Firm grip'), ('closed', 'Fully closed')):
                value = marks[key]
                if value is None:
                    parts.append('{}: not set'.format(label))
                else:
                    parts.append('{}: {} us'.format(label, value))
            marks_text.set('     '.join(parts))

        def settled_pulse():
            # The confirmed pulse, or None while the gripper is off or still moving
            if self.motion_locked:
                return None
            if row['pulse'] is None:
                return None
            if row['busy'] or row['awaiting'] or row['job'] is not None:
                return None
            return row['pulse']

        def go_to(pulse):
            if not row['enabled']:
                feedback.set('Enable motor 6 in the main window first.')
                return
            if pulse < limits[0] or pulse > limits[1]:
                feedback.set(firmware_limit_message(limits))
                return
            self.show_target(GRIPPER_MOTOR, pulse)
            self.send_joint(self.client.move, GRIPPER_MOTOR, pulse)
            feedback.set('Moving the gripper to {} us.'.format(pulse))

        def step(sign):
            current = settled_pulse()
            if current is None:
                feedback.set('Wait until the gripper is enabled and has stopped moving.')
                return
            try:
                size = int(step_text.get().strip())
            except ValueError:
                feedback.set('The step must be a whole number of microseconds.')
                return
            if size < 1 or size > 100:
                feedback.set('Use a step from 1 to 100 us.')
                return

            target = current + sign * size

            # Stop at the firmware limit and explain how to widen it if the jaws need more travel
            if target < limits[0] or target > limits[1]:
                if current == limits[0] or current == limits[1]:
                    feedback.set('Already at the firmware limit. ' + firmware_limit_message(limits))
                    return

                # Take a shorter step that ends exactly on the limit
                if target < limits[0]:
                    target = limits[0]
                else:
                    target = limits[1]
            go_to(target)

        def mark(key):
            current = settled_pulse()
            if current is None:
                feedback.set('Wait until the gripper is enabled and has stopped moving.')
                return
            marks[key] = current
            show_marks()
            feedback.set('Recorded {} us.'.format(current))

        def go_to_suggested():
            if marks['release'] is None or marks['touch'] is None:
                feedback.set('Mark release and touching first.')
                return
            try:
                pulse, clamped = suggest_firm(marks['release'], marks['touch'], limits)
            except ValueError as exc:
                feedback.set(str(exc))
                return
            go_to(pulse)
            if clamped:
                feedback.set('The suggestion was cut short at the firmware limit. ' + firmware_limit_message(limits))

        def go_to_mark(key):
            if marks[key] is None:
                feedback.set('That pulse is not marked yet.')
                return
            go_to(marks[key])

        def save():
            if marks['release'] is None or marks['touch'] is None or marks['firm'] is None:
                feedback.set('Mark release, touching and firm grip before saving.')
                return
            calibration = GripperCalibration(marks['release'], marks['touch'], marks['firm'],
                                             marks['wide'], marks['closed'])
            try:
                save_gripper_calibration(calibration, limits)
            except (OSError, ValueError) as exc:
                feedback.set(str(exc))
                return
            feedback.set('Saved. Closing direction {}, hold pulse {} us.'.format(
                'increasing pulse' if calibration.direction > 0 else 'decreasing pulse', calibration.hold_us))

        # Step controls
        steps = ttk.Frame(panel)
        steps.pack(fill='x', pady=4)
        ttk.Button(steps, text='- step', command=lambda: step(-1)).pack(side='left')
        ttk.Button(steps, text='+ step', command=lambda: step(1)).pack(side='left', padx=4)
        ttk.Label(steps, text='Step (us)').pack(side='left', padx=(12, 4))
        ttk.Entry(steps, textvariable=step_text, width=5).pack(side='left')

        # Mark the current pulse
        mark_buttons = ttk.Frame(panel)
        mark_buttons.pack(fill='x', pady=4)
        ttk.Button(mark_buttons, text='Mark wide open', command=lambda: mark('wide')).pack(side='left')
        ttk.Button(mark_buttons, text='Mark release', command=lambda: mark('release')).pack(side='left', padx=4)
        ttk.Button(mark_buttons, text='Mark touching', command=lambda: mark('touch')).pack(side='left')
        ttk.Button(mark_buttons, text='Mark firm grip', command=lambda: mark('firm')).pack(side='left', padx=4)
        ttk.Button(mark_buttons, text='Mark fully closed', command=lambda: mark('closed')).pack(side='left')

        # Move to a marked or suggested pulse
        go_buttons = ttk.Frame(panel)
        go_buttons.pack(fill='x', pady=4)
        ttk.Button(go_buttons, text='Go to release', command=lambda: go_to_mark('release')).pack(side='left')
        ttk.Button(go_buttons, text='Go to suggested firm grip', command=go_to_suggested).pack(side='left', padx=4)
        ttk.Button(go_buttons, text='Go to firm grip', command=lambda: go_to_mark('firm')).pack(side='left')

        ttk.Label(panel, textvariable=marks_text).pack(anchor='w', pady=(8, 0))
        ttk.Label(panel, textvariable=feedback, wraplength=520).pack(anchor='w', pady=4)
        ttk.Button(panel, text='Save', command=save).pack(anchor='w')

        show_marks()
        win.protocol('WM_DELETE_WINDOW', self.close_gripper)

    def close_gripper(self):
        if self.gripper_window is not None:
            self.gripper_window.destroy()
            self.gripper_window = None

if __name__ == '__main__':
    root = tk.Tk()
    App(root)
    root.mainloop()
