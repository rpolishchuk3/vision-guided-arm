"""Physical game launcher and advanced robot controls."""

import argparse
from pathlib import Path
import sys
import tkinter as tk
from tkinter import ttk

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from gui.cartesian_control import CartesianControl
from gui.game_view import GameView
from gui.joint_controls import JointControlApp
from gui.teach_replay import TeachReplay
from gui.wrist_servo import WristServo
from gui.window_layout import enlarge_and_center
from robot.joint_calibration import ANGLE_JOINTS
from robot.gripper import GRIPPER_MOTOR
from robot.pick_place import verified_park_pose


class App(JointControlApp):
    teach_replay = None

    def __init__(self, root):
        self.await_pose = False
        self.parking = False
        self.syncing = False
        preferred_port = '/dev/ttyACM0' if sys.platform.startswith('linux') else None
        super().__init__(root, title='Robot arm control',
                         subtitle='Joint control in PWM or calibrated degrees', size='960x800', minsize=(800, 720),
                         preferred_port=preferred_port, confirm_connection=False)
        root.after_idle(lambda: enlarge_and_center(root, base_size=(960, 800)))
        self.cartesian = CartesianControl(self.extra_panel, self)
        self.cartesian.pack(fill='x', pady=(0, 12))
        self.wrist = WristServo(self.extra_panel, self)
        self.wrist.pack(fill='x', pady=(0, 12))
        self.teach_replay = TeachReplay(self.extra_panel, self)
        self.teach_replay.pack(fill='x', pady=(0, 8))
        self.park_button = ttk.Button(self.bottom, text='Park & Disable PWM', command=self.park, state='disabled')
        self.park_button.pack(side='left')
        self.copy = ttk.Button(self.bottom, text='Copy current pose', command=self.copy_pose, state='disabled')
        self.copy.pack(side='right')
        ttk.Button(self.bottom, text='Game View', command=self.open_game).pack(side='right', padx=8)

    def open_game(self):
        controller = self.teach_replay.game_controls
        if controller.view is None:
            controller.view = GameView(self, controller)
        controller.view.window.deiconify()
        controller.view.window.lift()
        controller.view.refresh()

    @property
    def park_supported(self):
        return 'park' in self.client.capabilities

    @property
    def sync_supported(self):
        return 'sync' in self.client.capabilities

    @property
    def motion_locked(self):
        return self.parking or self.syncing or self.teach_replay_active

    @property
    def teach_replay_active(self):
        return self.teach_replay is not None and self.teach_replay.active

    @property
    def pick_lift_active(self):
        wrist = getattr(self, 'wrist', None)
        return wrist is not None and wrist.pick_lift.active

    @property
    def external_motion_locked(self):
        return self.motion_locked or self.pick_lift_active

    @property
    def game_locked(self):
        teach = self.teach_replay
        return teach is not None and (teach.game_controls.playing or teach.placement_pending)

    @property
    def manual_motion_locked(self):
        return self.external_motion_locked or self.game_locked

    def on_disconnected(self):
        self.await_pose = False
        self.parking = False
        self.syncing = False
        self.wrist.forget_s1_direction()
        self.wrist.stop('Alignment stopped because the arm disconnected.')
        self.cartesian.invalidate()

    def on_event(self, event):
        kind = event['type']
        teach = self.teach_replay
        if teach is not None and kind == 'disconnected':
            teach.transport_lost(event['message'])
        elif teach is not None and kind == 'hello':
            teach.transport_lost('The controller restarted during Teach & Replay.')
        elif self.game_locked and not self.teach_replay_active:
            if kind == 'error':
                teach.transport_lost(event['message'])
            elif kind == 'state' and event['pulse'] is None:
                teach.transport_lost(f'S{event["motor"]} PWM was disabled during the game.')
        if kind == 'connected' or (kind == 'state' and event['pulse'] is None):
            self.wrist.forget_s1_direction()
            if kind == 'state':
                self.wrist.stop('Wrist motion stopped because PWM was disabled.')
        elif self.pick_lift_active and kind in ('error', 'hello'):
            self.wrist.stop(event['message'] if kind == 'error' else 'The controller restarted.')
        super().on_event(event)
        if self.teach_replay_active and kind in ('state', 'error'):
            teach.motion_event(event)
        if kind == 'state' and self.pick_lift_active and int(event['motor']) == GRIPPER_MOTOR:
            self.wrist.pick_lift.gripper_event(event)

    def send_joint(self, command, i, pulse=None, *, pick=False):
        if self.game_locked or (self.pick_lift_active and not pick):
            return False
        if not self.motion_locked and (i == 1 or pulse is None):
            self.wrist.forget_s1_direction()
        return super().send_joint(command, i, pulse)

    def on_robot_event(self, event):
        kind = event['type']
        if self.teach_replay_active and kind in ('sync', 'pose'):
            self.teach_replay.motion_event(event)
            return
        if kind == 'capability':
            self.on_view_changed()
        elif kind == 'park':
            self.park_event(event['stage'], event['motors'])
        elif kind == 'sync':
            self.sync_event(event['stage'], event['motors'])
            self.wrist.motion_event(event['stage'])
        elif kind == 'pose' and self.await_pose:
            self.await_pose = False
            values = event['current']
            if any(pulse is None for pulse in values.values()):
                self.status.set('Cannot copy a complete pose: enable all joints first.')
                return
            text = 'HOME_POSITION = {\n' + ''.join(f'    {i}: {pulse},\n' for i, pulse in sorted(values.items())) + '}'
            self.root.clipboard_clear()
            self.root.clipboard_append(text)
            self.status.set('Commanded pose copied to clipboard (not measured angles).')

    def on_view_changed(self):
        enabled = self.ready and not self.manual_motion_locked
        self.park_button.config(state='normal' if enabled and self.park_supported else 'disabled')
        self.copy.config(state='normal' if enabled else 'disabled')
        self.cartesian.refresh()
        wrist_locked = self.game_locked or self.teach_replay_active or self.pick_lift_active
        for widget in self.wrist.pick_controls:
            widget.state(['disabled' if wrist_locked else '!disabled'])
        if self.teach_replay is not None:
            self.teach_replay.refresh()

    def set_parking(self, active):
        self.parking = active
        self.update_motion_controls()

    def park(self):
        if not self.park_supported or self.manual_motion_locked:
            return
        try:
            target = verified_park_pose(self.client.park_pose)
            start = self.cartesian.settled_pwm()
            gripper = self.rows[GRIPPER_MOTOR]['pulse']
            if start is None or gripper is None:
                raise ValueError('Wait for all six motors to be enabled and settled.')
            self.cartesian.model().validate_path(start, target[:len(start)])
        except ValueError as exc:
            self.status.set('Parking blocked. ' + str(exc))
            return
        self.clear_pending()
        self.await_pose = False
        if self.client.park((*start, gripper)):
            self.wrist.forget_s1_direction()
            self.wrist.stop('Wrist motion cancelled for parking.')
            self.set_parking(True)
            self.status.set('Requesting parking pose...')

    def sync_slider_targets(self, motors):
        for i in motors:
            row = self.rows[i]
            pulse = row['pulse']
            if pulse is not None:
                try:
                    self.show_target(i, pulse)
                except ValueError:
                    # Hold may stop a joint outside its degree-control range.
                    self.set_units(i, False, pulse)

    def park_event(self, stage, motors):
        if stage == 'moving':
            self.clear_pending()
            for row in self.rows.values():
                row['awaiting'] = False
                row['holding'] = False
            self.set_parking(True)
            self.status.set('Parking: moving to the parking pose.')
        elif stage == 'settling':
            self.sync_slider_targets(self.rows)
            self.status.set('Parking pose commanded. Disabling PWM in 1 second.')
        elif stage in ('done', 'held', 'stopped', 'init', 'invalid', 'busy', 'start', 'preflight'):
            if stage == 'held':
                self.sync_slider_targets(self.rows)
            self.set_parking(False)
            if stage == 'done':
                message = 'Parked. PWM disabled. Servos may still hold torque.'
            elif stage == 'held':
                message = 'Parking cancelled. PWM held at the last commanded pose.'
            elif stage == 'stopped':
                message = 'Parking cancelled. PWM disabled.'
            elif stage == 'busy':
                message = 'Wait for synchronized motion to finish before parking.'
            elif stage == 'start':
                message = 'Parking blocked because the starting pulses changed. Check the arm pose.'
            elif stage == 'preflight':
                message = 'Parking blocked because the ESP32 rejected the verified park pose.'
            else:
                joints = ', '.join('{} ({})'.format(i, self.rows[i]['name']) for i in motors)
                if stage == 'init':
                    message = 'Initialize these motors before parking: ' + joints
                else:
                    message = 'Parking blocked by PWM limits for motors: ' + joints
            self.status.set(message)

    def move_cartesian(self, start, target, *, wrist=False, pick=False):
        if self.motion_locked or self.game_locked or not self.sync_supported or (self.pick_lift_active and not pick):
            return False
        self.clear_pending()
        self.await_pose = False
        if self.client.move_group(start, target):
            if not wrist and start[0] != target[0]:
                self.wrist.forget_s1_direction()
            self.syncing = True
            self.update_motion_controls()
            self.status.set('Requesting synchronized Cartesian motion...')
            return True
        return False

    def sync_event(self, stage, motors):
        if stage == 'moving':
            self.clear_pending()
            self.syncing = True
            self.update_motion_controls()
            self.status.set('Moving to the Cartesian target.')
        elif stage in ('done', 'held', 'stopped', 'busy', 'init', 'limits', 'start'):
            if stage in ('done', 'held'):
                self.sync_slider_targets(ANGLE_JOINTS)
            self.syncing = False
            self.update_motion_controls()
            joints = ', '.join('S{}'.format(i) for i in motors)
            message = {
                'done': 'Cartesian target commanded. See the estimated pose.',
                'held': 'Cartesian move cancelled. PWM held at the last commanded pose.',
                'stopped': 'Cartesian move cancelled. PWM disabled.',
                'busy': 'Controller is busy. Wait for motion to settle.',
                'init': 'Cartesian move blocked. Initialize ' + joints + '.',
                'limits': 'Cartesian move blocked by PWM limits for ' + joints + '.',
                'start': 'Starting command changed on ' + joints + '. Calculate IK again.',
            }[stage]
            self.status.set(message)

    def copy_pose(self):
        if self.manual_motion_locked or self.await_pose:
            return
        self.clear_pending()
        if any(r['busy'] or r['awaiting'] for r in self.rows.values()):
            self.status.set('Wait until all joints finish moving, then copy the pose.'); return
        self.await_pose=self.client.request_pose()

    def control(self, *, hold):
        if not hold:
            self.wrist.forget_s1_direction()
        teach = self.teach_replay
        if teach is not None and (teach.active or teach.placement_pending or teach.game_controls.playing):
            self.teach_replay.stop('Stopped by operator.', hold=hold)
            return
        if self.pick_lift_active:
            self.wrist.stop('Cancelled by the operator.', hold_for_pick=False)
        else:
            self.wrist.stop('Alignment cancelled.')
        super().control(hold=hold)

    def close(self):
        if self.teach_replay is not None:
            self.teach_replay.stop('Application closed.')
            self.teach_replay.game_controls.close_camera()
        if self.pick_lift_active:
            self.control(hold=True)
        else:
            if (self.wrist.remaining or self.wrist.wrist_jog is not None) and self.syncing:
                self.client.hold()
            self.wrist.stop('Alignment cancelled.')
        self.wrist.close_preview()
        super().close()

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--advanced', action='store_true', help='Open the manual controls first.')
    args = parser.parse_args()
    root = tk.Tk()
    app = App(root)
    if not args.advanced:
        root.withdraw()
        root.protocol('WM_DELETE_WINDOW', root.withdraw)
        app.open_game()
    root.mainloop()
