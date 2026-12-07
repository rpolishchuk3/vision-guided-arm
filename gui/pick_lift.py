"""Run the verified center-cell pickup using the GUI's existing motion controls."""

from enum import Enum, auto

from config import motion_config as cfg
from config import vision_config as vision_cfg
from robot.gripper import GRIPPER_MOTOR
from robot.pick_place import column_heights, solve_pose
from vision.board import arm_to_board, cell_at_board
from vision.wrist_profile import HoverPose, load_wrist_profile


PICK_CELL = (1, 1)
HOVER_Z, PITCH, ROLL = vision_cfg.EMPIRICAL_OVERHEAD_HOVER
OPEN_US = vision_cfg.EMPIRICAL_OVERHEAD_OPEN[0]
LOWER_Z = cfg.PICK_LIFT_LOWER_Z_MM
PICK_Z = cfg.PICK_LIFT_GRASP_Z_MM
GRIP_US = cfg.PICK_LIFT_CLOSE_US


class PickPhase(Enum):
    APPROACH = auto()
    HOVER_ALIGN = auto()
    TILT_ACQUIRE = auto()
    TO_LOWER = auto()
    LOWER_ALIGN = auto()
    TO_PICK = auto()
    GRIP = auto()
    LIFT = auto()


class PickLift:
    def __init__(self, wrist):
        self.wrist = wrist
        self.phase = None
        self.profile = None
        self.pending = None
        self.watchdog = None
        self.expected = None
        self.awaiting_sync = False
        self.column = []
        self.grip_arrived = False
        self.experimental = False

    @property
    def active(self):
        return self.phase is not None

    @property
    def app(self):
        return self.wrist.app

    @staticmethod
    def require_center(xy):
        if cell_at_board(*arm_to_board(*xy)) != PICK_CELL:
            raise ValueError('Pick & Lift is restricted to a grip point in cell 1,1.')

    def require_pose(self, pose, z, *, pitch=PITCH):
        reference = HoverPose((*pose.tcp[:2], z), pitch, ROLL)
        differences = self.wrist.pose_differences(pose, reference)
        if differences:
            raise ValueError('Pick & Lift pose differs from the required pose. ' + ' '.join(differences))

    def current_pose(self, gripper_us):
        start, model, pose = self.wrist.pose()
        if self.expected is not None and self.expected != start:
            raise ValueError('Arm PWM changed between Pick & Lift stages.')
        if self.app.rows[GRIPPER_MOTOR]['pulse'] != gripper_us:
            raise ValueError(f'Pick & Lift requires S6 at {gripper_us} µs for this stage.')
        return start, model, pose

    @property
    def lower_pitch(self):
        return self.profile.lower_alignment.hover.pitch_deg if self.experimental else PITCH

    def start(self, *, experimental=False):
        wrist = self.wrist
        if self.active or wrist.remaining or wrist.wrist_jog is not None:
            return
        try:
            if not self.app.sync_supported:
                raise ValueError('Pick & Lift requires synchronized motion support.')
            cell = wrist.selected_overhead_cell()
            if cell not in (None, PICK_CELL):
                raise ValueError('Select center cell 1,1 for Pick & Lift.')
            start, model, pose = self.current_pose(OPEN_US)
            self.require_pose(pose, HOVER_Z)
            wrist.empirical_approach_height(pose)
            s6 = self.app.rows[GRIPPER_MOTOR]
            if not s6['lo'] <= GRIP_US <= s6['hi']:
                raise ValueError(f'The controller does not allow the {GRIP_US} µs grasp pulse.')
            profile = load_wrist_profile()
            if profile is None or profile.camera != wrist.camera_index():
                raise ValueError('Save Hover and Lower Teach for the selected wrist camera first.')
            for name, alignment, z in (('Hover', profile.alignment, HOVER_Z),
                                       ('Lower', profile.lower_alignment, LOWER_Z)):
                if alignment is None or alignment.pickup_centroid is None or not alignment.matches_kinematics:
                    raise ValueError(f'Save {name} Teach for the current kinematics first.')
                pitch = alignment.hover.pitch_deg if experimental and name == 'Lower' else PITCH
                if abs(pitch - PITCH) > cfg.PICK_TILT_LIMIT_DEG:
                    raise ValueError(f'Teach Lower within {cfg.PICK_TILT_LIMIT_DEG:g}° of Hover pitch.')
                self.require_pose(alignment.hover, z, pitch=pitch)
                if experimental and name == 'Lower':
                    wrist.check_lower_clearance(alignment.hover, 'Lower')
            model.check_table(pose)
            wrist.step_mm()
        except (ImportError, OSError, ValueError) as exc:
            wrist.message.set(f'Pick & Lift blocked. {exc}')
            return

        self.phase = PickPhase.APPROACH
        self.experimental = experimental
        self.profile = profile
        self.expected = start
        wrist.set_pick_controls(active=True)
        self.status('1/7 Hybrid Approach XY to cell 1,1.')
        wrist.start_approach(empirical=True, cell_override=PICK_CELL)

    def status(self, text):
        self.app.client.log.append(f'[Pick & Lift] {text}')
        self.wrist.message.set(f'Pick & Lift: {text}')

    def defer(self, action, delay_ms=0):
        def run():
            self.pending = None
            if self.active:
                try:
                    action()
                except (ImportError, OSError, ValueError) as exc:
                    self.abort(str(exc))

        self.pending = self.wrist.after(delay_ms, run)

    def watch_command(self):
        self.clear_watchdog()
        self.watchdog = self.wrist.after(round(cfg.MOVE_TIMEOUT_S * 1000), self.command_timeout)

    def clear_watchdog(self):
        if self.watchdog is not None:
            self.wrist.after_cancel(self.watchdog)
            self.watchdog = None

    def command_timeout(self):
        self.watchdog = None
        if self.active:
            self.abort('Timed out waiting for the controller to finish.')

    def command_sent(self):
        self.awaiting_sync = True
        self.watch_command()

    def approach_complete(self, target, *, clear_area=None):
        self.require_center(target)
        self.expected = self.wrist.pose()[0]
        if self.experimental:
            self.phase = PickPhase.TILT_ACQUIRE
            self.defer(self.tilt_acquire)
        else:
            self.defer(lambda: self.start_alignment(PickPhase.HOVER_ALIGN, clear_area=clear_area))

    def tilt_acquire(self):
        """Check the wrist after each settled tilt while holding the hover grip point."""
        import cv2
        from vision.viewer import FrameSource

        start, model, pose = self.current_pose(OPEN_US)
        self.require_center(pose.tcp[:2])
        self.require_pose(pose, HOVER_Z, pitch=pose.pitch_deg)
        if abs(pose.pitch_deg - PITCH) > cfg.PICK_TILT_LIMIT_DEG + 1.0:
            raise ValueError('Pitch moved outside the experimental tilt range.')
        camera = self.wrist.camera_index()
        if camera != self.profile.camera:
            raise ValueError('Restore the taught wrist camera before continuing.')
        try:
            if self.wrist.capture is None:
                self.wrist.capture = FrameSource(camera, frame_size=self.profile.frame_size, wrist=True)
            found = self.wrist.observe_wrist_acquisition(camera)
        except (SystemExit, cv2.error) as exc:
            raise ValueError(f'Wrist camera check failed. {exc}') from exc
        if found.kind is not None and found.kind != self.wrist.piece_entry.get():
            raise ValueError('The wrist camera sees the wrong piece at hover.')
        delta = self.lower_pitch - pose.pitch_deg
        if abs(delta) <= 1.0:
            if (found.component is None or found.retry or found.component.clipped
                    or not found.component.reliable_center):
                raise ValueError('The wrist cannot confirm the full orange handle at the taught Lower pitch.')
            self.wrist.release()
            self.start_column(PickPhase.TO_LOWER)
            return

        pitch = pose.pitch_deg + max(-cfg.PICK_TILT_STEP_DEG, min(cfg.PICK_TILT_STEP_DEG, delta))
        solution = solve_pose(model, *pose.tcp, pitch, ROLL, model.pwm_to_angles(start))
        if solution is None or solution.pwm == start:
            raise ValueError(f'No safe hover tilt move at pitch {pitch:.1f}°.')
        end = model.forward_pwm(solution.pwm)
        self.require_center(end.tcp[:2])
        self.require_pose(end, HOVER_Z, pitch=pitch)
        if abs(self.lower_pitch - end.pitch_deg) >= abs(delta):
            raise ValueError('The hover tilt cannot get closer to the taught pitch at this PWM resolution.')
        model.validate_path(start, solution.pwm)
        self.status(f'2/7 Tilting at Hover to {pitch:.1f}°. Wrist sees {found.status}.')
        self.expected = self.wrist.send_xy(start, solution.pwm)

    def start_alignment(self, phase, *, clear_area=None):
        lower = phase == PickPhase.LOWER_ALIGN
        _, _, pose = self.current_pose(OPEN_US)
        self.require_pose(pose, LOWER_Z if lower else HOVER_Z, pitch=self.lower_pitch if lower else PITCH)
        if lower:
            self.require_center(pose.tcp[:2])
            if self.experimental:
                self.wrist.check_lower_clearance(pose, 'Lower')
        self.wrist.activate_height('Lower' if lower else 'Hover', self.profile)
        self.wrist.check_hover(pose)
        self.phase = phase
        self.wrist.begin_xy(pose, clear_area=clear_area)
        self.status('4/7 Lower Align XY.' if lower else '2/7 Hover Align XY.')
        self.wrist.settled_step()

    def alignment_complete(self, message):
        if self.phase not in (PickPhase.HOVER_ALIGN, PickPhase.LOWER_ALIGN):
            raise ValueError('Pick & Lift received an unexpected alignment result.')
        self.status(message)
        self.expected = self.wrist.pose()[0]
        phase = PickPhase.TO_LOWER if self.phase == PickPhase.HOVER_ALIGN else PickPhase.TO_PICK
        self.defer(lambda: self.start_column(phase))

    def start_column(self, phase):
        """Validate the full vertical column before sending its first joint move."""
        z_start, z_end, s6, label = {
            PickPhase.TO_LOWER: (HOVER_Z, LOWER_Z, OPEN_US, f'3/7 Descending to Z {LOWER_Z:g} mm.'),
            PickPhase.TO_PICK: (LOWER_Z, PICK_Z, OPEN_US, f'5/7 Descending to Z {PICK_Z:g} mm.'),
            PickPhase.LIFT: (PICK_Z, HOVER_Z, GRIP_US, f'7/7 Lifting to Z {HOVER_Z:g} mm.'),
        }[phase]
        start, model, pose = self.current_pose(s6)
        pitch = self.lower_pitch
        self.require_pose(pose, z_start, pitch=pitch)
        x, y = pose.tcp[:2]
        self.require_center((x, y))
        heights = column_heights(max(pose.tcp[2], z_end), min(pose.tcp[2], z_end))
        if pose.tcp[2] < z_end:
            heights.reverse()
        successors = []
        for z in heights[1:]:
            solution = solve_pose(model, x, y, z, pitch, ROLL, model.pwm_to_angles(start))
            if solution is None:
                raise ValueError(f'No safe IK solution for the center-cell path at Z {z:.1f} mm.')
            model.validate_path(start, solution.pwm)
            end = model.forward_pwm(solution.pwm)
            self.require_center(end.tcp[:2])
            self.require_pose(end, z, pitch=pitch)
            successors.append(solution.pwm)
            start = solution.pwm
        self.phase = phase
        self.column = successors
        self.status(label)
        self.next_column_move()

    def next_column_move(self):
        s6 = GRIP_US if self.phase == PickPhase.LIFT else OPEN_US
        start, model, pose = self.current_pose(s6)
        self.require_center(pose.tcp[:2])
        if self.column:
            target = self.column.pop(0)
            model.validate_path(start, target)
            self.expected = self.wrist.send_xy(start, target)
        elif self.phase == PickPhase.TO_LOWER:
            self.start_alignment(PickPhase.LOWER_ALIGN)
        elif self.phase == PickPhase.TO_PICK:
            self.close_gripper()
        else:
            self.require_pose(pose, HOVER_Z, pitch=self.lower_pitch)
            if not self.experimental:
                self.wrist.activate_height('Hover', self.profile)
            self.finish(f'Complete at Hover. S6 is holding at {GRIP_US} µs.')

    def sync_event(self, stage):
        """Handle vertical moves here and let the wrist handle its own corrections."""
        if stage == 'moving':
            return False
        if not self.awaiting_sync:
            return True
        self.clear_watchdog()
        self.awaiting_sync = False
        if stage != 'done':
            self.abort(f'Controller stopped or rejected the move ({stage}).')
            return True
        if self.phase == PickPhase.TILT_ACQUIRE:
            self.defer(self.tilt_acquire, vision_cfg.WRIST_XY_POST_SYNC_SETTLE_MS)
            return True
        if self.phase in (PickPhase.TO_LOWER, PickPhase.TO_PICK, PickPhase.LIFT):
            delay = cfg.ARM_SETTLE_S
            if self.phase == PickPhase.TO_LOWER and not self.column:
                delay = vision_cfg.WRIST_XY_POST_SYNC_SETTLE_MS / 1000
            self.defer(self.next_column_move, round(delay * 1000))
            return True
        return False

    def close_gripper(self):
        _, _, pose = self.current_pose(OPEN_US)
        self.require_pose(pose, PICK_Z, pitch=self.lower_pitch)
        self.require_center(pose.tcp[:2])
        row = self.app.rows[GRIPPER_MOTOR]
        if not row['lo'] <= GRIP_US <= row['hi']:
            raise ValueError('The grasp pulse is outside the controller limits.')
        self.phase = PickPhase.GRIP
        self.grip_arrived = False
        self.status(f'6/7 Closing gripper to {GRIP_US} µs.')
        if not self.app.send_joint(self.app.client.move, GRIPPER_MOTOR, GRIP_US, pick=True):
            raise ValueError('Could not send the gripper command.')
        self.watch_command()

    def gripper_event(self, event):
        if self.phase != PickPhase.GRIP or self.grip_arrived or event['busy']:
            return
        if event['pulse'] != GRIP_US:
            self.abort('S6 stopped before reaching the grasp pulse.')
            return
        self.grip_arrived = True
        self.clear_watchdog()
        self.app.sync_slider_targets((GRIPPER_MOTOR,))
        self.defer(lambda: self.start_column(PickPhase.LIFT), round(cfg.GRIP_SETTLE_S * 1000))

    def finish(self, message):
        if not self.active:
            return
        self.clear_watchdog()
        if self.pending is not None:
            self.wrist.after_cancel(self.pending)
            self.pending = None
        self.phase = None
        self.profile = None
        self.expected = None
        self.awaiting_sync = False
        self.experimental = False
        self.column.clear()
        self.wrist.end_wrist_stage(message)
        self.wrist.set_pick_controls(active=False)
        self.status(message)

    def abort(self, message, *, hold=True):
        if not self.active:
            return
        in_motion = self.awaiting_sync or (self.phase == PickPhase.GRIP and not self.grip_arrived)
        self.finish(f'Stopped. {message}')
        if hold and in_motion and self.app.ready:
            self.app.control(hold=True)
