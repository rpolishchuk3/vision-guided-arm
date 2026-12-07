"""Closed-loop XY alignment at a taught wrist hover pose."""

from dataclasses import dataclass, replace
from enum import Enum
from itertools import product
import math
import tkinter as tk
from tkinter import ttk
from typing import TYPE_CHECKING

from config import motion_config, vision_config as cfg
from config.vision_config import PICKUP_MIN_RADIUS_PX, WRIST_CAMERA_ABOVE_TCP_MM, WRIST_CAMERA_INDEX
from esp32.servo_config import MEASURED_HZ
from robot.pick_place import fingertip_drop_mm
from vision.wrist_profile import (HoverPose, WristAlignment, WristProfile, load_wrist_color, load_wrist_profile,
                                  save_wrist_profile)

if TYPE_CHECKING:
    from vision.pickup import OrangeComponent
    from vision.tracker import BoardTracker
    from vision.viewer import FrameSource


TICKS_PER_US = MEASURED_HZ * 4096 / 1_000_000


def pwm_ticks(pwm):
    return tuple(round(pulse * TICKS_PER_US) for pulse in pwm)


@dataclass
class OverheadRun:
    tracker: 'BoardTracker'
    kind: str
    cell: tuple | None
    origin: HoverPose
    source: 'FrameSource'
    target: tuple | None = None
    moves: int = 0
    tag_retries: int = 0


class S1Direction(Enum):
    UNKNOWN = 0
    LEFT = 1
    RIGHT = -1

    @classmethod
    def from_move(cls, start, target):
        return cls((target[0] > start[0]) - (target[0] < start[0]))


@dataclass(frozen=True)
class BacklashProbe:
    direction: S1Direction
    center: tuple[float, float]
    tangent: tuple[float, float]
    start_xy: tuple[float, float]
    clipped: bool
    bounds: tuple[int, int, int, int]


@dataclass
class WristJog:
    dx: int
    dy: int
    step: float
    teaching: bool
    reference: HoverPose
    finishing: bool = False


class WristServo(ttk.LabelFrame):
    def __init__(self, parent, app):
        super().__init__(parent, text='Wrist alignment', padding=8)
        self.app = app
        self.samples = []
        self.mapping = None
        self.reference = None
        self.xy_reference = None
        self.height_mode = 'Hover'
        self.saved_profile = None
        self.pickup_centroid = None
        self.setup_pickup = None
        self.frame_size = None
        self.capture = None
        self.preview = None
        self.pending = None
        self.expected = None
        self.remaining = 0
        self.approach = None
        self.s1_direction = S1Direction.UNKNOWN
        self.backlash = None
        self.backlash_steps = 0
        self.travel_left = 0.0
        self.best_xy_error = None
        self.observation_retries = 0
        self.xy_confirmation_error = None
        self.s1_confirmation_center = None
        self.wrist_jog = None
        self.teach_origin = None
        self.teach_deltas = []
        self.teach_blocked = False
        self.teach_s1_pwm = None
        self.coarse_min_pixels = cfg.PICKUP_COARSE_MIN_PIXELS
        self.message = tk.StringVar(value='Center the jaws over the handle at hover, then click Teach.')
        self.xy_measurement = tk.StringVar()
        row = ttk.Frame(self)
        row.pack(fill='x')
        self.fields = []
        for label, default in (('Camera', str(WRIST_CAMERA_INDEX)), ('Z rim radius (px)', '')):
            ttk.Label(row, text=label).pack(side='left')
            entry = ttk.Entry(row, width=5)
            entry.insert(0, default)
            entry.pack(side='left', padx=(4, 8))
            self.fields.append(entry)
        ttk.Label(row, text='Lens above grip (mm)').pack(side='left')
        self.offset_entry = ttk.Entry(row, width=6)
        self.offset_entry.insert(0, f'{WRIST_CAMERA_ABOVE_TCP_MM:g}')
        self.offset_entry.pack(side='left', padx=(4, 8))
        ttk.Button(row, text='Preview wrist', command=self.open_preview).pack(side='left')
        ttk.Label(row, text='XY reference').pack(side='left', padx=(10, 4))
        self.height_select = ttk.Combobox(row, values=('Hover', 'Lower'), state='readonly', width=7)
        self.height_select.set(self.height_mode)
        self.height_select.pack(side='left')
        self.height_select.bind('<<ComboboxSelected>>', self.select_height)
        buttons = ttk.Frame(self)
        buttons.pack(fill='x', pady=(4, 0))
        ttk.Label(buttons, text='Step (mm)').pack(side='left')
        self.step_entry = ttk.Entry(buttons, width=5)
        self.step_entry.insert(0, '0.5')
        self.step_entry.pack(side='left', padx=(4, 8))
        for label, action in (
            ('Teach', self.teach),
            ('Jog +X', lambda: self.jog(1, 0)),
            ('Jog −X', lambda: self.jog(-1, 0)),
            ('Jog +Y', lambda: self.jog(0, 1)),
            ('Jog −Y', lambda: self.jog(0, -1)),
            ('Reset', self.reset),
            ('Save', self.save),
            ('Align XY', self.start),
        ):
            ttk.Button(buttons, text=label, command=action).pack(side='left', padx=3)
        overhead = ttk.Frame(self)
        overhead.pack(fill='x', pady=(4, 0))
        ttk.Label(overhead, text='Overhead camera').pack(side='left')
        self.overhead_entry = ttk.Entry(overhead, width=5)
        self.overhead_entry.insert(0, str(cfg.CAMERA_INDEX))
        self.overhead_entry.pack(side='left', padx=(4, 8))
        ttk.Label(overhead, text='Piece').pack(side='left')
        self.piece_entry = ttk.Combobox(overhead, values=('X', 'O'), state='readonly', width=3)
        self.piece_entry.set('X')
        self.piece_entry.pack(side='left', padx=(4, 8))
        ttk.Label(overhead, text='Cell r,c (optional)').pack(side='left')
        self.cell_entry = ttk.Entry(overhead, width=6)
        self.cell_entry.pack(side='left', padx=(4, 8))
        ttk.Button(overhead, text='Approach and align', command=self.start_approach).pack(side='left')
        ttk.Label(self, textvariable=self.message, wraplength=740).pack(anchor='w')
        ttk.Label(self, textvariable=self.xy_measurement, wraplength=740).pack(anchor='w')
        self.load()

    def load(self):
        try:
            profile = load_wrist_profile()
            self.saved_profile = profile
            if profile is None:
                return
            radius = '' if profile.radius is None else str(profile.radius)
            self.setup_pickup = profile.pickup
            camera_fields = (profile.camera, radius)
            for field, value in zip(self.fields + [self.step_entry], (*camera_fields, profile.step_mm)):
                field.delete(0, tk.END)
                field.insert(0, str(value))
            self.offset_entry.delete(0, tk.END)
            self.offset_entry.insert(0, f'{profile.camera_above_tcp_mm:g}')
            self.coarse_min_pixels = profile.coarse_min_pixels
            self.frame_size = profile.frame_size
            self.load_alignment(profile)
        except (OSError, ImportError, ValueError) as exc:
            self.message.set(f'Could not load wrist calibration: {exc}')

    def load_alignment(self, profile):
        alignment = None
        if profile is not None:
            alignment = profile.lower_alignment if self.height_mode == 'Lower' else profile.alignment
        if alignment is None or alignment.pickup_centroid is None:
            self.message.set(f'Center the open jaws over the handle at the {self.height_mode.lower()} pose '
                             'and Teach the orange centroid.')
            return

        import numpy as np

        self.taught_camera = profile.camera
        self.pickup_centroid = alignment.pickup_centroid
        self.reference = alignment.hover
        self.mapping = np.asarray(alignment.mapping)
        self.message.set(self.ready_message('Saved calibration loaded'))

    def select_height(self, _event):
        selected = self.height_select.get()
        if selected == self.height_mode:
            return
        if self.remaining or self.wrist_jog is not None or (self.samples and self.mapping is None):
            self.height_select.set(self.height_mode)
            self.message.set('Finish alignment or complete Teach before switching XY reference.')
            return
        try:
            profile = load_wrist_profile()
            if selected == 'Lower' and (profile is None or profile.alignment is None
                                        or profile.alignment.pickup_centroid is None):
                raise ValueError('Finish hover Teach before teaching a lower XY reference.')
            self.saved_profile = profile
            self.activate_height(selected, profile)
        except (OSError, ImportError, ValueError) as exc:
            self.height_select.set(self.height_mode)
            self.message.set(str(exc))

    def activate_height(self, mode, profile):
        self.reset()
        self.height_mode = mode
        self.height_select.set(mode)
        self.frame_size = None if profile is None else profile.frame_size
        self.load_alignment(profile)

    def ready_message(self, status):
        z = self.reference.tcp[2]
        u, v = self.pickup_centroid
        return (f'{status}. {self.height_mode} pickup reference U {u:.1f}, V {v:.1f} px. '
                f'Align at Z {z:.1f} mm, '
                f'pitch {self.reference.pitch_deg:.1f}°, roll {self.reference.roll_deg:.1f}°. Then click Align XY.')

    def save(self):
        if self.remaining or self.wrist_jog is not None:
            return
        try:
            offset = float(self.offset_entry.get().strip().replace(',', '.'))
            if not math.isfinite(offset):
                raise ValueError('Enter a finite lens-to-grip offset in millimeters.')
            step = self.step_mm()
            min_pixels = self.coarse_min_pixels
            camera = self.camera_index()
            radius = self.z_rim_radius()
            if self.mapping is None:
                saved = load_wrist_profile()
                if saved is None:
                    self.message.set('Save the pickup point in wrist setup or finish Teach first.')
                    return
                if camera != saved.camera:
                    raise ValueError('Finish Teach to save the settings for this wrist camera.')
                saved = replace(saved, radius=radius, step_mm=step, camera_above_tcp_mm=offset,
                                coarse_min_pixels=min_pixels)
                save_wrist_profile(saved)
                self.saved_profile = saved
                self.message.set('Z settings, jog step and minimum orange pixels saved.')
                return
            if camera != self.taught_camera:
                raise ValueError('Wrist camera changed. Restore it or reset and teach again.')
            mapping = tuple(tuple(float(value) for value in row) for row in self.mapping)
            alignment = WristAlignment(self.reference, mapping, self.pickup_centroid)
            pickup = self.setup_pickup
            if pickup is None:
                pickup = tuple(int(value) for value in self.pickup_centroid)
            profile = WristProfile(camera, pickup, radius, self.frame_size, step, alignment, offset,
                                   coarse_min_pixels=min_pixels)
            try:
                previous = load_wrist_profile()
            except ValueError:
                previous = None
            same_camera = (previous is not None and previous.settings[:2] == profile.settings[:2]
                           and previous.frame_size == profile.frame_size)
            if same_camera:
                profile = replace(profile, grasp_radius_px=previous.grasp_radius_px)
            if self.height_mode == 'Lower':
                if not same_camera or previous.alignment is None or previous.alignment.pickup_centroid is None:
                    raise ValueError('Restore the saved hover camera and resolution before saving lower Teach.')
                profile = replace(profile, alignment=previous.alignment, lower_alignment=alignment)
            elif same_camera and previous.alignment == alignment:
                profile = replace(profile, lower_alignment=previous.lower_alignment)
            save_wrist_profile(profile)
            self.saved_profile = profile
            self.setup_pickup = pickup
            self.message.set(self.ready_message('Calibration ready and saved'))
        except (OSError, ValueError) as exc:
            self.message.set(f'Could not save wrist settings: {exc}')

    def camera_index(self):
        camera = int(self.fields[0].get())
        if camera < 0:
            raise ValueError('Use a nonnegative wrist camera index.')
        return camera

    def z_rim_radius(self):
        radius_text = self.fields[1].get().strip().replace(',', '.')
        radius = float(radius_text) if radius_text else None
        if radius is not None and not (math.isfinite(radius) and radius >= PICKUP_MIN_RADIUS_PX):
            raise ValueError(f'Enter a Z rim radius of at least {PICKUP_MIN_RADIUS_PX} pixels, or leave it empty.')
        if radius is not None and self.frame_size is not None and radius > min(self.frame_size) / 2:
            raise ValueError('Z rim radius is too large for the wrist frame.')
        return radius

    def step_mm(self):
        step = float(self.step_entry.get().strip().replace(',', '.'))
        if not 0 < step <= 2.0:
            raise ValueError('Enter a step greater than zero and at most 2 mm.')
        return step

    def open_preview(self):
        if self.remaining or self.wrist_jog is not None:
            self.message.set('Wait for wrist motion to finish before opening the preview.')
            return
        if self.preview is not None:
            self.preview.lift()
            return
        try:
            from gui.wrist_preview import WristPreview

            self.preview = WristPreview(self, self.camera_index())
        except (ImportError, OSError, ValueError, SystemExit, tk.TclError) as exc:
            self.message.set(str(exc))

    def close_preview(self):
        if self.preview is not None:
            preview = self.preview
            self.preview = None
            preview.close()

    def observe(self, camera, *, allow_coarse=False):
        import cv2

        from gui.wrist_preview import xy_measurement_text
        from vision.pickup import OrangeTargetUnavailable, WristCentroidWindow, largest_orange_component, wrist_xy_mask
        from vision.viewer import FrameSource

        if self.preview is not None and self.preview.camera != camera:
            raise ValueError('Wrist settings changed. Reopen Preview wrist before teaching.')
        history = WristCentroidWindow()
        try:
            if self.preview is not None:
                source = self.preview.source
                color = self.preview.color
            else:
                color = load_wrist_color(camera)
                if self.capture is None:
                    self.capture = FrameSource(camera, frame_size=self.frame_size, wrist=True)
                source = self.capture
            # Discard buffered frames from before the hardware settled.
            for _ in range(cfg.WRIST_SETTLE_DISCARD_FRAMES):
                source.read()
            for _ in range(cfg.PICKUP_SAMPLE_FRAMES):
                frame = source.read()
                frame_size = self.validate_wrist_frame(frame, self.pickup_centroid)
                mask = wrist_xy_mask(frame, color=color)
                history.add(*largest_orange_component(mask, self.coarse_min_pixels))
        except (OSError, SystemExit, cv2.error) as exc:
            raise ValueError(str(exc)) from exc
        self.xy_measurement.set(xy_measurement_text(history, self.pickup_centroid))
        center = history.stable_center()
        if history.component.clipped and not allow_coarse:
            raise OrangeTargetUnavailable('Show the whole orange handle before Teach.')
        self.frame_size = frame_size
        return replace(history.component, center=center)

    def validate_wrist_frame(self, frame, pickup):
        frame_size = frame.shape[1], frame.shape[0]
        if self.frame_size is not None and self.frame_size != frame_size:
            raise ValueError('Wrist resolution changed. Restore the saved resolution or reset and teach again.')
        if pickup is not None and (pickup[0] >= frame_size[0] or pickup[1] >= frame_size[1]):
            raise ValueError('Pickup pixel is outside the wrist frame.')
        return frame_size

    def release(self):
        if self.capture is not None:
            self.capture.close()
            self.capture = None

    def release_overhead(self):
        if self.approach is not None:
            approach = self.approach
            self.approach = None
            approach.source.close()

    def stop(self, message):
        if self.pending is not None:
            self.after_cancel(self.pending)
            self.pending = None
        if self.remaining or self.wrist_jog is not None:
            self.message.set(message)
        if self.wrist_jog is not None and self.wrist_jog.teaching:
            self.teach_blocked = True
        if (self.backlash is not None or self.s1_confirmation_center is not None
                or (self.expected is not None and self.app.syncing)):
            self.forget_s1_direction()
        self.backlash = None
        self.wrist_jog = None
        self.remaining = 0
        self.expected = None
        self.xy_reference = None
        self.xy_confirmation_error = None
        self.s1_confirmation_center = None
        self.release_overhead()
        self.release()

    def reset(self):
        if self.remaining or self.wrist_jog is not None:
            return
        self.samples.clear()
        self.teach_deltas.clear()
        self.teach_origin = None
        self.teach_blocked = False
        self.teach_s1_pwm = None
        self.mapping = None
        self.reference = None
        self.pickup_centroid = None
        self.frame_size = None
        self.xy_measurement.set('')
        if self.preview is not None:
            self.preview.clear_samples()
        self.message.set(f'Center the jaws over the handle at the {self.height_mode.lower()} pose, '
                         'then click Teach. Finish with an X jog and a Y jog.')

    def pose(self):
        control = self.app.cartesian
        start = control.settled_pwm()
        if start is None:
            raise ValueError('Wait for a settled arm pose with S1–S5 enabled.')
        model = control.model()
        return start, model, model.forward_pwm(start)

    def check_hover(self, pose):
        self.check_lower_clearance(pose)
        differences = self.pose_differences(pose, self.reference)
        if differences:
            raise ValueError('Pose differs from Teach. ' + ' '.join(differences))

    def approach_hover_height(self, pose):
        model_z, pitch, roll, measured_z = cfg.APPROACH_HOVER_HEIGHT_REFERENCE
        reference = HoverPose((0.0, 0.0, model_z), pitch, roll)
        if self.pose_differences(pose, reference):
            return pose.tcp[2]
        return measured_z + (pose.tcp[2] - model_z)

    def local_reference(self, pose):
        return replace(self.reference, tcp=(*pose.tcp[:2], self.reference.tcp[2]))

    def mapping_at(self, xy, model):
        """Rotate the taught pixel-to-arm XY mapping with the wrist camera's base heading."""
        import numpy as np

        taught_xy = self.reference.tcp[:2]
        if xy == taught_xy:
            return self.mapping

        def heading(point):
            x, y = point
            # The grip point is beside the arm plane. Recover the forward plane heading.
            reach = math.sqrt(max(0.0, x * x + y * y - model.lateral_mm**2))
            return math.atan2(y, x) + math.atan2(model.lateral_mm, reach)

        turn = heading(xy) - heading(taught_xy)
        cos_turn, sin_turn = math.cos(turn), math.sin(turn)
        return self.mapping @ np.array(((cos_turn, sin_turn), (-sin_turn, cos_turn)))

    @staticmethod
    def pose_differences(pose, reference):
        axes = (
            ('Z', pose.tcp[2], reference.tcp[2], ' mm'),
            ('Pitch', pose.pitch_deg, reference.pitch_deg, '°'),
            ('Roll', pose.roll_deg, reference.roll_deg, '°'),
        )
        return [
            f'{axis} now {current:.2f}{unit}, taught {taught:.2f}{unit}.'
            for axis, current, taught, unit in axes if abs(current - taught) > 1.0
        ]

    def check_lower_clearance(self, pose, mode=None):
        if (mode or self.height_mode) == 'Lower':
            tip_z = (pose.tcp[2] - motion_config.GRIP_POINT_TO_FINGERTIP_MM
                     - fingertip_drop_mm(pose.pitch_deg, pose.roll_deg))
            if tip_z <= motion_config.HANDLE_TOP_MM:
                raise ValueError('Raise the open jaws above the handle before lower XY alignment.')

    def other_alignment_at_pose(self, pose):
        profile = self.saved_profile
        mode = 'Lower' if self.height_mode == 'Hover' else 'Hover'
        if profile is None or self.camera_index() != profile.camera:
            return None
        alignment = profile.lower_alignment if mode == 'Lower' else profile.alignment
        if alignment is None or alignment.pickup_centroid is None or self.pose_differences(pose, alignment.hover):
            return None
        self.check_lower_clearance(pose, mode)
        return mode, alignment

    def preview_reference(self):
        if self.reference is None:
            return None, ''
        if self.camera_index() != self.taught_camera:
            return None, 'Restore the camera used for Teach before aligning XY.'
        pose = self.app.cartesian.current_pose
        if pose is None:
            return None, 'XY correction needs a known, settled arm pose.'
        try:
            if (not self.remaining and self.wrist_jog is None and self.mapping is not None
                    and self.pose_differences(pose, self.reference)):
                other = self.other_alignment_at_pose(pose)
                if other is not None:
                    _, alignment = other
                    return alignment.pickup_centroid, ''
            self.check_hover(pose)
        except ValueError as exc:
            return None, str(exc)
        return self.pickup_centroid, ''

    def jog(self, dx, dy):
        if self.remaining or self.wrist_jog is not None:
            return
        if not self.app.sync_supported:
            self.message.set('Jog requires an ESP32 bridge with synchronized motion support.')
            return
        try:
            start, model, pose = self.pose()
            self.check_lower_clearance(pose)
            teaching = bool(self.samples) and self.mapping is None
            assisted = teaching or self.mapping is not None
            reference = pose
            if assisted:
                if self.camera_index() != self.taught_camera:
                    raise ValueError('Wrist camera changed. Reset and teach again.')
                self.check_hover(pose)
                reference = self.reference if teaching else self.local_reference(pose)
            if teaching:
                self.teach_blocked = True
            x, y = pose.tcp[:2]
            step = self.step_mm()
            target = self.xy_target(start, model, x + dx * step, y + dy * step, reference)
            direction = S1Direction.from_move(start, target)
            if assisted and self.needs_backlash_probe(direction):
                handle = self.observe(self.camera_index())
                self.start_backlash_probe(direction, pose, handle)
                self.backlash_steps = 0
                self.travel_left = cfg.WRIST_XY_RANGE_MM
                self.wrist_jog = WristJog(dx, dy, step, teaching, reference)
                self.probe_s1(start, model, pose, step, reference)
                return
            self.send_xy(start, target, tracked=assisted)
            if teaching:
                self.teach_blocked = False
            self.message.set('Wait for the arm to stop. Check that the orange center is in view.')
        except (ImportError, ValueError) as exc:
            if self.wrist_jog is not None:
                self.stop(str(exc))
                return
            self.release()
            self.message.set(str(exc))

    def move_xy(self, start, model, x, y, reference, *, range_mm=cfg.WRIST_XY_RANGE_MM):
        target = self.xy_target(start, model, x, y, reference, range_mm=range_mm)
        return self.send_xy(start, target)

    def xy_target(self, start, model, x, y, reference, *, range_mm=cfg.WRIST_XY_RANGE_MM, keep_base=False):
        if math.dist((x, y), reference.tcp[:2]) > range_mm:
            raise ValueError('Move would exceed the XY range for this run.')
        candidates = model.inverse_kinematics(
            x, y, reference.tcp[2], reference.pitch_deg, reference.roll_deg,
            current=model.pwm_to_angles(start))
        for candidate in candidates:
            if candidate.pwm == start or (keep_base and candidate.pwm[0] != start[0]):
                continue
            try:
                model.validate_path(start, candidate.pwm)
                if self.height_mode == 'Lower':
                    self.check_lower_clearance(model.forward_pwm(candidate.pwm))
            except ValueError:
                continue
            return candidate.pwm
        raise ValueError('No valid move at the current pose and servo resolution.')

    def reach_only_target(self, start, model, pose, reference, delta, mapping):
        """Keep S1 fixed when the reach correction is visible and the base correction is tiny."""
        import numpy as np

        reach_delta = self.project_along_reach(start, model, delta)
        reach_pixels = np.linalg.solve(mapping.T, reach_delta)
        base_pixels = np.linalg.solve(mapping.T, delta - reach_delta)
        if (math.hypot(*base_pixels) > cfg.PICKUP_CENTER_JITTER_PX
                or math.hypot(*reach_pixels) <= cfg.PICKUP_CENTER_JITTER_PX):
            return None
        x, y = pose.tcp[:2] + reach_delta
        try:
            return self.xy_target(start, model, x, y, reference, keep_base=True)
        except ValueError:
            return None

    @staticmethod
    def project_along_reach(start, model, delta):
        import numpy as np

        yaw = math.radians(model.pwm_to_angles(start)[0])
        reach_axis = np.array((math.cos(yaw), math.sin(yaw)))
        return reach_axis * np.dot(delta, reach_axis)

    def fine_xy_target(self, start, end, model, pose, reference, delta, step):
        """Verify that a fine, fixed-base correction advances after PWM rounding."""
        def effective_pwm(pwm):
            return tuple(tick / TICKS_PER_US for tick in pwm_ticks(pwm))

        effective_start = effective_pwm(start)
        origin = model.forward_pwm(effective_start).tcp[:2]
        reach_delta = self.project_along_reach(start, model, delta)
        reach = math.hypot(*reach_delta)

        def advances(pwm):
            effective_end = effective_pwm(pwm)
            if effective_end == effective_start:
                return False
            try:
                end_pose = model.forward_pwm(effective_end)
                dx, dy = (target - current for target, current in zip(end_pose.tcp[:2], origin))
                progress = (dx * reach_delta[0] + dy * reach_delta[1]) / reach
                if not 0.0 < progress < 4.0 * reach or math.hypot(dx, dy) > step + 1e-8:
                    return False
                model.validate_path(effective_start, effective_end)
                self.check_lower_clearance(end_pose)
            except ValueError:
                return False
            return True

        if reach > 1e-8 and advances(end):
            return end
        # Try the full requested reach correction within the same step limit.
        if reach <= 1e-8:
            raise ValueError('Remaining XY correction is too small for a valid move with S1 fixed.')
        x, y = pose.tcp[:2] + reach_delta * min(2.0, step / reach)
        try:
            end = self.xy_target(start, model, x, y, reference, keep_base=True)
        except ValueError as exc:
            raise ValueError('Remaining XY correction is too small for a valid move with S1 fixed.') from exc
        if effective_pwm(end) == effective_start:
            raise ValueError('Remaining XY correction is below the PWM resolution with S1 fixed.')
        if not advances(end):
            raise ValueError('PWM rounding prevents a forward XY correction within the step limit.')
        return end

    def nearby_reach_target(self, start, model, pose, reference, pixel_error, mapping, step):
        """Find a small, improving hardware move when the nominal IK rounds poorly."""
        import numpy as np

        ticks = pwm_ticks(start)
        effective_start = tuple(tick / TICKS_PER_US for tick in ticks)
        try:
            origin = model.forward_pwm(effective_start)
        except ValueError:
            return None
        error = math.hypot(*pixel_error)
        xy_to_pixel = np.linalg.inv(mapping)
        options = []
        for changes in product(*(range(-radius, radius + 1) for radius in cfg.WRIST_XY_FINE_TICK_RADIUS)):
            if not any(changes):
                continue
            shoulder, elbow, pitch = (tick + change for tick, change in zip(ticks[1:4], changes))
            trial = (ticks[0], shoulder, elbow, pitch, ticks[4])
            effective_end = tuple(tick / TICKS_PER_US for tick in trial)
            try:
                end_pose = model.forward_pwm(effective_end)
                if self.pose_differences(end_pose, origin):
                    continue
                motion = np.subtract(end_pose.tcp[:2], origin.tcp[:2])
                if math.hypot(*motion) > step + 1e-8:
                    continue
                if math.dist(pose.tcp[:2] + motion, reference.tcp[:2]) > cfg.WRIST_XY_RANGE_MM:
                    continue
                predicted_error = math.hypot(*(pixel_error - motion @ xy_to_pixel))
                if predicted_error >= error - cfg.PICKUP_CENTER_JITTER_PX / 2:
                    continue
                model.validate_path(effective_start, effective_end)
                self.check_lower_clearance(end_pose)
            except ValueError:
                continue
            options.append((predicted_error, sum(map(abs, changes)), trial))

        for _, _, trial in sorted(options):
            # Several integer pulse commands can represent the same hardware tick.
            # Pick one that also preserves the commanded hover and travel checks.
            pulse_choices = []
            for tick, current in zip(trial[1:4], start[1:4]):
                lo = math.ceil((tick - 0.5) / TICKS_PER_US)
                hi = math.floor((tick + 0.5) / TICKS_PER_US)
                choices = [pulse for pulse in range(lo, hi + 1) if round(pulse * TICKS_PER_US) == tick]
                pulse_choices.append(sorted(choices, key=lambda pulse: abs(pulse - current)))
            for pulses in product(*pulse_choices):
                candidate = (start[0], *pulses, start[4])
                try:
                    end_pose = model.forward_pwm(candidate)
                    if self.pose_differences(end_pose, reference):
                        continue
                    if math.dist(end_pose.tcp[:2], pose.tcp[:2]) > step + 1e-8:
                        continue
                    if math.dist(end_pose.tcp[:2], reference.tcp[:2]) > cfg.WRIST_XY_RANGE_MM:
                        continue
                    model.validate_path(start, candidate)
                    self.check_lower_clearance(end_pose)
                except ValueError:
                    continue
                return candidate
        return None

    def send_xy(self, start, target, *, tracked=False):
        self.app.move_cartesian(start, target, wrist=tracked)
        if not self.app.syncing:
            raise ValueError('Controller did not accept the move.')
        if self.preview is not None:
            self.preview.clear_samples()
        return target

    def forget_s1_direction(self):
        self.s1_direction = S1Direction.UNKNOWN

    def needs_backlash_probe(self, direction):
        return direction != S1Direction.UNKNOWN and direction != self.s1_direction

    def start_backlash_probe(self, direction, pose, handle):
        x, y = pose.tcp[:2]
        radius = math.hypot(x, y)
        if radius == 0:
            raise ValueError('Cannot verify S1 motion on the base axis.')
        tangent = (-y * direction.value / radius, x * direction.value / radius)
        self.forget_s1_direction()
        self.backlash = BacklashProbe(direction, handle.center, tangent, (float(x), float(y)),
                                      handle.clipped, handle.bounds)

    def confirm_backlash_probe(self, handle, model):
        from vision.pickup import overlapping_bounds

        probe = self.backlash
        if handle.clipped != probe.clipped or not overlapping_bounds(probe.bounds, handle.bounds):
            raise ValueError('Orange target changed during S1 backlash compensation.')
        delta = tuple(a - b for a, b in zip(handle.center, probe.center))
        if math.hypot(*delta) <= cfg.PICKUP_CENTER_JITTER_PX:
            return False
        if self.mapping is not None:
            import numpy as np

            mapping = self.mapping_at(probe.start_xy, model)
            image_direction = np.linalg.solve(mapping.T, probe.tangent)
            projection = sum(a * b for a, b in zip(delta, image_direction)) / math.hypot(*image_direction)
            if projection < -cfg.PICKUP_CENTER_JITTER_PX:
                raise ValueError('Orange centroid moved opposite the expected S1 direction. Check Teach.')
            if projection <= cfg.PICKUP_CENTER_JITTER_PX:
                return False
        self.s1_direction = probe.direction
        self.backlash = None
        return True

    def spend_xy_travel(self, start, target, model, pose):
        end = model.forward_pwm(target)
        distance = math.dist(pose.tcp[:2], end.tcp[:2])
        if distance > self.travel_left + 1e-8:
            raise ValueError(f'XY travel limit reached ({self.backlash_steps} S1 backlash steps).')
        self.expected = self.send_xy(start, target, tracked=True)
        if self.wrist_jog is None:
            move = 'S1 backlash probe' if self.backlash is not None else 'correction'
            self.app.client.log.append(f'[Wrist XY] Commanded {move}. PWM {start} -> {target} µs.')
        self.travel_left -= distance

    def probe_s1(self, start, model, pose, step, reference, *, target_base=None):
        probe = self.backlash
        limit = min(cfg.WRIST_BACKLASH_PROBE_MM, step, self.travel_left)
        radius = math.hypot(*pose.tcp[:2])
        if radius == 0 or limit <= 1e-8:
            raise ValueError(f'S1 movement unconfirmed at the XY travel limit ({self.backlash_steps} backlash steps).')
        angles = list(model.pwm_to_angles(start))
        angles[0] += probe.direction.value * math.degrees(limit / radius)
        base = model.angles_to_pwm(angles)[0]
        if target_base is not None and probe.direction.value * (base - target_base) > 0:
            base = target_base
        # PWM rounding can put the end of the arc just beyond the allowed step.
        while probe.direction.value * (base - start[0]) > 0:
            target = (base, *start[1:])
            end = model.forward_pwm(target)
            if math.dist(pose.tcp[:2], end.tcp[:2]) <= limit + 1e-8:
                if math.dist(end.tcp[:2], reference.tcp[:2]) > cfg.WRIST_XY_RANGE_MM:
                    raise ValueError('S1 backlash step would exceed the local XY range.')
                model.validate_path(start, target)
                self.spend_xy_travel(start, target, model, pose)
                self.backlash_steps += 1
                self.message.set(f'S1 {probe.direction.name} backlash step {self.backlash_steps}. Checking centroid movement.')
                return
            base -= probe.direction.value
        raise ValueError(f'S1 movement unconfirmed within the remaining travel and PWM resolution ({self.backlash_steps} backlash steps).')

    def continue_wrist_jog(self):
        self.pending = None
        jog = self.wrist_jog
        try:
            start, model, pose = self.pose()
            self.check_hover(pose)
            if start != self.expected or self.camera_index() != self.taught_camera:
                raise ValueError('Arm command or camera changed during the wrist jog.')
            handle = self.observe(self.taught_camera)
            if jog.finishing:
                self.finish_wrist_jog(jog, handle)
                return
            probe = self.backlash
            if not self.confirm_backlash_probe(handle, model):
                self.probe_s1(start, model, pose, jog.step, jog.reference)
                return
            # Measure the requested Teach jog from the pose after the backlash is taken up.
            if jog.teaching:
                self.teach_origin = (pose, handle.center)
            x, y = pose.tcp[:2]
            remaining_xy = [jog.dx * jog.step, jog.dy * jog.step]
            if self.mapping is not None:
                import numpy as np

                pixel_delta = np.asarray(handle.center) - np.asarray(probe.center)
                observed_xy = pixel_delta @ self.mapping_at(probe.start_xy, model)
                requested_length = math.hypot(*remaining_xy)
                if requested_length > 0:
                    direction = np.asarray(remaining_xy) / requested_length
                    progress = max(0.0, float(np.dot(observed_xy, direction)))
                    commanded_probe_distance = math.dist(probe.start_xy, pose.tcp[:2])
                    progress = min(progress, jog.step, commanded_probe_distance)
                    remaining_xy = list(np.asarray(remaining_xy) - direction * progress)
            if math.hypot(*remaining_xy) <= 0.05:
                self.finish_wrist_jog(jog, handle)
                return
            target = self.xy_target(start, model, x + remaining_xy[0], y + remaining_xy[1], jog.reference)
            direction = S1Direction.from_move(start, target)
            if self.needs_backlash_probe(direction):
                raise ValueError('The jog changed S1 direction after backlash compensation. Retry the jog.')
            self.spend_xy_travel(start, target, model, pose)
            jog.finishing = True
        except (ImportError, ValueError) as exc:
            self.stop(str(exc))

    def finish_wrist_jog(self, jog, handle):
        if jog.teaching and math.dist(handle.center, self.teach_origin[1]) < cfg.PICKUP_CENTER_JITTER_PX:
            raise ValueError('Teach jog produced too little centroid movement after S1 backlash compensation.')
        self.wrist_jog = None
        self.teach_blocked = False
        self.expected = None
        self.release()
        next_action = ' Click Teach.' if jog.teaching else ''
        self.message.set(f'Jog complete after {self.backlash_steps} S1 backlash steps.{next_action}')

    def teach(self):
        if self.remaining or self.wrist_jog is not None:
            return
        if self.mapping is not None:
            self.message.set('Reset before teaching a new alignment.')
            return
        try:
            import numpy as np

            camera = self.camera_index()
            start, _, pose = self.pose()
            self.check_lower_clearance(pose)
            if self.samples:
                if camera != self.taught_camera:
                    raise ValueError('Reset after changing the wrist camera.')
                self.check_hover(pose)
                if self.teach_blocked or (start[0] != self.teach_s1_pwm and self.s1_direction == S1Direction.UNKNOWN):
                    raise ValueError('S1 movement is unconfirmed. Use a supervised Teach jog before recording this point.')
            center = self.observe(camera).center
            deltas = self.teach_deltas
            if not self.samples:
                self.reference = HoverPose(pose.tcp, pose.pitch_deg, pose.roll_deg)
                self.pickup_centroid = center
            else:
                origin_pose, origin_center = self.teach_origin or self.samples[-1]
                xy_step = tuple(a - b for a, b in zip(pose.tcp[:2], origin_pose.tcp[:2]))
                pixel_step = tuple(a - b for a, b in zip(center, origin_center))
                if math.hypot(*pixel_step) < cfg.PICKUP_CENTER_JITTER_PX:
                    raise ValueError('Teach needs visible centroid movement from the last verified pose. Jog again.')
                deltas = deltas + [(xy_step, pixel_step)]
            samples = self.samples + [(pose, center)]
            if len(samples) == 3:
                xy_delta = np.array([delta[0] for delta in deltas])
                pixel_delta = np.array([delta[1] for delta in deltas])
                if (min(np.linalg.svd(xy_delta, compute_uv=False)) < 0.1
                        or np.linalg.cond(xy_delta) > 10.0
                        or min(np.linalg.svd(pixel_delta, compute_uv=False)) < 3.0
                        or np.linalg.cond(pixel_delta) > 10.0):
                    raise ValueError('Teach two distinct directions with visible pixel movement.')
                self.mapping = np.linalg.solve(pixel_delta, xy_delta)
            self.samples = samples
            self.teach_deltas = deltas
            self.teach_origin = None
            self.teach_s1_pwm = start[0]
            self.taught_camera = camera
            self.app.client.log.append(f'[Teach] {self.height_mode} point {len(samples)}/3 recorded.')
            if self.mapping is not None:
                self.save()
            elif len(samples) == 1:
                self.message.set('Teach 1/3 recorded. Jog in X, wait for it to finish, then click Teach.')
            else:
                self.message.set('Teach 2/3 recorded. Jog in Y, wait for it to finish, then click Teach.')
        except (ImportError, ValueError) as exc:
            self.app.client.log.append(f'[Teach] Point {len(self.samples) + 1}/3 rejected. {exc}')
            self.message.set(str(exc))
        finally:
            self.release()

    def start(self):
        if self.remaining or self.wrist_jog is not None:
            return
        if self.mapping is None or not self.app.sync_supported:
            self.message.set('Teach alignment first and connect a bridge with synchronized motion.')
            return
        try:
            _, _, pose = self.pose()
            if self.pose_differences(pose, self.reference):
                other = self.other_alignment_at_pose(pose)
                if other is not None:
                    mode, _ = other
                    self.activate_height(mode, self.saved_profile)
            self.check_hover(pose)
            self.begin_xy(pose)
        except (ImportError, ValueError) as exc:
            self.message.set(str(exc))
            return
        self.step()

    def begin_xy(self, pose):
        self.travel_left = min(cfg.WRIST_XY_RANGE_MM, cfg.WRIST_XY_MAX_MOVES * self.step_mm())
        self.xy_reference = self.local_reference(pose)
        self.backlash_steps = 0
        self.best_xy_error = None
        self.observation_retries = 0
        self.xy_confirmation_error = None
        self.s1_confirmation_center = None
        self.remaining = cfg.WRIST_XY_MAX_MOVES + 1
        self.expected = None

    def start_approach(self):
        if self.remaining or self.wrist_jog is not None:
            return
        if self.height_mode != 'Hover':
            self.message.set('Select the Hover XY reference before the overhead approach.')
            return
        if self.mapping is None:
            message = (f'Hover Teach incomplete ({len(self.samples)}/3). '
                       'Load a saved Hover reference or finish Hover Teach before starting the approach.')
            self.app.client.log.append(f'[Overhead] {message}')
            self.message.set(message)
            return
        if not self.app.sync_supported:
            message = 'Approach requires an ESP32 bridge with synchronized motion support.'
            self.app.client.log.append(f'[Overhead] {message}')
            self.message.set(message)
            return
        self.remaining = cfg.APPROACH_MAX_MOVES + 1
        try:
            from vision.board import load_layout
            from vision.tracker import BoardTracker
            from vision.viewer import FrameSource

            if self.camera_index() != self.taught_camera:
                raise ValueError('Restore the taught wrist camera before approaching.')
            camera = int(self.overhead_entry.get())
            if camera < 0 or camera == self.taught_camera:
                raise ValueError('Choose a different index for the overhead camera.')
            text = self.cell_entry.get().strip()
            cell = None
            if text:
                row, col = map(int, text.split(','))
                if not all(0 <= value < cfg.GRID_CELLS for value in (row, col)):
                    raise ValueError('Enter a zero-based board cell as row,column.')
                cell = row, col
            pose = self.pose()[2]
            self.check_hover(pose)
            origin = HoverPose(pose.tcp, pose.pitch_deg, pose.roll_deg)
            tracker = BoardTracker(load_layout())
            self.close_preview()
            self.approach = OverheadRun(tracker, self.piece_entry.get(), cell, origin, FrameSource(camera))
        except (ImportError, OSError, ValueError, SystemExit) as exc:
            self.stop(str(exc))
            return
        self.approach_step()

    def try_wrist_handoff(self, pose):
        from vision.pickup import OrangeTargetUnavailable

        camera = self.camera_index()
        if camera != self.taught_camera:
            raise ValueError('Wrist camera settings changed during the approach.')
        approach = self.approach
        if math.dist(pose.tcp[:2], approach.target) > cfg.WRIST_XY_RANGE_MM:
            return False
        try:
            target = self.observe(camera, allow_coarse=True)
        except OrangeTargetUnavailable:
            return False
        self.begin_xy(pose)
        self.app.client.log.append(f'[Handoff] Wrist acquired the orange handle after '
                                   f'{approach.moves} overhead move(s). Starting wrist XY alignment.')
        self.release_overhead()
        self.step(first_target=target)
        return True

    def approach_step(self):
        import cv2
        from vision.overhead_pickup import (GripperTagUnavailable, approach_correction, observe_approach,
                                            observe_overhead_piece)

        self.pending = None
        approach = self.approach
        if approach is None:
            return
        try:
            start, model, pose = self.pose()
            self.check_hover(pose)
            if self.expected is not None and start != self.expected:
                raise ValueError('Arm command changed during the overhead approach.')
            first_observation = approach.target is None
            if not first_observation and self.try_wrist_handoff(pose):
                return
            for _ in range(4):
                frame = approach.source.read()
            camera, piece_xy = observe_overhead_piece(frame, approach.tracker, approach.kind, approach.cell)
            if first_observation:
                if piece_xy is None:
                    raise ValueError('The overhead camera cannot see the selected piece. '
                                     'If it is already under the jaws, use Align XY.')
                approach.target = piece_xy
                self.app.client.log.append(f'[Overhead] Saved {approach.kind} at arm X {piece_xy[0]:.1f}, '
                                           f'Y {piece_xy[1]:.1f} mm (cell filter {approach.cell}).')
                if self.try_wrist_handoff(pose):
                    return
            yaw_deg = model.pwm_to_angles(start)[0]
            expected_z = self.approach_hover_height(pose)
            observation = observe_approach(camera, piece_xy, approach.tracker.gripper_tag,
                                           expected_z=expected_z, commanded_yaw_pitch=(yaw_deg, pose.pitch_deg))
            approach.tag_retries = 0
            delta = approach_correction(observation, pose.tcp[2], approach.target, expected_z=expected_z)
            if delta is None:
                raise ValueError('Overhead estimate is close, but the wrist cannot see a stable orange target.')
            if self.remaining == 1:
                raise ValueError('Overhead approach reached its move limit.')
            x, y = pose.tcp[:2]
            self.expected = self.move_xy(start, model, x + delta[0], y + delta[1], approach.origin,
                                         range_mm=cfg.APPROACH_RANGE_MM)
            approach.moves += 1
            self.app.client.log.append(f'[Overhead] Move {approach.moves}: commanded '
                                       f'dX {delta[0]:+.1f}, dY {delta[1]:+.1f} mm.')
            self.remaining -= 1
            error = math.dist(approach.target, observation.grip_xy)
            self.message.set(f'Overhead approach, {error:.1f} mm from the {approach.kind}. '
                             f'Tag tilt {observation.grip_tilt_deg:.1f}°.')
        except GripperTagUnavailable:
            if approach.tag_retries == cfg.APPROACH_TAG_RETRIES:
                message = 'Overhead approach stopped. Tag 4 could not be decoded after waiting at the settled pose.'
                self.app.client.log.append(f'[Overhead] {message}')
                self.stop(message)
                return
            approach.tag_retries += 1
            self.expected = start
            message = (f'Holding position and looking for tag 4 '
                       f'({approach.tag_retries}/{cfg.APPROACH_TAG_RETRIES}).')
            self.app.client.log.append(f'[Overhead] {message}')
            self.message.set(message)
            self.pending = self.after(cfg.WRIST_SETTLE_MS, self.approach_step)
        except (ValueError, SystemExit, cv2.error) as exc:
            self.app.client.log.append(f'[Overhead] {exc}')
            self.stop(str(exc))

    def step(self, *, first_target: 'OrangeComponent | None' = None):
        self.pending = None
        try:
            from vision.pickup import OrangeTargetUnstable

            camera = self.camera_index()
            if camera != self.taught_camera:
                raise ValueError('Wrist camera changed. Reset and teach again.')
            start, model, pose = self.pose()
            self.check_hover(pose)
            reference = self.xy_reference
            if math.dist(pose.tcp[:2], reference.tcp[:2]) > cfg.WRIST_XY_RANGE_MM:
                raise ValueError(f'Arm is outside the {cfg.WRIST_XY_RANGE_MM:g} mm local XY range.')
            if self.expected is not None and start != self.expected:
                raise ValueError('Arm command changed during alignment.')
            try:
                target = first_target if first_target is not None else self.observe(camera, allow_coarse=True)
            except OrangeTargetUnstable:
                if self.observation_retries >= cfg.WRIST_XY_SETTLE_RETRIES:
                    raise
                self.observation_retries += 1
                self.expected = start
                self.message.set('Waiting for the orange center to settle before the next XY move.')
                self.pending = self.after(cfg.WRIST_SETTLE_MS, self.step)
                return
            self.observation_retries = 0
            center = target.center
            pickup = self.pickup_centroid
            error = math.dist(center, pickup)
            best = self.best_xy_error
            candidate = self.xy_confirmation_error
            probe_center = self.s1_confirmation_center
            self.app.client.log.append(f'[Wrist XY] Error {error:.1f} px at PWM {start} µs. '
                                       f'Center ({center[0]:.1f}, {center[1]:.1f}) px.')
            if target.clipped and (best is not None or candidate is not None or probe_center is not None):
                raise ValueError('The orange handle became partly hidden during XY alignment. Restore it to view.')
            if probe_center is not None:
                drift = math.dist(probe_center, center)
                if drift > cfg.PICKUP_CENTER_JITTER_PX:
                    raise ValueError(f'Orange center shifted {drift:.1f} px while holding after the S1 probe.')
                self.s1_confirmation_center = None
            if candidate is not None and error > candidate + cfg.PICKUP_CENTER_JITTER_PX:
                raise ValueError(f'XY error drifted from {candidate:.1f} to {error:.1f} px while holding position.')
            if best is not None and error > best + cfg.PICKUP_CENTER_JITTER_PX:
                if candidate is None and probe_center is None:
                    self.xy_confirmation_error = error
                    self.expected = start
                    message = f'XY error rose from {best:.1f} to {error:.1f} px. Holding for a second reading.'
                    self.app.client.log.append(f'[Wrist XY] {message}')
                    self.message.set(message)
                    self.pending = self.after(cfg.WRIST_XY_CONFIRM_MS, self.step)
                    return
                raise ValueError(f'XY error grew from {best:.1f} to {error:.1f} px. See Serial log for the last move.')
            tolerance = cfg.WRIST_XY_ALIGNMENT_PX
            near_tolerance = error <= tolerance + cfg.PICKUP_CENTER_JITTER_PX
            if (self.backlash is not None and self.confirm_backlash_probe(target, model)
                    and not target.clipped and not near_tolerance):
                self.s1_confirmation_center = center
                self.expected = start
                self.message.set('Checking the orange center after S1 movement.')
                self.pending = self.after(cfg.WRIST_XY_CONFIRM_MS, self.step)
                return
            if error <= tolerance:
                if target.clipped:
                    self.stop('Orange patch is centered. Show the whole handle for final XY alignment.')
                    return
                if candidate is not None and candidate <= tolerance:
                    self.stop(f'XY alignment complete within {error:.1f} px.')
                    return
            # Check readings just outside tolerance before making a small correction.
            if not target.clipped and near_tolerance and (candidate is None or error <= tolerance):
                self.xy_confirmation_error = error
                self.expected = start
                self.message.set('Checking that XY alignment holds.')
                self.pending = self.after(cfg.WRIST_XY_CONFIRM_MS, self.step)
                return
            self.xy_confirmation_error = None
            if not target.clipped:
                self.best_xy_error = error if best is None else min(best, error)
            if self.remaining == 1 or self.travel_left <= 1e-8:
                if not target.clipped:
                    self.stop(f'XY step or travel limit reached with {error:.1f} px remaining '
                              f'({self.backlash_steps} S1 backlash steps).')
                else:
                    self.stop('Coarse step limit reached before the entire orange handle was visible.')
                return
            step = min(self.step_mm(), self.travel_left)
            if target.clipped:
                step = min(step, cfg.WRIST_COARSE_STEP_MM)
            mapping = self.mapping_at(pose.tcp[:2], model)
            pixel_error = (pickup[0] - center[0], pickup[1] - center[1])
            wrist_delta = pixel_error @ mapping
            delta = 0.5 * wrist_delta
            delta *= min(1.0, step / math.hypot(*delta))
            x, y = pose.tcp[:2] + delta
            end = self.xy_target(start, model, x, y, reference)
            if end[0] != start[0] and end[1:] != start[1:] and pwm_ticks(end)[0] == pwm_ticks(start)[0]:
                # Keep the commanded base angle fixed when the hardware base angle cannot change.
                end = (start[0], *end[1:])
                model.validate_path(start, end)
            direction = S1Direction.from_move(start, end)
            if direction != S1Direction.UNKNOWN and self.backlash is None and not target.clipped:
                reach_only = self.reach_only_target(start, model, pose, reference, delta, mapping)
                if reach_only is not None:
                    end = reach_only
                    direction = S1Direction.UNKNOWN
            if self.backlash is not None and self.backlash.direction != direction:
                self.backlash = None
            if self.backlash is not None or self.needs_backlash_probe(direction):
                if self.backlash is None:
                    self.start_backlash_probe(direction, pose, target)
                # A near-target correction can need less base travel than the normal probe.
                self.probe_s1(start, model, pose, step, reference, target_base=end[0])
                return
            fine_move = math.hypot(*delta) <= cfg.WRIST_XY_FINE_MOVE_MM
            if (near_tolerance or fine_move) and not target.clipped and direction == S1Direction.UNKNOWN:
                try:
                    end = self.fine_xy_target(start, end, model, pose, reference, delta, step)
                except ValueError:
                    nearby = self.nearby_reach_target(start, model, pose, reference, pixel_error, mapping, step)
                    if nearby is None:
                        raise
                    end = nearby
            self.spend_xy_travel(start, end, model, pose)
            self.remaining -= 1
            stage = 'Centroid alignment' if not target.clipped else 'Coarse orange alignment'
            self.message.set(f'{stage}, {error:.1f} px from pickup point.')
        except (ImportError, ValueError) as exc:
            self.app.client.log.append(f'[Wrist XY] {exc}')
            self.stop(str(exc))

    def motion_event(self, stage):
        if (not self.remaining and self.wrist_jog is None) or stage == 'moving':
            return
        if stage == 'done':
            callback = self.approach_step if self.approach is not None else self.step
            if self.wrist_jog is not None:
                callback = self.continue_wrist_jog
            self.pending = self.after(cfg.WRIST_SETTLE_MS, callback)
        else:
            self.stop('Alignment stopped by the controller.')
