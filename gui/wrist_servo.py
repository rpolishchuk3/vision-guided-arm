"""Closed-loop XY alignment at a taught wrist hover pose."""

from dataclasses import dataclass, replace
from enum import Enum
import math
import tkinter as tk
from tkinter import ttk
from typing import TYPE_CHECKING

from config import vision_config as cfg
from config.vision_config import PICKUP_MIN_RADIUS_PX, WRIST_CAMERA_ABOVE_TCP_MM, WRIST_CAMERA_INDEX
from vision.wrist_profile import (HoverPose, WristAlignment, WristProfile, load_wrist_color, load_wrist_profile,
                                  save_wrist_profile)

if TYPE_CHECKING:
    from vision.pickup import OrangeComponent
    from vision.tracker import BoardTracker
    from vision.viewer import FrameSource


@dataclass
class OverheadRun:
    tracker: 'BoardTracker'
    kind: str
    cell: tuple | None
    origin: HoverPose
    source: 'FrameSource'
    target: tuple | None = None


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
    finishing: bool = False


class WristServo(ttk.LabelFrame):
    def __init__(self, parent, app):
        super().__init__(parent, text='Wrist alignment', padding=8)
        self.app = app
        self.samples = []
        self.mapping = None
        self.reference = None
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
<<<<<<< Updated upstream
=======
        ttk.Button(overhead, text='Approach XY', command=lambda: self.start_approach(empirical=True)).pack(side='left', padx=6)
        pickup = ttk.Frame(self)
        pickup.pack(fill='x', pady=(4, 0))
        ttk.Button(pickup, text='Pick & Lift', command=self.pick_lift.start).pack(side='left')
        ttk.Button(pickup, text='Tilt & Pick', command=lambda: self.pick_lift.start(experimental=True)).pack(side='left', padx=6)
        ttk.Button(pickup, text='Inspect Overhead Pose', command=self.inspect_overhead_pose).pack(side='left')
        self.pick_controls = [widget for panel in (row, buttons, overhead, pickup) for widget in panel.winfo_children()
                              if isinstance(widget, (ttk.Button, ttk.Entry, ttk.Combobox))]
>>>>>>> Stashed changes
        ttk.Label(self, textvariable=self.message, wraplength=740).pack(anchor='w')
        ttk.Label(self, textvariable=self.xy_measurement, wraplength=740).pack(anchor='w')
        self.load()

    def load(self):
        try:
            profile = load_wrist_profile()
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
            if profile.alignment is None or profile.alignment.pickup_centroid is None:
                self.message.set('Center the jaws over the handle at hover and Teach the orange centroid.')
                return

            import numpy as np

            self.taught_camera = profile.camera
            self.pickup_centroid = profile.alignment.pickup_centroid
            self.reference = profile.alignment.hover
            self.mapping = np.asarray(profile.alignment.mapping)
            self.message.set(self.ready_message('Saved calibration loaded'))
        except (OSError, ImportError, ValueError) as exc:
            self.message.set(f'Could not load wrist calibration: {exc}')

    def ready_message(self, status):
        x, y, z = self.reference.tcp
        u, v = self.pickup_centroid
        return (f'{status}. Pickup reference U {u:.1f}, V {v:.1f} px. Hover near X {x:.1f}, Y {y:.1f}, Z {z:.1f} mm, '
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
                save_wrist_profile(replace(saved, radius=radius, step_mm=step, camera_above_tcp_mm=offset,
                                           coarse_min_pixels=min_pixels))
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
            if (previous is not None and previous.settings[:2] == profile.settings[:2]
                    and previous.frame_size == profile.frame_size):
                profile = replace(profile, grasp_radius_px=previous.grasp_radius_px)
            save_wrist_profile(profile)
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
                    self.capture = FrameSource(camera, frame_size=self.frame_size)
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
        if self.backlash is not None or (self.expected is not None and self.app.syncing):
            self.forget_s1_direction()
        self.backlash = None
        self.wrist_jog = None
        self.remaining = 0
        self.expected = None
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
        self.message.set('Center the jaws over the handle, then Teach at hover. Finish with an X jog and a Y jog.')

    def pose(self):
        control = self.app.cartesian
        start = control.settled_pwm()
        if start is None:
            raise ValueError('Wait for a settled arm pose with S1–S5 enabled.')
        model = control.model()
        return start, model, model.forward_pwm(start)

    def check_hover(self, pose):
        reference = self.reference
        axes = (
            ('Z', pose.tcp[2], reference.tcp[2], ' mm'),
            ('Pitch', pose.pitch_deg, reference.pitch_deg, '°'),
            ('Roll', pose.roll_deg, reference.roll_deg, '°'),
        )
        differences = [
            f'{axis} now {current:.2f}{unit}, taught {taught:.2f}{unit}.'
            for axis, current, taught, unit in axes if abs(current - taught) > 1.0
        ]
        if differences:
            raise ValueError('Hover differs from Teach. ' + ' '.join(differences))

    def jog(self, dx, dy):
        if self.remaining or self.wrist_jog is not None:
            return
        if not self.app.sync_supported:
            self.message.set('Jog requires an ESP32 bridge with synchronized motion support.')
            return
        try:
            start, model, pose = self.pose()
            teaching = bool(self.samples) and self.mapping is None
            assisted = teaching or self.mapping is not None
            reference = self.reference if assisted else pose
            if assisted:
                if self.camera_index() != self.taught_camera:
                    raise ValueError('Wrist camera changed. Reset and teach again.')
                self.check_hover(pose)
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
                self.travel_left = cfg.WRIST_TEACH_RANGE_MM
                self.wrist_jog = WristJog(dx, dy, step, teaching)
                self.probe_s1(start, model, pose, step)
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

    def move_xy(self, start, model, x, y, reference, *, range_mm=cfg.WRIST_TEACH_RANGE_MM):
        target = self.xy_target(start, model, x, y, reference, range_mm=range_mm)
        return self.send_xy(start, target)

    def xy_target(self, start, model, x, y, reference, *, range_mm=cfg.WRIST_TEACH_RANGE_MM):
        if math.dist((x, y), reference.tcp[:2]) > range_mm:
            raise ValueError('Move would leave the taught area.')
        candidates = model.inverse_kinematics(
            x, y, reference.tcp[2], reference.pitch_deg, reference.roll_deg,
            current=model.pwm_to_angles(start))
        for candidate in candidates:
            if candidate.pwm == start:
                continue
            try:
                model.validate_path(start, candidate.pwm)
            except ValueError:
                continue
            return candidate.pwm
        raise ValueError('No valid move at the current pose and servo resolution.')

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

    def confirm_backlash_probe(self, handle):
        from vision.pickup import overlapping_bounds

        probe = self.backlash
        if handle.clipped != probe.clipped or not overlapping_bounds(probe.bounds, handle.bounds):
            raise ValueError('Orange target changed during S1 backlash compensation.')
        delta = tuple(a - b for a, b in zip(handle.center, probe.center))
        if math.hypot(*delta) <= cfg.PICKUP_CENTER_JITTER_PX:
            return False
        if self.mapping is not None:
            import numpy as np

            image_direction = np.linalg.solve(self.mapping.T, probe.tangent)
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
        self.travel_left -= distance

    def probe_s1(self, start, model, pose, step):
        probe = self.backlash
        limit = min(cfg.WRIST_BACKLASH_PROBE_MM, step, self.travel_left)
        radius = math.hypot(*pose.tcp[:2])
        if radius == 0 or limit <= 1e-8:
            raise ValueError(f'S1 movement unconfirmed at the XY travel limit ({self.backlash_steps} backlash steps).')
        angles = list(model.pwm_to_angles(start))
        angles[0] += probe.direction.value * math.degrees(limit / radius)
        base = model.angles_to_pwm(angles)[0]
        # PWM rounding can put the end of the arc just beyond the allowed step.
        while probe.direction.value * (base - start[0]) > 0:
            target = (base, *start[1:])
            end = model.forward_pwm(target)
            if math.dist(pose.tcp[:2], end.tcp[:2]) <= limit + 1e-8:
                if math.dist(end.tcp[:2], self.reference.tcp[:2]) > cfg.WRIST_TEACH_RANGE_MM:
                    raise ValueError('S1 backlash step would leave the taught area.')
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
            if not self.confirm_backlash_probe(handle):
                self.probe_s1(start, model, pose, jog.step)
                return
            # Measure the requested Teach jog from the pose after the backlash is taken up.
            if jog.teaching:
                self.teach_origin = (pose, handle.center)
            x, y = pose.tcp[:2]
            remaining_xy = [jog.dx * jog.step, jog.dy * jog.step]
            if self.mapping is not None:
                import numpy as np

                pixel_delta = np.asarray(handle.center) - np.asarray(probe.center)
                observed_xy = pixel_delta @ self.mapping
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
            target = self.xy_target(start, model, x + remaining_xy[0], y + remaining_xy[1], self.reference)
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
            if self.mapping is not None:
                self.save()
            elif len(samples) == 1:
                self.message.set('First position taught. Jog in X, wait, then click Teach.')
            else:
                self.message.set('Second position taught. Jog in Y, wait, then click Teach.')
        except (ImportError, ValueError) as exc:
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
            self.begin_xy()
        except ValueError as exc:
            self.message.set(str(exc))
            return
        self.step()

    def begin_xy(self):
        self.travel_left = cfg.WRIST_XY_MAX_MOVES * self.step_mm()
        self.backlash_steps = 0
        self.remaining = cfg.WRIST_XY_MAX_MOVES + 1
        self.expected = None

    def start_approach(self):
        if self.remaining or self.wrist_jog is not None:
            return
        if self.mapping is None or not self.app.sync_supported:
            self.message.set('Teach wrist alignment and connect a bridge with synchronized motion first.')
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
        try:
<<<<<<< Updated upstream
            target = self.observe(camera, allow_coarse=True)
        except OrangeTargetUnavailable:
            return False
        if math.dist(pose.tcp[:2], self.reference.tcp[:2]) > cfg.WRIST_TEACH_RANGE_MM:
            raise ValueError('Wrist target is visible. Teach wrist alignment near this piece before continuing.')
=======
            target = self.observe(camera, allow_coarse=True, discard_frames=cfg.APPROACH_WRIST_DISCARD_FRAMES,
                                  verify_center=True, clear_area=self.approach.progress.clear_area)
        except OrangeTargetOccluded as exc:
            return WristAcquisition('orange handle obscured', exc.component, retry=True)
        except OrangeTargetUnstable as exc:
            return WristAcquisition(str(exc), retry=True)
        except OrangeTargetUnavailable as exc:
            return WristAcquisition(str(exc))
        if target.clipped:
            return WristAcquisition('orange handle clipped by frame edge', target, retry=True)
        return WristAcquisition('stable handle', target)

    def observe_wrist_acquisition(self, camera):
        """Use fresh centroid samples at this settled pose without consulting Teach."""
        from vision.pickup import (OrangeTargetOccluded, OrangeTargetUnavailable, OrangeTargetUnstable,
                                   WristCentroidWindow, largest_orange_component, wrist_piece_kind, wrist_xy_mask)

        if self.camera_index() != camera:
            raise ValueError('Wrist camera settings changed during Approach XY.')
        color = load_wrist_color(camera)
        history = WristCentroidWindow()
        saw_full_candidate = False
        approach = self.approach
        clear_area = approach.progress.clear_area if approach is not None else None
        pickup = approach.handoff_reference if approach is not None else None
        teach_view = approach.handoff_view if approach is not None else None
        for _ in range(cfg.APPROACH_WRIST_DISCARD_FRAMES):
            self.capture.read()
        for _ in range(cfg.PICKUP_SAMPLE_FRAMES):
            frame = self.capture.read()
            self.validate_wrist_frame(frame, None)
            component, count = largest_orange_component(wrist_xy_mask(frame, color=color), self.coarse_min_pixels,
                                                         verify_center=True, clear_area=clear_area, pickup=pickup,
                                                         teach_view=teach_view)
            if count == 1 and not component.clipped:
                saw_full_candidate = True
            history.add(component, count)
        if history.candidates > 1:
            return WristAcquisition(f'{history.candidates} orange candidates, ambiguous', history.component, retry=True)
        if history.candidates == 1 and history.component.clipped:
            return WristAcquisition('orange handle clipped by frame edge', history.component, retry=saw_full_candidate)
        try:
            center = history.stable_center()
        except OrangeTargetOccluded as exc:
            return WristAcquisition('orange handle obscured', exc.component, retry=True)
        except OrangeTargetUnstable as exc:
            return WristAcquisition(str(exc), history.component, retry=True)
        except OrangeTargetUnavailable as exc:
            return WristAcquisition(str(exc))
        component = replace(history.component, center=center)
        kind = wrist_piece_kind(frame, component)
        return WristAcquisition('stable handle', component, kind)

    def approach_status(self, message):
        approach = self.approach
        error = approach.overhead_error_mm
        overhead = 'unavailable' if error is None else f'{error:.1f} mm'
        error = approach.wrist_error_px
        wrist = 'unavailable' if error is None else f'{error:.1f} px'
        return (f'{message}\nOverhead error: {overhead} | Wrist error: {wrist} | Wrist: {approach.wrist_status}'
                f'\n{approach.progress.status()}')

    def record_approach_wrist(self, detection):
        approach = self.approach
        approach.wrist_status = detection.status
        approach.wrist_error_px = detection.error_to(approach.handoff_reference)
        if detection.component is not None:
            approach.wrist_status += f' | {detection.component.center_status()}'

    def finish_or_hold_for_wrist(self, start, detection, pose=None):
        approach = self.approach
        self.record_approach_wrist(detection)
        if self.pick_lift.active and self.pick_lift.experimental:
            if (approach.overhead_error_mm is None
                    or approach.overhead_error_mm > cfg.EMPIRICAL_APPROACH_MIN_ERROR_MM):
                return False
        target = detection.component
        if target is not None and target.reliable_center and not target.clipped and not detection.retry:
            if detection.kind is not None and detection.kind != approach.kind:
                approach.wrist_status += f', saw {detection.kind}, looking for {approach.kind}'
            elif approach.same_kind_count > 1:
                approach.wrist_status += ', selected cell cannot be identified from the wrist image'
            elif approach.piece_count > 1 and detection.kind is None:
                approach.wrist_status += ', piece type not confirmed'
            else:
                approach.progress.update_area(target)
                error = approach.wrist_error_px
                if error is not None:
                    action = approach.progress.update_error(error)
                    if action == WristErrorAction.STOP:
                        self.stop(f'Overhead approach stopped after a wrist error increase. {approach.progress.status()}')
                        return True
                    if action == WristErrorAction.CONFIRM:
                        approach.wrist_retries = 0
                        return self.hold_for_wrist(start, 'Wrist error grew. Holding at Hover to confirm.')
                    if error > cfg.APPROACH_HANDOFF_MAX_ERROR_PX:
                        approach.wrist_retries = 0
                        approach.wrist_status += f', outside the {cfg.APPROACH_HANDOFF_MAX_ERROR_PX:g} px handoff range'
                        return False
                if not approach.empirical and math.dist(pose.tcp[:2], approach.target) > cfg.WRIST_XY_RANGE_MM:
                    approach.wrist_status += ', outside the overhead handoff area'
                    return False
                pending = approach.recent_competitors.keys() - approach.confirmed_competitors
                if any(detection.kind is None or kind == approach.kind for kind, _ in pending):
                    return self.hold_for_wrist(start, 'Holding at Hover to confirm additional overhead candidates.')
                self.complete_wrist_handoff(pose, target)
                return True

        approach.progress.change_px = None
        if not detection.retry:
            if approach.progress.error_px is not None:
                self.stop('Wrist target lost during overhead approach.')
                return True
            approach.wrist_retries = 0
            return False
        return self.hold_for_wrist(start, 'Holding at Hover to confirm the wrist target.')

    def complete_wrist_handoff(self, pose, target):
        approach = self.approach
        if approach.empirical:
            if self.pick_lift.active and self.pick_lift.experimental:
                if approach.piece_count != 1:
                    raise ValueError('Keep only the selected piece visible for the tilt experiment.')
                message = f'Overhead approach finished at Hover after {approach.moves} move(s).'
            else:
                message = f'Wrist target acquired. Approach XY stopped at Hover after {approach.moves} move(s).'
            if self.pick_lift.active:
                self.end_wrist_stage(message)
                self.pick_lift.approach_complete(approach.target, clear_area=approach.progress.clear_area)
            else:
                self.stop(message)
            return
        self.begin_xy(pose, clear_area=approach.progress.clear_area)
        message = f'Wrist acquired the orange handle after {approach.moves} overhead move(s). Starting wrist XY alignment.'
        self.app.client.log.append(f'[Handoff] {self.approach_status(message)}')
>>>>>>> Stashed changes
        self.release_overhead()
        self.begin_xy()
        self.step(first_target=target)
        return True

    def approach_step(self):
        import cv2
        from vision.overhead_pickup import approach_correction, observe_approach, observe_overhead_piece

        self.pending = None
        approach = self.approach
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
                if self.try_wrist_handoff(pose):
                    return
            observation = observe_approach(camera, piece_xy, approach.tracker.gripper_tag)
            delta = approach_correction(observation, pose.tcp[2], approach.target)
            if delta is None:
<<<<<<< Updated upstream
                raise ValueError('Overhead estimate is close, but the wrist cannot see a stable orange target.')
=======
                if self.pick_lift.active and self.pick_lift.experimental and piece_xy is not None:
                    self.complete_wrist_handoff(pose, None)
                    return
                self.stop(f'Wrist target not acquired. Overhead estimate reached the {stop_error_mm:g} mm limit.')
                return
>>>>>>> Stashed changes
            if self.remaining == 1:
                raise ValueError('Overhead approach reached its move limit.')
            x, y = pose.tcp[:2]
            self.expected = self.move_xy(start, model, x + delta[0], y + delta[1], approach.origin,
                                         range_mm=cfg.APPROACH_RANGE_MM)
            self.remaining -= 1
            error = math.dist(observation.piece_xy, observation.grip_xy)
            self.message.set(f'Overhead approach, {error:.1f} mm from the {approach.kind}. '
                             f'Tag tilt {observation.grip_tilt_deg:.1f}°.')
        except (ValueError, SystemExit, cv2.error) as exc:
            self.stop(str(exc))

    def step(self, *, first_target: 'OrangeComponent | None' = None):
        self.pending = None
        try:
            camera = self.camera_index()
            if camera != self.taught_camera:
                raise ValueError('Wrist camera changed. Reset and teach again.')
            start, model, pose = self.pose()
            self.check_hover(pose)
            reference = self.reference
            if math.dist(pose.tcp[:2], reference.tcp[:2]) > cfg.WRIST_TEACH_RANGE_MM:
                raise ValueError(f'Arm is outside the {cfg.WRIST_TEACH_RANGE_MM:g} mm taught radius.')
            if self.expected is not None and start != self.expected:
                raise ValueError('Arm command changed during alignment.')
            target = first_target if first_target is not None else self.observe(camera, allow_coarse=True)
            center = target.center
            pickup = self.pickup_centroid
            error = math.dist(center, pickup)
            if self.backlash is not None:
                self.confirm_backlash_probe(target)
            wrist_delta = (pickup[0] - center[0], pickup[1] - center[1]) @ self.mapping
            if error <= cfg.WRIST_XY_ALIGNMENT_PX:
                if not target.clipped:
                    self.stop(f'XY alignment complete within {error:.1f} px.')
                else:
                    self.stop('Orange patch is centered. Show the whole handle for final XY alignment.')
                return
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
            if self.backlash is not None:
                self.probe_s1(start, model, pose, step)
                return
            delta = 0.5 * wrist_delta
            delta *= min(1.0, step / math.hypot(*delta))
            x, y = pose.tcp[:2] + delta
            end = self.xy_target(start, model, x, y, reference)
            direction = S1Direction.from_move(start, end)
            if self.needs_backlash_probe(direction):
                self.start_backlash_probe(direction, pose, target)
                self.probe_s1(start, model, pose, step)
                return
            self.spend_xy_travel(start, end, model, pose)
            self.remaining -= 1
            stage = 'Centroid alignment' if not target.clipped else 'Coarse orange alignment'
            self.message.set(f'{stage}, {error:.1f} px from pickup point.')
        except (ImportError, ValueError) as exc:
            self.stop(str(exc))

    def motion_event(self, stage):
        if (not self.remaining and self.wrist_jog is None) or stage == 'moving':
            return
        if stage == 'done':
            callback = self.approach_step if self.approach is not None else self.step
            if self.wrist_jog is not None:
                callback = self.continue_wrist_jog
            self.pending = self.after(350, callback)
        else:
            self.stop('Alignment stopped by the controller.')
