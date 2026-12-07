"""Closed-loop XY alignment at a taught wrist hover pose."""

from dataclasses import dataclass, field, replace
from enum import Enum
from itertools import product
import math
from time import monotonic
import tkinter as tk
from tkinter import ttk
from typing import TYPE_CHECKING

from config import motion_config, vision_config as cfg
from config.vision_config import PICKUP_MIN_RADIUS_PX, WRIST_CAMERA_ABOVE_TCP_MM, WRIST_CAMERA_INDEX
from esp32.servo_config import MEASURED_HZ
from gui.pick_lift import PickLift, PickPhase
from robot.gripper import GRIPPER_MOTOR
from robot.pick_place import fingertip_drop_mm
from vision.wrist_profile import (HoverPose, WristAlignment, WristProfile, WristTeachView, load_wrist_color,
                                  load_wrist_profile, save_wrist_profile)

if TYPE_CHECKING:
    from vision.overhead_pickup import OverheadPiece
    from vision.pickup import OrangeComponent
    from vision.tracker import BoardTracker
    from vision.viewer import FrameSource


TICKS_PER_US = MEASURED_HZ * 4096 / 1_000_000


def pwm_ticks(pwm):
    return tuple(round(pulse * TICKS_PER_US) for pulse in pwm)


class WristErrorAction(Enum):
    CORRECT = 'continue'
    CONFIRM = 'confirm while holding'
    STOP = 'stop'


@dataclass
class WristProgress:
    clear_area: int | None = None
    error_px: float | None = None
    increases: int = 0
    confirming: bool = False
    change_px: float | None = None

    @property
    def step_scale(self):
        return 0.5 if self.increases >= 2 else 1.0

    def update_area(self, target):
        if target.reliable_center and not target.clipped and not target.occluded:
            self.clear_area = target.area

    def update_error(self, error):
        if self.error_px is None:
            self.error_px = error
        self.change_px = error - self.error_px
        if self.change_px >= cfg.WRIST_XY_STOP_INCREASE_PX:
            return WristErrorAction.STOP
        if self.change_px > cfg.PICKUP_CENTER_JITTER_PX:
            if not self.confirming:
                self.confirming = True
                return WristErrorAction.CONFIRM
            self.increases += 1
            self.error_px = error
        elif self.change_px < -cfg.PICKUP_CENTER_JITTER_PX:
            self.increases = 0
            self.error_px = error
        self.confirming = False
        if self.increases >= cfg.WRIST_XY_MAX_CONSECUTIVE_INCREASES:
            return WristErrorAction.STOP
        return WristErrorAction.CORRECT

    def status(self):
        change = 'unavailable' if self.change_px is None else f'{self.change_px:+.1f} px'
        return (f'Wrist error change {change} | consecutive increases {self.increases} | '
                f'correction scale {self.step_scale:g}')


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
    empirical: bool = False
    wrist_camera: int | None = None
    locked_piece: 'OverheadPiece | None' = None
    piece_count: int = 0
    same_kind_count: int = 0
    recent_competitors: dict[tuple[str, tuple[int, int] | None], tuple[float, float]] = field(default_factory=dict)
    confirmed_competitors: set[tuple[str, tuple[int, int] | None]] = field(default_factory=set)
    overhead_error_mm: float | None = None
    wrist_status: str = 'waiting for frames'
    wrist_retries: int = 0
    handoff_reference: tuple[float, float] | None = None
    handoff_view: WristTeachView | None = None
    wrist_error_px: float | None = None
    progress: WristProgress = field(default_factory=WristProgress)

    def update_piece_counts(self, pieces):
        target = self.locked_piece
        if target is None:
            return
        competitors = {
            (piece.kind, piece.cell): piece.xy for piece in pieces
            if (target.cell is None or piece.cell is not None)
            and (piece.kind != target.kind or math.dist(piece.xy, target.xy) > motion_config.HANDLE_DIAMETER_MM)
        }
        # Keep real alternatives even if the arm hides them later. A one-frame fragment
        # or an off-board candidate must not permanently latch a second board piece.
        self.confirmed_competitors.update(
            key for key in self.recent_competitors.keys() & competitors.keys()
            if math.dist(self.recent_competitors[key], competitors[key]) <= motion_config.HANDLE_DIAMETER_MM)
        self.recent_competitors = competitors
        self.piece_count = 1 + len(self.confirmed_competitors)
        self.same_kind_count = 1 + sum(kind == target.kind for kind, _ in self.confirmed_competitors)


@dataclass(frozen=True)
class WristAcquisition:
    status: str
    component: 'OrangeComponent | None' = None
    kind: str | None = None
    retry: bool = False

    def error_to(self, reference):
        if (reference is None or self.component is None or self.component.clipped
                or not self.component.reliable_center or self.retry):
            return None
        return math.dist(self.component.center, reference)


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


@dataclass
class WristMoveObservation:
    number: int
    center_before: tuple[float, float]
    error_before_px: float | None
    sent_at: float
    done_at: float | None = None
    first_frame_at: float | None = None


@dataclass
class WristSettling:
    deadline: float
    windows: list['OrangeComponent'] = field(default_factory=list)
    retry_target: 'OrangeComponent | None' = None


class WristSettleTimeout(ValueError):
    """The current stationary measurement used its full time budget."""


class XYPrecisionLimit(ValueError):
    """An XY observation has no usable next PWM correction."""


class WristServo(ttk.LabelFrame):
    def __init__(self, parent, app):
        super().__init__(parent, text='Wrist alignment', padding=8)
        self.app = app
        self.pick_lift = PickLift(self)
        self.samples = []
        self.mapping = None
        self.reference = None
        self.xy_reference = None
        self.height_mode = 'Hover'
        self.saved_profile = None
        self.pickup_centroid = None
        self.teach_view = None
        self.setup_pickup = None
        self.frame_size = None
        self.capture = None
        self.preview = None
        self.pending = None
        self.expected = None
        self.wrist_move = None
        self.wrist_move_number = 0
        self.xy_settling = None
        self.remaining = 0
        self.approach = None
        self.s1_direction = S1Direction.UNKNOWN
        self.backlash = None
        self.backlash_steps = 0
        self.travel_left = 0.0
        self.xy_progress = WristProgress()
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
            ('Capture Teach view', self.capture_teach_view),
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
        ttk.Button(overhead, text='Approach XY', command=lambda: self.start_approach(empirical=True)).pack(side='left', padx=6)
        ttk.Button(overhead, text='Pick & Lift', command=self.pick_lift.start).pack(side='left')
        ttk.Button(overhead, text='Inspect Overhead Pose', command=self.inspect_overhead_pose).pack(side='left', padx=6)
        self.pick_controls = [widget for panel in (row, buttons, overhead) for widget in panel.winfo_children()
                              if isinstance(widget, (ttk.Button, ttk.Entry, ttk.Combobox))]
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
        if not alignment.matches_kinematics:
            self.message.set(f'Saved {self.height_mode} Teach used different kinematics. Teach again at this height.')
            return

        import numpy as np

        self.taught_camera = profile.camera
        self.pickup_centroid = alignment.pickup_centroid
        self.teach_view = alignment.teach_view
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
                                        or profile.alignment.pickup_centroid is None
                                        or not profile.alignment.matches_kinematics):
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
            alignment = WristAlignment(self.reference, mapping, self.pickup_centroid, teach_view=self.teach_view)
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
                if (not same_camera or previous.alignment is None or previous.alignment.pickup_centroid is None
                        or not previous.alignment.matches_kinematics):
                    raise ValueError('Save Hover Teach for the current kinematics, camera and resolution first.')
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

    def observe(self, camera, *, allow_coarse=False, discard_frames=cfg.WRIST_SETTLE_DISCARD_FRAMES,
                deadline=None, verify_center=False, clear_area=None, collect_teach_view=False):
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
            for index in range(discard_frames + cfg.PICKUP_SAMPLE_FRAMES):
                if deadline is not None and monotonic() >= deadline:
                    raise WristSettleTimeout(self.xy_settle_timeout_message())
                frame = source.read()
                if index < discard_frames:
                    continue
                if index == discard_frames and self.wrist_move is not None and self.wrist_move.first_frame_at is None:
                    self.wrist_move.first_frame_at = monotonic()
                frame_size = self.validate_wrist_frame(frame, self.pickup_centroid)
                mask = wrist_xy_mask(frame, color=color)
                history.add(*largest_orange_component(mask, self.coarse_min_pixels, verify_center=verify_center,
                                                      clear_area=clear_area, pickup=self.pickup_centroid,
                                                      teach_view=self.teach_view, collect_teach_view=collect_teach_view))
        except (OSError, SystemExit, cv2.error) as exc:
            raise ValueError(str(exc)) from exc
        self.xy_measurement.set(xy_measurement_text(history, self.pickup_centroid))
        center = history.stable_center()
        if history.component.clipped and not allow_coarse:
            raise OrangeTargetUnavailable('Show the whole orange handle before Teach.')
        self.frame_size = frame_size
        if collect_teach_view:
            view = history.stable_teach_view()
            if view is None:
                raise ValueError('Teach needs one stable, fully in-frame orange silhouette.')
            return replace(history.component, center=center, teach_view=view)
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

    def set_pick_controls(self, *, active):
        for widget in self.pick_controls:
            widget.state(['disabled' if active else '!disabled'])
        self.app.update_motion_controls()

    def stop(self, message, *, hold_for_pick=True):
        if self.pick_lift.active:
            self.pick_lift.abort(message, hold=hold_for_pick)
        else:
            self.end_wrist_stage(message)

    def end_wrist_stage(self, message):
        if self.pending is not None:
            self.after_cancel(self.pending)
            self.pending = None
        if self.wrist_move is not None:
            self.app.client.log.append(f'[Wrist XY #{self.wrist_move.number}] No accepted after-move centroid. {message}')
            self.wrist_move = None
        if self.remaining or self.wrist_jog is not None:
            if self.approach is not None:
                message = self.approach_status(message)
                self.app.client.log.append(f'[Overhead] {message}')
            self.message.set(message)
        if self.wrist_jog is not None and self.wrist_jog.teaching:
            self.teach_blocked = True
        if (self.backlash is not None or self.s1_confirmation_center is not None
                or (self.expected is not None and self.app.syncing)):
            self.forget_s1_direction()
        self.backlash = None
        self.wrist_jog = None
        self.xy_settling = None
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
        self.teach_view = None
        self.xy_progress = WristProgress()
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
        measured = cfg.APPROACH_HOVER_HEIGHT_REFERENCE
        if measured is None:
            return pose.tcp[2]
        model_z, pitch, roll, measured_z = measured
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
        if (alignment is None or alignment.pickup_centroid is None or not alignment.matches_kinematics
                or self.pose_differences(pose, alignment.hover)):
            return None
        self.check_lower_clearance(pose, mode)
        return mode, alignment

    def xy_tolerance(self, mode=None):
        if (mode or self.height_mode) == 'Lower':
            return cfg.WRIST_LOWER_XY_ALIGNMENT_PX
        return cfg.WRIST_HOVER_XY_ALIGNMENT_PX

    def preview_reference(self):
        if self.reference is None:
            return None, '', None, None, None
        if self.camera_index() != self.taught_camera:
            return None, 'Restore the camera used for Teach before aligning XY.', None, None, None
        pose = self.app.cartesian.current_pose
        if pose is None:
            return None, 'XY correction needs a known, settled arm pose.', None, None, None
        try:
            if (not self.remaining and self.wrist_jog is None and self.mapping is not None
                    and self.pose_differences(pose, self.reference)):
                other = self.other_alignment_at_pose(pose)
                if other is not None:
                    mode, alignment = other
                    return alignment.pickup_centroid, '', self.xy_tolerance(mode), alignment.teach_view, None
            self.check_hover(pose)
        except ValueError as exc:
            return None, str(exc), None, None, None
        tolerance = self.xy_tolerance() if self.mapping is not None else None
        return self.pickup_centroid, '', tolerance, self.teach_view, self.xy_progress.clear_area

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
                handle = self.observe(self.camera_index(), verify_center=self.teach_view is not None)
                self.start_backlash_probe(direction, pose, handle)
                self.backlash_steps = 0
                self.travel_left = cfg.WRIST_XY_RANGE_MM
                self.wrist_jog = WristJog(dx, dy, step, teaching, reference)
                self.probe_s1(start, model, pose, step, reference, handle)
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
        if self.approach is not None and self.approach.empirical:
            self.empirical_approach_height(model.forward_pwm(target))
        return self.send_xy(start, target)

    def local_xy_range(self):
        if self.xy_reference is not None and self.height_mode == 'Hover':
            return cfg.WRIST_HOVER_XY_RANGE_MM
        return cfg.WRIST_XY_RANGE_MM

    def xy_target(self, start, model, x, y, reference, *, range_mm=None, keep_base=False):
        if range_mm is None:
            range_mm = self.local_xy_range()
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

    def fine_xy_target(self, start, nominal, model, pose, reference, pixel_error, mapping, limit):
        """Rank the nominal and nearby hardware poses by predicted remaining XY error."""
        import numpy as np

        ticks = pwm_ticks(start)
        effective_start = tuple(tick / TICKS_PER_US for tick in ticks)
        try:
            origin = model.forward_pwm(effective_start)
        except ValueError:
            return None
        error_vector = np.asarray(pixel_error)
        error = math.hypot(*error_vector)
        xy_to_pixel = np.linalg.inv(mapping)
        range_mm = self.local_xy_range()

        def improved_error(motion):
            if math.hypot(*motion) > limit + 1e-8:
                return None
            pixel_motion = motion @ xy_to_pixel
            progress = float(np.dot(pixel_motion, error_vector))
            # Reject motion that goes away or passes the target along the error vector.
            if not 0.0 < progress <= error * error + 1e-8:
                return None
            predicted = math.hypot(*(error_vector - pixel_motion))
            return predicted if predicted < error - cfg.PICKUP_CENTER_JITTER_PX / 2 else None

        nearby = set()
        for changes in product(*(range(-radius, radius + 1) for radius in cfg.WRIST_XY_FINE_TICK_RADIUS)):
            shoulder, elbow, pitch = (tick + change for tick, change in zip(ticks[1:4], changes))
            nearby.add((ticks[0], shoulder, elbow, pitch, ticks[4]))
        nominal_ticks = pwm_ticks(nominal) if nominal is not None else None
        if nominal_ticks is not None:
            nearby.add(nominal_ticks)
        nearby.discard(ticks)

        options = []
        for trial in nearby:
            effective_end = tuple(tick / TICKS_PER_US for tick in trial)
            try:
                end_pose = model.forward_pwm(effective_end)
                if self.pose_differences(end_pose, origin):
                    continue
                motion = np.subtract(end_pose.tcp[:2], origin.tcp[:2])
                if math.dist(end_pose.tcp[:2], reference.tcp[:2]) > range_mm:
                    continue
                predicted_error = improved_error(motion)
                if predicted_error is None:
                    continue
                # A reversal may first move S1 alone. Bound that possible step too.
                direction = S1Direction.from_move(ticks, trial)
                if self.needs_backlash_probe(direction):
                    base_only = (effective_end[0], *effective_start[1:])
                    if math.dist(model.forward_pwm(base_only).tcp[:2], origin.tcp[:2]) > limit + 1e-8:
                        continue
                self.check_lower_clearance(end_pose)
            except ValueError:
                continue
            options.append((predicted_error, math.hypot(*motion), trial, effective_end))

        for predicted_error, _, trial, effective_end in sorted(options):
            try:
                model.validate_path(effective_start, effective_end)
            except ValueError:
                continue
            # Several integer pulse commands can represent the same hardware tick.
            # Keep both the effective pose and the planned PWM within the same bounds.
            candidates = [nominal] if trial == nominal_ticks else []
            if trial[0] == ticks[0] and trial[4] == ticks[4]:
                pulse_choices = []
                for tick, current in zip(trial[1:4], start[1:4]):
                    lo = math.ceil((tick - 0.5) / TICKS_PER_US)
                    hi = math.floor((tick + 0.5) / TICKS_PER_US)
                    choices = [pulse for pulse in range(lo, hi + 1) if round(pulse * TICKS_PER_US) == tick]
                    pulse_choices.append(sorted(choices, key=lambda pulse: abs(pulse - current)))
                candidates.extend((start[0], *pulses, start[4]) for pulses in product(*pulse_choices))
            for candidate in candidates:
                try:
                    end_pose = model.forward_pwm(candidate)
                    if self.pose_differences(end_pose, reference):
                        continue
                    if math.dist(end_pose.tcp[:2], pose.tcp[:2]) > limit + 1e-8:
                        continue
                    if math.dist(end_pose.tcp[:2], reference.tcp[:2]) > range_mm:
                        continue
                    model.validate_path(start, candidate)
                    self.check_lower_clearance(end_pose)
                except ValueError:
                    continue
                self.app.client.log.append(f'[Wrist XY] Fine PWM {candidate}: predicted residual '
                                           f'{predicted_error:.1f} px (from {error:.1f}), cap {limit:.3f} mm.')
                return candidate
        return None

    def send_xy(self, start, target, *, tracked=False):
        if self.pick_lift.active:
            if self.pick_lift.phase == PickPhase.LOWER_ALIGN:
                self.pick_lift.require_center(self.app.cartesian.model().forward_pwm(target).tcp[:2])
            sent = self.app.move_cartesian(start, target, wrist=tracked, pick=True)
        else:
            sent = self.app.move_cartesian(start, target, wrist=tracked)
        if sent is False or not self.app.syncing:
            raise ValueError('Controller did not accept the move.')
        if self.pick_lift.active:
            self.pick_lift.command_sent()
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
        motion_px = math.hypot(*delta)
        threshold = cfg.PICKUP_CENTER_JITTER_PX
        note = (f'[Wrist S1] {probe.direction.name}, cumulative centroid shift '
                f'({delta[0]:+.1f}, {delta[1]:+.1f}) px, magnitude {motion_px:.1f} px')
        if motion_px <= threshold:
            self.app.client.log.append(f'{note}. Waiting for more than {threshold:g} px.')
            return False
        if self.mapping is not None:
            import numpy as np

            mapping = self.mapping_at(probe.start_xy, model)
            image_direction = np.linalg.solve(mapping.T, probe.tangent)
            projection = sum(a * b for a, b in zip(delta, image_direction)) / math.hypot(*image_direction)
            note += f', along expected direction {projection:+.1f} px'
            if projection < -threshold:
                self.app.client.log.append(f'{note}. Rejected: opposite direction.')
                raise ValueError('Orange centroid moved opposite the expected S1 direction. Check Teach.')
            if projection <= threshold:
                self.app.client.log.append(f'{note}. Waiting for more than {threshold:g} px in the expected direction.')
                return False
        self.app.client.log.append(f'{note}. Motion detected.')
        self.s1_direction = probe.direction
        self.backlash = None
        return True

    def spend_xy_travel(self, start, target, model, pose, handle, *, requested_xy=None):
        end = model.forward_pwm(target)
        fk_xy = tuple(float(b - a) for a, b in zip(pose.tcp[:2], end.tcp[:2]))
        distance = math.hypot(*fk_xy)
        if distance > self.travel_left + 1e-8:
            raise ValueError(f'XY travel limit reached ({self.backlash_steps} S1 backlash steps).')
        sent_at = monotonic()
        self.expected = self.send_xy(start, target, tracked=True)
        self.wrist_move_number += 1
        pickup = self.pickup_centroid
        error = math.dist(handle.center, pickup) if pickup is not None else None
        self.wrist_move = WristMoveObservation(self.wrist_move_number, handle.center, error, sent_at)
        move = 'S1 backlash probe' if self.backlash is not None else ('jog' if self.wrist_jog else 'correction')
        dx, dy = fk_xy if requested_xy is None else requested_xy
        u, v = handle.center
        self.app.client.log.append(
            f'[Wrist XY #{self.wrist_move_number}] {self.height_mode}. Commanded {move}. '
            f'Centroid before ({u:.1f}, {v:.1f}) px. '
            f'Requested ΔXY ({dx:+.3f}, {dy:+.3f}) mm. FK ΔXY ({fk_xy[0]:+.3f}, {fk_xy[1]:+.3f}) mm. '
            f'PWM {start} -> {target} µs.')
        self.travel_left -= distance

    def log_wrist_move_result(self, handle):
        move = self.wrist_move
        if move is None:
            return
        self.wrist_move = None
        u, v = handle.center
        du, dv = (a - b for a, b in zip(handle.center, move.center_before))
        if move.done_at is not None and move.first_frame_at is not None:
            lag = (move.first_frame_at - move.done_at) * 1000
            timing = f'Done to first sampled frame {lag:.0f} ms ({cfg.WRIST_SETTLE_DISCARD_FRAMES} frames discarded).'
        else:
            timing = 'Done-to-frame timing unavailable.'
        error = ''
        if move.error_before_px is not None and self.pickup_centroid is not None:
            after = math.dist(handle.center, self.pickup_centroid)
            error = f' Error {move.error_before_px:.1f} -> {after:.1f} px ({after - move.error_before_px:+.1f} px).'
        self.app.client.log.append(
            f'[Wrist XY #{move.number}] Centroid after ({u:.1f}, {v:.1f}) px, '
            f'ΔUV ({du:+.1f}, {dv:+.1f}) px.{error} {timing}')

    def probe_s1(self, start, model, pose, step, reference, handle, *, target_base=None, fine_limit=None):
        probe = self.backlash
        limit = min(cfg.WRIST_BACKLASH_PROBE_MM, step, self.travel_left)
        if fine_limit is not None:
            limit = min(limit, fine_limit)
            start_ticks = pwm_ticks(start)
            effective_start = model.forward_pwm(tuple(tick / TICKS_PER_US for tick in start_ticks))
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
                if fine_limit is not None:
                    target_ticks = pwm_ticks(target)
                    if target_ticks == start_ticks:
                        break
                    effective_end = model.forward_pwm(tuple(tick / TICKS_PER_US for tick in target_ticks))
                    if math.dist(effective_start.tcp[:2], effective_end.tcp[:2]) > limit + 1e-8:
                        base -= probe.direction.value
                        continue
                    model.validate_path(tuple(tick / TICKS_PER_US for tick in start_ticks),
                                        tuple(tick / TICKS_PER_US for tick in target_ticks))
                    self.check_lower_clearance(effective_end)
                if math.dist(end.tcp[:2], reference.tcp[:2]) > self.local_xy_range():
                    raise ValueError('S1 backlash step would exceed the local XY range.')
                model.validate_path(start, target)
                self.spend_xy_travel(start, target, model, pose, handle)
                self.backlash_steps += 1
                self.message.set(f'S1 {probe.direction.name} backlash step {self.backlash_steps}. Checking centroid movement.')
                return
            base -= probe.direction.value
        if fine_limit is not None:
            raise XYPrecisionLimit('XY precision limit reached. No effective S1 probe fits the fine correction.')
        raise ValueError(f'S1 movement unconfirmed within the remaining travel and PWM resolution ({self.backlash_steps} backlash steps).')

    def continue_wrist_jog(self):
        self.pending = None
        jog = self.wrist_jog
        try:
            start, model, pose = self.pose()
            self.check_hover(pose)
            if start != self.expected or self.camera_index() != self.taught_camera:
                raise ValueError('Arm command or camera changed during the wrist jog.')
            handle = self.observe(self.taught_camera, verify_center=self.teach_view is not None)
            self.log_wrist_move_result(handle)
            if jog.finishing:
                self.finish_wrist_jog(jog, handle)
                return
            probe = self.backlash
            if not self.confirm_backlash_probe(handle, model):
                self.probe_s1(start, model, pose, jog.step, jog.reference, handle)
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
            self.spend_xy_travel(start, target, model, pose, handle, requested_xy=remaining_xy)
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
            target = self.observe(camera, collect_teach_view=not self.samples, verify_center=self.teach_view is not None)
            center = target.center
            deltas = self.teach_deltas
            if not self.samples:
                self.reference = HoverPose(pose.tcp, pose.pitch_deg, pose.roll_deg)
                self.pickup_centroid = center
                self.teach_view = target.teach_view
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
        self.settled_step()

    def capture_teach_view(self):
        """Record the centered silhouette at a saved Teach pose without changing its mapping."""
        if self.remaining or self.wrist_jog is not None:
            return
        try:
            profile = load_wrist_profile()
            camera = self.camera_index()
            lower = self.height_mode == 'Lower'
            alignment = None
            if profile is not None:
                alignment = profile.lower_alignment if lower else profile.alignment
            if (alignment is None or alignment.pickup_centroid is None or not alignment.matches_kinematics
                    or self.mapping is None or camera != profile.camera or camera != self.taught_camera
                    or self.reference != alignment.hover or self.pickup_centroid != alignment.pickup_centroid):
                raise ValueError('Load the saved XY reference for this height and camera first.')
            _, _, pose = self.pose()
            self.check_hover(pose)
            target = self.observe(camera, collect_teach_view=True)
            if self.frame_size != profile.frame_size:
                raise ValueError('Restore the saved wrist resolution.')
            error = math.dist(target.center, alignment.pickup_centroid)
            if error > cfg.PICKUP_CENTER_JITTER_PX:
                raise ValueError(f'Center the jaws at the saved Teach pose first. Centroid is {error:.1f} px away.')
            updated = replace(alignment, teach_view=target.teach_view)
            profile = replace(profile, lower_alignment=updated) if lower else replace(profile, alignment=updated)
            save_wrist_profile(profile)
            self.saved_profile = profile
            self.teach_view = updated.teach_view
            if self.preview is not None:
                self.preview.clear_samples()
            bias = self.teach_view.centroid_minus_rim
            source = 'rim offset unavailable' if bias is None else f'centroid minus rim ({bias[0]:+.1f}, {bias[1]:+.1f}) px'
            message = f'{self.height_mode} Teach view saved. Orange area {self.teach_view.area:,} px. {source}.'
            self.app.client.log.append(f'[Teach] {message}')
            self.message.set(message)
        except (ImportError, OSError, ValueError) as exc:
            self.message.set(str(exc))
        finally:
            self.release()

    def begin_xy(self, pose, *, clear_area=None):
        max_moves = cfg.WRIST_HOVER_XY_MAX_MOVES if self.height_mode == 'Hover' else cfg.WRIST_XY_MAX_MOVES
        step = self.step_mm()
        self.xy_reference = self.local_reference(pose)
        self.travel_left = min(self.local_xy_range(), max_moves * step)
        self.backlash_steps = 0
        self.xy_progress = WristProgress(clear_area=clear_area)
        self.observation_retries = 0
        self.xy_confirmation_error = None
        self.s1_confirmation_center = None
        self.xy_settling = None
        self.remaining = max_moves + 1
        self.expected = None

    def inspect_overhead_pose(self):
        """Compare overhead estimates from one frame without commanding motion."""
        if self.remaining or self.wrist_jog is not None:
            self.message.set('Wait for wrist motion to finish before inspection.')
            return

        import cv2

        from vision.board import board_to_arm, load_layout
        from vision.camera import locate_effector_from_tag_pose
        from vision.overhead_pickup import (empirical_hover_tag_height_mm, estimate_tcp_from_tag_ray,
                                            grip_point_from_arm_plane, observe_approach, tag_to_tcp_distance_mm)
        from vision.tracker import BoardTracker
        from vision.viewer import FrameSource

        try:
            start, model, pose = self.pose()
            gripper_pwm = self.app.rows[GRIPPER_MOTOR]['pulse']
            if gripper_pwm is None:
                raise ValueError('Inspection needs a known S6 pulse to identify the jaw position.')
            yaw = model.pwm_to_angles(start)[0]
            camera_index = int(self.overhead_entry.get())
            if camera_index < 0:
                raise ValueError('Use a nonnegative overhead camera index.')
            tracker = BoardTracker(load_layout())
            source = FrameSource(camera_index)
            try:
                for _ in range(4):
                    frame = source.read()
            finally:
                source.close()
            tracker.update(frame)
            camera = tracker.camera() if tracker.current_board else None
            if camera is None or tracker.gripper_tag is None:
                raise ValueError('Show the board markers and all four corners of Tag 4 in the overhead view.')
        except (OSError, ValueError, SystemExit, cv2.error) as exc:
            self.message.set(f'Overhead inspection failed. {exc}')
            return

        distance = tag_to_tcp_distance_mm(gripper_pwm)
        lines = [f'S6 {gripper_pwm} µs  |  FK yaw {yaw:.1f}°, pitch {pose.pitch_deg:.1f}°, roll {pose.roll_deg:.1f}°']

        def xyz(label, point):
            return f'{label}   X {point[0]:.1f}   Y {point[1]:.1f}   Z {point[2]:.1f} mm'

        def ray_report(label, *, tag_height_mm=None, pitch_deg=None, axial_mm=distance, source='manual'):
            used_pitch = pose.pitch_deg if pitch_deg is None else pitch_deg
            tcp, tag_height, (tag_x, tag_y) = estimate_tcp_from_tag_ray(
                camera, tracker.gripper_tag, closed_tcp_z_mm=pose.tcp[2], yaw_deg=yaw, pitch_deg=pose.pitch_deg,
                tag_to_tcp_mm=axial_mm, lateral_mm=model.lateral_mm, tag_height_mm=tag_height_mm,
                actual_pitch_deg=pitch_deg)
            height_source = 'calculated' if tag_height_mm is None else source
            pitch_source = 'FK' if pitch_deg is None else source
            return tcp, [
                xyz(label, tcp),
                f'Tag 4 center before offsets (arm frame)   X {tag_x:.1f}   Y {tag_y:.1f} mm',
                f'Tag height {tag_height:.1f} mm ({height_source})   |   Pitch {used_pitch:.1f}° ({pitch_source})'
                f'   |   Axial {axial_mm:.1f} mm',
            ]

        def override_report(tag_height_mm, pitch_deg):
            try:
                _, result = ray_report('Tag ray + FK (manual overrides)',
                                       tag_height_mm=tag_height_mm, pitch_deg=pitch_deg)
            except (ValueError, cv2.error) as exc:
                return f'Tag ray with overrides unavailable. {exc}'
            report = '\n'.join(result)
            self.app.client.log.append(f'[Overhead inspection overrides]\n{report}')
            return report

        lines.append(xyz('FK (closed reference)', pose.tcp))
        ray_tcp = pnp_tcp = None
        try:
            ray_tcp, result = ray_report('Tag ray + FK (calculated)')
            lines.extend(result)
        except (ValueError, cv2.error) as exc:
            lines.append(f'Tag ray + FK unavailable. {exc}')
        empirical_height = empirical_hover_tag_height_mm(pose.tcp, pose.pitch_deg, pose.roll_deg, gripper_pwm)
        if empirical_height is None:
            lines.append(self.empirical_hover_requirement())
        else:
            try:
                _, result = ray_report('Tag ray (empirical open Hover)', tag_height_mm=empirical_height,
                                       pitch_deg=cfg.EMPIRICAL_OVERHEAD_PITCH_DEG,
                                       axial_mm=cfg.EMPIRICAL_OVERHEAD_OPEN[1],
                                       source='empirical')
                lines.extend(result)
            except (ValueError, cv2.error) as exc:
                lines.append(f'Empirical Hover ray unavailable. {exc}')
        try:
            grip = locate_effector_from_tag_pose(camera, tracker.gripper_tag, grip_offset_mm=(0, 0, -distance))
            plane_xy = board_to_arm(grip.board_x, grip.board_y)
            grip_xy = grip_point_from_arm_plane(*plane_xy, model.lateral_mm, yaw_deg=yaw)
            pnp_tcp = (*grip_xy, grip.height_mm)
            lines.append(xyz(f'PnP ({distance:.1f} mm axial)', pnp_tcp))
        except (ValueError, cv2.error) as exc:
            lines.append(f'PnP with measured offset unavailable. {exc}')
        try:
            legacy = observe_approach(camera, None, tracker.gripper_tag)
            lines.append(xyz(f'Legacy PnP ({cfg.TAG_TO_EFFECTOR_MM:g} mm axial)',
                             (*legacy.grip_xy, legacy.grip_height_mm)))
        except (ValueError, cv2.error) as exc:
            lines.append(f'Legacy PnP unavailable. {exc}')
        if ray_tcp is not None and pnp_tcp is not None:
            dx, dy, dz = (a - b for a, b in zip(ray_tcp, pnp_tcp))
            lines.append(f'Ray minus PnP (same offset)   ΔX {dx:+.1f}   ΔY {dy:+.1f}   ΔZ {dz:+.1f} mm')
        report = '\n'.join(lines)
        self.app.client.log.append(f'[Overhead inspection]\n{report}')
        self.show_overhead_inspection(report, override_report)

    def show_overhead_inspection(self, report, override_report):
        window = tk.Toplevel(self)
        window.title('Inspect Overhead Pose')
        window.transient(self.winfo_toplevel())
        ttk.Label(window, text=report, padding=12, justify='left', wraplength=760).pack(fill='both', expand=True)
        overrides = ttk.Frame(window, padding=(12, 0))
        overrides.pack(fill='x')
        fields = []
        for column, label in enumerate(('Tag height above board (mm)', 'Actual gripper pitch (deg)')):
            ttk.Label(overrides, text=label).grid(row=0, column=column, sticky='w', padx=(0, 8))
            entry = ttk.Entry(overrides, width=12)
            entry.grid(row=1, column=column, sticky='w')
            fields.append(entry)
        result = tk.StringVar(window)
        ttk.Label(window, textvariable=result, padding=12, justify='left', wraplength=760).pack(fill='x')

        def apply_overrides(_event=None):
            try:
                values = [entry.get().strip().replace(',', '.') for entry in fields]
                height, pitch = (float(value) if value else None for value in values)
            except ValueError:
                result.set('Enter a numeric tag height or pitch. Leave either field blank to use its calculated value.')
                return
            result.set('' if height is None and pitch is None else override_report(height, pitch))

        for entry in fields:
            entry.bind('<Return>', apply_overrides)
        ttk.Button(overrides, text='Apply overrides', command=apply_overrides).grid(row=1, column=2, sticky='w')
        ttk.Button(window, text='Close', command=window.destroy).pack(pady=(0, 10))

    @staticmethod
    def empirical_hover_requirement():
        z, pitch, roll = cfg.EMPIRICAL_OVERHEAD_HOVER
        return (f'Empirical Hover requires Z {z:g} mm, pitch {pitch:g}°, roll {roll:g}° '
                f'(within 1 mm or 1°), and S6 {cfg.EMPIRICAL_OVERHEAD_OPEN[0]} µs.')

    def empirical_approach_height(self, pose):
        from vision.overhead_pickup import empirical_hover_tag_height_mm

        s6 = self.app.rows[GRIPPER_MOTOR]['pulse']
        height = empirical_hover_tag_height_mm(pose.tcp, pose.pitch_deg, pose.roll_deg, s6)
        if height is None:
            raise ValueError(self.empirical_hover_requirement())
        return height

    def selected_overhead_cell(self):
        text = self.cell_entry.get().strip()
        if not text:
            return None
        row, col = map(int, text.split(','))
        if not all(0 <= value < cfg.GRID_CELLS for value in (row, col)):
            raise ValueError('Enter a zero-based board cell as row,column.')
        return row, col

    def start_approach(self, *, empirical=False, cell_override=None):
        if self.remaining or self.wrist_jog is not None:
            return
        if not empirical and self.height_mode != 'Hover':
            self.message.set('Select the Hover XY reference before the overhead approach.')
            return
        if not empirical and (self.mapping is None or self.pickup_centroid is None):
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

            camera = int(self.overhead_entry.get())
            if camera < 0:
                raise ValueError('Use a nonnegative overhead camera index.')
            wrist_camera = self.camera_index()
            if not empirical and wrist_camera != self.taught_camera:
                raise ValueError('Restore the taught wrist camera before approaching.')
            if camera == wrist_camera:
                raise ValueError('Choose a different index for the overhead camera.')
            cell = cell_override if cell_override is not None else self.selected_overhead_cell()
            pose = self.pose()[2]
            handoff_reference = None
            handoff_view = None
            frame_size = self.frame_size
            if empirical:
                self.empirical_approach_height(pose)
                if self.pick_lift.active:
                    profile = self.pick_lift.profile
                    handoff_reference = profile.alignment.pickup_centroid
                    handoff_view = profile.alignment.teach_view
                    frame_size = profile.frame_size
            else:
                self.check_hover(pose)
                handoff_reference = self.pickup_centroid
                handoff_view = self.teach_view
            if handoff_reference is not None and (
                    not math.isfinite(cfg.APPROACH_HANDOFF_MAX_ERROR_PX) or cfg.APPROACH_HANDOFF_MAX_ERROR_PX <= 0):
                raise ValueError('Set APPROACH_HANDOFF_MAX_ERROR_PX to a positive finite pixel distance.')
            origin = HoverPose(pose.tcp, pose.pitch_deg, pose.roll_deg)
            tracker = BoardTracker(load_layout())
            self.close_preview()
            self.approach = OverheadRun(tracker, self.piece_entry.get(), cell, origin, FrameSource(camera),
                                        empirical=empirical, wrist_camera=wrist_camera,
                                        handoff_reference=handoff_reference, handoff_view=handoff_view)
            if empirical:
                self.frame_size = frame_size
                self.capture = FrameSource(wrist_camera, frame_size=frame_size, wrist=True)
        except (ImportError, OSError, ValueError, SystemExit) as exc:
            self.stop(str(exc))
            return
        self.approach_step()

    def observe_taught_wrist_acquisition(self):
        from vision.pickup import OrangeTargetOccluded, OrangeTargetUnavailable, OrangeTargetUnstable

        camera = self.camera_index()
        if camera != self.taught_camera:
            raise ValueError('Wrist camera settings changed during the approach.')
        try:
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
        self.release_overhead()
        self.settled_step(first_target=target)

    def hold_for_wrist(self, start, reason):
        approach = self.approach
        if approach.wrist_retries >= cfg.WRIST_XY_SETTLE_RETRIES:
            self.stop('Wrist target not acquired. Detection did not settle while holding at Hover.')
            return True
        approach.wrist_retries += 1
        self.expected = start
        message = self.approach_status(f'{reason} Wrist retry '
                                       f'({approach.wrist_retries}/{cfg.WRIST_XY_SETTLE_RETRIES}).')
        self.message.set(message)
        self.app.client.log.append(f'[Overhead] {message}')
        self.pending = self.after(cfg.APPROACH_SETTLE_MS, self.approach_step)
        return True

    def approach_step(self):
        import cv2
        from vision.overhead_pickup import (ApproachObservation, GripperTagUnavailable, approach_correction,
                                            estimate_tcp_from_tag_ray, observe_approach, observe_overhead_piece,
                                            observe_overhead_pieces, select_overhead_piece, visible_locked_piece_xy)

        self.pending = None
        approach = self.approach
        if approach is None:
            return
        approach.overhead_error_mm = None
        approach.wrist_error_px = None
        approach.wrist_status = 'checking'
        approach.progress.change_px = None
        try:
            start, model, pose = self.pose()
            if approach.empirical:
                tag_height = self.empirical_approach_height(pose)
            else:
                self.check_hover(pose)
            if self.expected is not None and start != self.expected:
                raise ValueError('Arm command changed during the overhead approach.')
            first_observation = approach.target is None
            if approach.empirical:
                try:
                    wrist = self.observe_wrist_acquisition(approach.wrist_camera)
                except (OSError, ValueError, SystemExit, cv2.error) as exc:
                    approach.wrist_status = 'check failed'
                    raise ValueError(f'Wrist camera check failed. {exc}') from exc
            else:
                wrist = self.observe_taught_wrist_acquisition()
            self.record_approach_wrist(wrist)
            for _ in range(4):
                frame = approach.source.read()
            try:
                if approach.empirical:
                    camera, pieces = observe_overhead_pieces(frame, approach.tracker)
                else:
                    camera, piece_xy = observe_overhead_piece(frame, approach.tracker, approach.kind, approach.cell)
            except ValueError:
                # A locked wrist target can still end the approach when the overhead board pose is lost.
                if not first_observation and self.finish_or_hold_for_wrist(start, wrist, pose):
                    return
                raise
            if approach.empirical:
                if first_observation:
                    approach.locked_piece = select_overhead_piece(pieces, approach.kind, approach.cell)
                    piece_xy = approach.locked_piece.xy if approach.locked_piece is not None else None
                approach.update_piece_counts(pieces)
                if not first_observation:
                    piece_xy = visible_locked_piece_xy(approach.locked_piece, pieces, approach.same_kind_count)
            if first_observation:
                if piece_xy is None:
                    message = 'The overhead camera cannot see the selected piece.'
                    if not approach.empirical:
                        message += ' If it is already under the jaws, use Align XY.'
                    raise ValueError(message)
                approach.target = piece_xy
                self.app.client.log.append(f'[Overhead] Saved {approach.kind} at arm X {piece_xy[0]:.1f}, '
                                           f'Y {piece_xy[1]:.1f} mm (cell filter {approach.cell}).')
            yaw_deg = model.pwm_to_angles(start)[0]
            try:
                if approach.empirical:
                    if approach.tracker.gripper_tag is None:
                        raise GripperTagUnavailable('Gripper tag 4 could not be decoded in the overhead frame.')
                    pitch = cfg.EMPIRICAL_OVERHEAD_PITCH_DEG
                    tcp, _, _ = estimate_tcp_from_tag_ray(
                        camera, approach.tracker.gripper_tag, closed_tcp_z_mm=pose.tcp[2], yaw_deg=yaw_deg,
                        pitch_deg=pose.pitch_deg, tag_to_tcp_mm=cfg.EMPIRICAL_OVERHEAD_OPEN[1],
                        lateral_mm=model.lateral_mm, tag_height_mm=tag_height, actual_pitch_deg=pitch)
                    observation = ApproachObservation(piece_xy, tcp[:2], tcp[2], abs(pitch + 90.0))
                    expected_z = pose.tcp[2]
                    stop_error_mm = cfg.EMPIRICAL_APPROACH_MIN_ERROR_MM
                else:
                    expected_z = self.approach_hover_height(pose)
                    observation = observe_approach(camera, piece_xy, approach.tracker.gripper_tag,
                                                   expected_z=expected_z, commanded_yaw_pitch=(yaw_deg, pose.pitch_deg))
                    stop_error_mm = cfg.APPROACH_MIN_ERROR_MM
            except GripperTagUnavailable:
                if not self.finish_or_hold_for_wrist(start, wrist, pose):
                    self.wait_for_approach_tag(start)
                return
            approach.tag_retries = 0
            approach.overhead_error_mm = math.dist(approach.target, observation.grip_xy)
            delta = approach_correction(observation, pose.tcp[2], approach.target, expected_z=expected_z,
                                        stop_error_mm=stop_error_mm)
            if self.finish_or_hold_for_wrist(start, wrist, pose):
                return
            if delta is None:
                self.stop(f'Wrist target not acquired. Overhead estimate reached the {stop_error_mm:g} mm limit.')
                return
            if self.remaining == 1:
                raise ValueError('Overhead approach reached its move limit.')
            delta = tuple(approach.progress.step_scale * axis for axis in delta)
            x, y = pose.tcp[:2]
            self.expected = self.move_xy(start, model, x + delta[0], y + delta[1], approach.origin,
                                         range_mm=cfg.APPROACH_RANGE_MM)
            approach.moves += 1
            message = self.approach_status(f'Overhead approach move {approach.moves}: '
                                           f'commanded dX {delta[0]:+.1f}, dY {delta[1]:+.1f} mm.')
            self.app.client.log.append(f'[Overhead] {message}')
            self.remaining -= 1
            self.message.set(message)
        except (OSError, ValueError, SystemExit, cv2.error) as exc:
            self.stop(f'Overhead approach stopped. {exc}')

    def wait_for_approach_tag(self, start):
        approach = self.approach
        if approach.tag_retries == cfg.APPROACH_TAG_RETRIES:
            self.stop('Overhead approach stopped. Tag 4 could not be decoded after waiting at the settled pose.')
            return
        approach.tag_retries += 1
        self.expected = start
        message = self.approach_status(f'Holding position and looking for tag 4 '
                                       f'({approach.tag_retries}/{cfg.APPROACH_TAG_RETRIES}).')
        self.app.client.log.append(f'[Overhead] {message}')
        self.message.set(message)
        self.pending = self.after(cfg.APPROACH_SETTLE_MS, self.approach_step)

    def alignment_pose(self):
        camera = self.camera_index()
        if camera != self.taught_camera:
            raise ValueError('Wrist camera changed. Reset and teach again.')
        start, model, pose = self.pose()
        self.check_hover(pose)
        reference = self.xy_reference
        range_mm = self.local_xy_range()
        if math.dist(pose.tcp[:2], reference.tcp[:2]) > range_mm:
            raise ValueError(f'Arm is outside the {range_mm:g} mm local XY range.')
        if self.expected is not None and start != self.expected:
            raise ValueError('Arm command changed during alignment.')
        return camera, start, model, pose, reference

    def schedule_settled_step(self, delay_ms, *, started_at=None, retry_target=None):
        started_at = monotonic() if started_at is None else started_at
        self.xy_settling = WristSettling(started_at + cfg.WRIST_XY_SETTLE_TIMEOUT_MS / 1000, retry_target=retry_target)
        self.pending = self.after(delay_ms, self.settled_step)

    @staticmethod
    def xy_settle_timeout_message():
        return f'Wrist centroid did not settle within {cfg.WRIST_XY_SETTLE_TIMEOUT_MS / 1000:g} s.'

    def settled_step(self, *, first_target: 'OrangeComponent | None' = None):
        from statistics import median

        from vision.pickup import OrangeTargetOccluded, OrangeTargetUnstable, overlapping_bounds

        self.pending = None
        try:
            camera, start, _, _, _ = self.alignment_pose()
            self.expected = start
            state = self.xy_settling
            if state is None:
                state = WristSettling(monotonic() + cfg.WRIST_XY_SETTLE_TIMEOUT_MS / 1000)
                self.xy_settling = state

            if monotonic() >= state.deadline:
                raise WristSettleTimeout(self.xy_settle_timeout_message())
            try:
                target = (first_target if first_target is not None
                          else self.observe(camera, allow_coarse=True, deadline=state.deadline, verify_center=True,
                                            clear_area=self.xy_progress.clear_area))
                if not target.reliable_center:
                    raise OrangeTargetOccluded(target)
            except (OrangeTargetOccluded, OrangeTargetUnstable) as exc:
                state.windows.clear()
                self.xy_progress.change_px = None
                detail = str(exc)
            else:
                windows = state.windows
                previous = windows[-1] if windows else state.retry_target
                if previous is not None and not overlapping_bounds(previous.bounds, target.bounds):
                    raise ValueError('Orange target changed while waiting for XY to settle.')
                if target.clipped:
                    self.check_alignment_visibility(target)
                if windows and (windows[-1].clipped != target.clipped
                                or windows[-1].center_quality != target.center_quality):
                    windows.clear()
                windows.append(target)
                spread = max(math.dist(a.center, b.center) for a in windows for b in windows)
                allowed_spread = (cfg.WRIST_LOWER_XY_SETTLE_SPREAD_PX if self.height_mode == 'Lower'
                                  else cfg.WRIST_HOVER_XY_SETTLE_SPREAD_PX)
                while spread > allowed_spread:
                    windows.pop(0)
                    spread = max(math.dist(a.center, b.center) for a in windows for b in windows)
                need = cfg.WRIST_XY_SETTLE_WINDOWS
                detail = (f'Centroid ({target.center[0]:.1f}, {target.center[1]:.1f}) px, '
                          f'{len(windows)}/{need} agreeing series, spread {spread:.1f}/{allowed_spread:g} px. '
                          f'{target.center_status()}')
                if len(windows) >= need and monotonic() < state.deadline:
                    center = tuple(median(values) for values in zip(*(sample.center for sample in windows)))
                    elapsed = cfg.WRIST_XY_SETTLE_TIMEOUT_MS + (monotonic() - state.deadline) * 1000
                    self.app.client.log.append(f'[Wrist settle] Accepted after {elapsed:.0f} ms. {detail}')
                    self.xy_settling = None
                    self.step(first_target=replace(target, center=center))
                    return
            self.message.set(f'Holding for wrist centroid to settle. {detail}')
            self.app.client.log.append(f'[Wrist settle] {detail} {self.xy_progress.status()}')
            remaining_ms = int((state.deadline - monotonic()) * 1000)
            if remaining_ms <= 0:
                raise WristSettleTimeout(self.xy_settle_timeout_message())
            self.pending = self.after(min(cfg.WRIST_XY_SETTLE_POLL_MS, remaining_ms), self.settled_step)
        except WristSettleTimeout as exc:
            latest = state.windows[-1] if state.windows else None
            if state.retry_target is None and latest is not None and latest.reliable_center and not latest.clipped:
                message = f'{exc} Retrying once while holding position. {latest.center_status()}'
                self.app.client.log.append(f'[Wrist settle] {message}')
                self.message.set(message)
                self.schedule_settled_step(0, retry_target=latest)
            else:
                message = f'XY stopped. {exc}'
                self.app.client.log.append(f'[Wrist settle] {message}')
                self.stop(message)
        except (ImportError, ValueError) as exc:
            self.app.client.log.append(f'[Wrist settle] {exc}')
            self.stop(str(exc))

    def check_alignment_visibility(self, target):
        if target.clipped and (self.xy_progress.error_px is not None or self.xy_confirmation_error is not None
                               or self.s1_confirmation_center is not None):
            raise ValueError('The orange handle became partly hidden during XY alignment. Restore it to view.')

    def finish_alignment(self, message):
        if self.pick_lift.active:
            self.end_wrist_stage(message)
            self.pick_lift.alignment_complete(message)
        else:
            self.stop(message)

    def step(self, *, first_target: 'OrangeComponent | None' = None):
        self.pending = None
        try:
            from vision.pickup import OrangeTargetOccluded, OrangeTargetUnstable

            camera, start, model, pose, reference = self.alignment_pose()
            try:
                target = (first_target if first_target is not None
                          else self.observe(camera, allow_coarse=True, verify_center=True,
                                            clear_area=self.xy_progress.clear_area))
                if not target.reliable_center:
                    raise OrangeTargetOccluded(target)
            except (OrangeTargetOccluded, OrangeTargetUnstable) as exc:
                if self.wrist_move is not None:
                    self.app.client.log.append(f'[Wrist XY #{self.wrist_move.number}] After-move centroid unstable.')
                if self.observation_retries >= cfg.WRIST_XY_SETTLE_RETRIES:
                    raise
                self.observation_retries += 1
                self.expected = start
                self.message.set(f'Waiting for the orange center before the next XY move. {exc}')
                self.pending = self.after(cfg.WRIST_SETTLE_MS, self.step)
                return
            self.observation_retries = 0
            self.log_wrist_move_result(target)
            center = target.center
            pickup = self.pickup_centroid
            error = math.dist(center, pickup)
            candidate = self.xy_confirmation_error
            probe_center = self.s1_confirmation_center
            self.app.client.log.append(f'[Wrist XY] Error {error:.1f} px at PWM {start} µs. '
                                       f'Center ({center[0]:.1f}, {center[1]:.1f}) px. {target.center_status()}')
            self.check_alignment_visibility(target)
            if probe_center is not None:
                drift = math.dist(probe_center, center)
                self.app.client.log.append(f'[Wrist S1] Centroid drift after the {cfg.WRIST_XY_CONFIRM_MS} ms '
                                           f'confirmation wait: {drift:.1f} px.')
                if drift > cfg.PICKUP_CENTER_JITTER_PX:
                    raise ValueError(f'Orange center shifted {drift:.1f} px while holding after the S1 probe.')
                self.s1_confirmation_center = None
            if candidate is not None and error > candidate + cfg.PICKUP_CENTER_JITTER_PX:
                if error - candidate >= cfg.WRIST_XY_STOP_INCREASE_PX:
                    raise ValueError(f'XY error drifted from {candidate:.1f} to {error:.1f} px while holding position.')
                self.xy_confirmation_error = None
                candidate = None
            progress = self.xy_progress
            if not target.clipped:
                progress.update_area(target)
                action = progress.update_error(error)
                self.app.client.log.append(f'[Wrist XY] {progress.status()} | {action.value}.')
                if action == WristErrorAction.STOP:
                    raise ValueError(f'XY stopped after a wrist error increase. {progress.status()}')
                if action == WristErrorAction.CONFIRM:
                    self.expected = start
                    self.message.set('XY error rose. Holding for a second reading.')
                    self.schedule_settled_step(cfg.WRIST_XY_CONFIRM_MS)
                    return
            tolerance = self.xy_tolerance()
            # Keep the same fine-correction band and post-S1 confirmation checks at both heights.
            near_fine_tolerance = error <= cfg.WRIST_LOWER_XY_ALIGNMENT_PX + cfg.PICKUP_CENTER_JITTER_PX
            if (self.backlash is not None and self.confirm_backlash_probe(target, model)
                    and not target.clipped and not near_fine_tolerance):
                self.s1_confirmation_center = center
                self.expected = start
                self.message.set('Checking the orange center after S1 movement.')
                self.schedule_settled_step(cfg.WRIST_XY_CONFIRM_MS)
                return
            if error <= tolerance:
                if target.clipped:
                    self.stop('Orange patch is centered. Show the whole handle for final XY alignment.')
                    return
                if candidate is not None and candidate <= tolerance:
                    self.finish_alignment(f'XY alignment complete within {error:.1f} px.')
                    return
            # Check readings just outside tolerance before making a small correction.
            if (not target.clipped and (near_fine_tolerance or error <= tolerance)
                    and (candidate is None or error <= tolerance)):
                self.xy_confirmation_error = error
                self.expected = start
                self.message.set('Checking that XY alignment holds.')
                self.schedule_settled_step(cfg.WRIST_XY_CONFIRM_MS)
                return
            self.xy_confirmation_error = None
            if self.remaining == 1 or self.travel_left <= 1e-8:
                if not target.clipped:
                    self.stop(f'XY step or travel limit reached with {error:.1f} px remaining '
                              f'({self.backlash_steps} S1 backlash steps).')
                else:
                    self.stop('Coarse step limit reached before the entire orange handle was visible.')
                return
            step = min(self.step_mm() * progress.step_scale, self.travel_left)
            if target.clipped:
                step = min(step, cfg.WRIST_COARSE_STEP_MM)
            mapping = self.mapping_at(pose.tcp[:2], model)
            pixel_error = (pickup[0] - center[0], pickup[1] - center[1])
            wrist_delta = pixel_error @ mapping
            delta = 0.5 * progress.step_scale * wrist_delta
            unbounded_mm = math.hypot(*delta)
            if unbounded_mm <= 1e-8:
                raise XYPrecisionLimit('XY precision limit reached. The taught mapping gives no measurable correction.')
            delta *= min(1.0, step / unbounded_mm)
            requested_mm = math.hypot(*delta)
            fine = not target.clipped and (near_fine_tolerance or unbounded_mm <= cfg.WRIST_XY_FINE_MOVE_MM)
            # Fine moves may use up to the full undamped correction, but still respect Step.
            fine_limit = min(step, 2.0 * requested_mm) if fine else None
            x, y = pose.tcp[:2] + delta
            try:
                end = self.xy_target(start, model, x, y, reference)
            except ValueError:
                if not fine:
                    raise
                end = None
            if end is not None and end[0] != start[0] and pwm_ticks(end)[0] == pwm_ticks(start)[0]:
                # Keep the commanded base angle fixed when the hardware base angle cannot change.
                if fine or end[1:] != start[1:]:
                    end = (start[0], *end[1:])
                    if not fine:
                        model.validate_path(start, end)
            if fine:
                end = self.fine_xy_target(start, end, model, pose, reference, pixel_error, mapping, fine_limit)
                if end is None:
                    raise XYPrecisionLimit(f'XY precision limit reached at {error:.1f} px. '
                                           f'No safe PWM step improves the estimate within {fine_limit:.3f} mm.')
            direction = S1Direction.from_move(start, end)
            if not fine and direction != S1Direction.UNKNOWN and self.backlash is None and not target.clipped:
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
                self.probe_s1(start, model, pose, step, reference, target, target_base=end[0], fine_limit=fine_limit)
                return
            self.spend_xy_travel(start, end, model, pose, target, requested_xy=delta)
            self.remaining -= 1
            stage = 'Centroid alignment' if not target.clipped else 'Coarse orange alignment'
            self.message.set(f'{stage}, {error:.1f} px from pickup point.')
        except (ImportError, ValueError) as exc:
            self.app.client.log.append(f'[Wrist XY] {exc}')
            if (isinstance(exc, XYPrecisionLimit) and self.pick_lift.phase == PickPhase.LOWER_ALIGN
                    and first_target is not None and not target.clipped
                    and error <= motion_config.PICK_LIFT_LOWER_PRECISION_PX):
                try:
                    self.finish_alignment(f'Accepted stable precision limit at {error:.1f} px.')
                except ValueError as transition_error:
                    self.stop(str(transition_error))
                return
            self.stop(str(exc))

    def motion_event(self, stage):
        if self.pick_lift.active and self.pick_lift.sync_event(stage):
            return
        if (not self.remaining and self.wrist_jog is None) or stage == 'moving':
            return
        if stage == 'done':
            callback = self.approach_step if self.approach is not None else self.step
            if self.wrist_jog is not None:
                callback = self.continue_wrist_jog
            if self.approach is not None:
                delay_ms = cfg.APPROACH_SETTLE_MS
            elif self.wrist_jog is not None:
                delay_ms = cfg.WRIST_SETTLE_MS
            else:
                delay_ms = cfg.WRIST_XY_POST_SYNC_SETTLE_MS
            if self.wrist_move is not None:
                if self.wrist_move.done_at is not None:
                    return
                self.wrist_move.done_at = monotonic()
                elapsed = (self.wrist_move.done_at - self.wrist_move.sent_at) * 1000
                self.app.client.log.append(f'[Wrist XY #{self.wrist_move.number}] Sync done after {elapsed:.0f} ms. '
                                           f'Waiting {delay_ms} ms before camera capture.')
            if self.approach is None and self.wrist_jog is None:
                done_at = self.wrist_move.done_at if self.wrist_move is not None else None
                self.schedule_settled_step(delay_ms, started_at=done_at)
            else:
                self.pending = self.after(delay_ms, callback)
        else:
            self.stop('Alignment stopped by the controller.')
