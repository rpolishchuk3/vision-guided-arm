"""Closed-loop XY alignment at a taught wrist hover pose."""

from dataclasses import dataclass, replace
import math
import tkinter as tk
from tkinter import ttk
from typing import TYPE_CHECKING

from config import vision_config as cfg
from config.vision_config import PICKUP_MIN_RADIUS_PX, WRIST_CAMERA_ABOVE_TCP_MM, WRIST_CAMERA_INDEX
from vision.wrist_profile import (HoverPose, WristAlignment, WristProfile, load_wrist_color, load_wrist_profile,
                                  save_wrist_profile)

if TYPE_CHECKING:
    from vision.pickup import WristTarget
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


class WristServo(ttk.LabelFrame):
    def __init__(self, parent, app):
        super().__init__(parent, text='Wrist alignment', padding=8)
        self.app = app
        self.samples = []
        self.mapping = None
        self.reference = None
        self.frame_size = None
        self.capture = None
        self.preview = None
        self.pending = None
        self.expected = None
        self.remaining = 0
        self.approach = None
        self.coarse_min_pixels = cfg.PICKUP_COARSE_MIN_PIXELS
        self.message = tk.StringVar(value='Enter the pickup pixel, then teach three hover positions.')
        row = ttk.Frame(self)
        row.pack(fill='x')
        self.fields = []
        for label, default in (('Camera', str(WRIST_CAMERA_INDEX)), ('Pickup U', ''), ('Pickup V', ''),
                               ('Handle radius (px)', '')):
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
        ttk.Label(self, textvariable=self.message, wraplength=740).pack(anchor='w')
        self.load()

    def load(self):
        try:
            profile = load_wrist_profile()
            if profile is None:
                return
            radius = '' if profile.radius is None else str(profile.radius)
            camera_fields = (profile.camera, *profile.pickup, radius)
            for field, value in zip(self.fields + [self.step_entry], (*camera_fields, profile.step_mm)):
                field.delete(0, tk.END)
                field.insert(0, str(value))
            self.offset_entry.delete(0, tk.END)
            self.offset_entry.insert(0, f'{profile.camera_above_tcp_mm:g}')
            self.coarse_min_pixels = profile.coarse_min_pixels
            self.frame_size = profile.frame_size
            if profile.alignment is None:
                self.message.set('Wrist camera settings loaded. Teach three hover positions once.')
                return

            import numpy as np

            self.taught_settings = profile.settings
            self.reference = profile.alignment.hover
            self.mapping = np.asarray(profile.alignment.mapping)
            self.message.set(self.ready_message('Saved calibration loaded'))
        except (OSError, ImportError, ValueError) as exc:
            self.message.set(f'Could not load wrist calibration: {exc}')

    def ready_message(self, status):
        x, y, z = self.reference.tcp
        return (f'{status}. Hover near X {x:.1f}, Y {y:.1f}, Z {z:.1f} mm, '
                f'pitch {self.reference.pitch_deg:.1f}°, roll {self.reference.roll_deg:.1f}°. Then click Align XY.')

    def save(self):
        if self.remaining:
            return
        try:
            offset = float(self.offset_entry.get().strip().replace(',', '.'))
            if not math.isfinite(offset):
                raise ValueError('Enter a finite lens-to-grip offset in millimeters.')
            step = self.step_mm()
            min_pixels = self.coarse_min_pixels
            if self.mapping is None:
                saved = load_wrist_profile()
                if saved is None:
                    self.message.set('Save the pickup point in wrist setup or finish Teach first.')
                    return
                save_wrist_profile(replace(saved, step_mm=step, camera_above_tcp_mm=offset,
                                           coarse_min_pixels=min_pixels))
                self.message.set('Lens offset, jog step and minimum orange pixels saved.')
                return
            settings = self.settings()
            if settings != self.taught_settings:
                raise ValueError('Camera settings changed. Restore them or reset and teach again.')
            mapping = tuple(tuple(float(value) for value in row) for row in self.mapping)
            alignment = WristAlignment(self.reference, mapping)
            profile = WristProfile(*settings, self.frame_size, step, alignment, offset, coarse_min_pixels=min_pixels)
            try:
                previous = load_wrist_profile()
            except ValueError:
                previous = None
            if (previous is not None and previous.settings == profile.settings
                    and previous.frame_size == profile.frame_size):
                profile = replace(profile, grasp_radius_px=previous.grasp_radius_px)
            save_wrist_profile(profile)
            self.message.set(self.ready_message('Calibration ready and saved'))
        except (OSError, ValueError) as exc:
            self.message.set(f'Could not save wrist settings: {exc}')

    def settings(self):
        camera, u, v = (int(field.get()) for field in self.fields[:3])
        if min(camera, u, v) < 0:
            raise ValueError('Use nonnegative camera and pixel coordinates.')
        radius_text = self.fields[3].get().strip().replace(',', '.')
        radius = float(radius_text) if radius_text else None
        if radius is not None and not (math.isfinite(radius) and radius >= PICKUP_MIN_RADIUS_PX):
            raise ValueError(f'Enter a handle radius of at least {PICKUP_MIN_RADIUS_PX} pixels, or leave it empty.')
        return camera, (u, v), radius

    def step_mm(self):
        step = float(self.step_entry.get().strip().replace(',', '.'))
        if not 0 < step <= 2.0:
            raise ValueError('Enter a step greater than zero and at most 2 mm.')
        return step

    def open_preview(self):
        if self.remaining:
            self.message.set('Wait for alignment to finish before opening the preview.')
            return
        if self.preview is not None:
            self.preview.lift()
            return
        try:
            from gui.wrist_preview import WristPreview

            self.preview = WristPreview(self, self.settings())
        except (ImportError, OSError, ValueError, SystemExit, tk.TclError) as exc:
            self.message.set(str(exc))

    def close_preview(self):
        if self.preview is not None:
            preview = self.preview
            self.preview = None
            preview.close()

    def observe(self, camera, pickup, radius, *, allow_coarse=False):
        from vision.pickup import (WristTarget, coarse_orange_centers, orange_centers, stable_orange_center,
                                   stable_wrist_target)
        from vision.viewer import FrameSource

        if self.preview is not None and self.preview.settings != (camera, pickup, radius):
            raise ValueError('Wrist settings changed. Reopen Preview wrist before teaching.')
        use_coarse = allow_coarse and radius is not None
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
            for _ in range(4):
                source.read()
            samples = []
            coarse_samples = []
            for _ in range(cfg.PICKUP_SAMPLE_FRAMES):
                frame = source.read()
                frame_size = self.validate_wrist_frame(frame, pickup, radius)
                samples.append(orange_centers(frame, radius, color=color))
                if use_coarse:
                    coarse = coarse_orange_centers(frame, radius, min_pixels=self.coarse_min_pixels, color=color)
                    coarse_samples.append(coarse)
        except (OSError, SystemExit) as exc:
            raise ValueError(str(exc)) from exc
        if radius is None:
            target = WristTarget(stable_orange_center(samples), False)
        else:
            target = stable_wrist_target(samples, coarse_samples)
        self.frame_size = frame_size
        return target

    def validate_wrist_frame(self, frame, pickup, radius):
        frame_size = frame.shape[1], frame.shape[0]
        if self.frame_size is not None and self.frame_size != frame_size:
            raise ValueError('Wrist resolution changed. Restore the saved resolution or reset and teach again.')
        if pickup[0] >= frame_size[0] or pickup[1] >= frame_size[1]:
            raise ValueError('Pickup pixel is outside the wrist frame.')
        if radius is not None and radius > min(frame_size) / 2:
            raise ValueError('Handle radius is too large for the wrist frame.')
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
        if self.remaining:
            self.message.set(message)
        self.remaining = 0
        self.expected = None
        self.release_overhead()
        self.release()

    def reset(self):
        if self.remaining:
            return
        self.samples.clear()
        self.mapping = None
        self.reference = None
        self.frame_size = None
        self.message.set('Teach the starting hover, then an X jog and a Y jog. The saved profile is kept until you finish.')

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
        if self.remaining:
            return
        if not self.app.sync_supported:
            self.message.set('Jog requires an ESP32 bridge with synchronized motion support.')
            return
        try:
            start, model, pose = self.pose()
            reference = pose
            if self.samples and self.mapping is None:
                self.check_hover(pose)
                reference = self.reference
            x, y = pose.tcp[:2]
            step = self.step_mm()
            self.move_xy(start, model, x + dx * step, y + dy * step, reference)
            if self.preview is not None:
                self.preview.clear_samples()
            self.message.set('Wait for the arm to stop. Check that the orange center is in view.')
        except ValueError as exc:
            self.message.set(str(exc))

    def move_xy(self, start, model, x, y, reference, *, range_mm=cfg.WRIST_TEACH_RANGE_MM):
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
            self.app.move_cartesian(start, candidate.pwm)
            if not self.app.syncing:
                raise ValueError('Controller did not accept the move.')
            return candidate.pwm
        raise ValueError('No valid move at the current pose and servo resolution.')

    def teach(self):
        if self.remaining:
            return
        if self.mapping is not None:
            self.message.set('Reset before teaching a new alignment.')
            return
        try:
            import numpy as np

            settings = self.settings()
            _, _, pose = self.pose()
            if self.samples:
                if settings != self.taught_settings:
                    raise ValueError('Reset after changing camera, pickup pixel or handle radius.')
                self.check_hover(pose)
            center = self.observe(*settings).center
            if not self.samples:
                self.reference = HoverPose(pose.tcp, pose.pitch_deg, pose.roll_deg)
            samples = self.samples + [(pose, center)]
            if len(samples) == 3:
                xy = np.array([sample[0].tcp[:2] for sample in samples])
                pixels = np.array([sample[1] for sample in samples])
                xy_delta = xy[1:] - xy[0]
                pixel_delta = pixels[1:] - pixels[0]
                if (min(np.linalg.svd(xy_delta, compute_uv=False)) < 0.1
                        or np.linalg.cond(xy_delta) > 10.0
                        or min(np.linalg.svd(pixel_delta, compute_uv=False)) < 3.0
                        or np.linalg.cond(pixel_delta) > 10.0):
                    raise ValueError('Teach two distinct directions with visible pixel movement.')
                self.mapping = np.linalg.solve(pixel_delta, xy_delta)
            self.samples = samples
            self.taught_settings = settings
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
        if self.remaining:
            return
        if self.mapping is None or not self.app.sync_supported:
            self.message.set('Teach alignment first and connect a bridge with synchronized motion.')
            return
        self.close_preview()
        self.remaining = 9
        self.step()

    def start_approach(self):
        if self.remaining:
            return
        if self.mapping is None or not self.app.sync_supported:
            self.message.set('Teach wrist alignment and connect a bridge with synchronized motion first.')
            return
        self.remaining = cfg.APPROACH_MAX_MOVES + 1
        try:
            from vision.board import load_layout
            from vision.tracker import BoardTracker
            from vision.viewer import FrameSource

            settings = self.settings()
            if settings != self.taught_settings:
                raise ValueError('Restore the taught wrist camera settings before approaching.')
            if settings[2] is None:
                raise ValueError('Save the handle radius in wrist setup before approaching.')
            camera = int(self.overhead_entry.get())
            if camera < 0 or camera == settings[0]:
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

        settings = self.settings()
        if settings != self.taught_settings:
            raise ValueError('Wrist camera settings changed during the approach.')
        try:
            target = self.observe(*settings, allow_coarse=True)
        except OrangeTargetUnavailable:
            return False
        if math.dist(pose.tcp[:2], self.reference.tcp[:2]) > cfg.WRIST_TEACH_RANGE_MM:
            raise ValueError('Wrist target is visible. Teach wrist alignment near this piece before continuing.')
        self.release_overhead()
        self.remaining = 9
        self.expected = None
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
                raise ValueError('Overhead estimate is close, but the wrist cannot see a stable orange target.')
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

    def step(self, *, first_target: 'WristTarget | None' = None):
        self.pending = None
        try:
            settings = self.settings()
            if settings != self.taught_settings:
                raise ValueError('Camera, pickup pixel or handle radius changed. Reset and teach again.')
            start, model, pose = self.pose()
            self.check_hover(pose)
            reference = self.reference
            if math.dist(pose.tcp[:2], reference.tcp[:2]) > cfg.WRIST_TEACH_RANGE_MM:
                raise ValueError(f'Arm is outside the {cfg.WRIST_TEACH_RANGE_MM:g} mm taught radius.')
            if self.expected is not None and start != self.expected:
                raise ValueError('Arm command changed during alignment.')
            if settings[2] is None:
                raise ValueError('Save the handle radius in wrist setup before Align XY.')
            target = first_target if first_target is not None else self.observe(*settings, allow_coarse=True)
            center = target.center
            pickup = settings[1]
            error = math.dist(center, pickup)
            wrist_delta = (pickup[0] - center[0], pickup[1] - center[1]) @ self.mapping
            if error <= 3:
                if target.has_rim:
                    self.stop(f'Aligned within {error:.1f} px.')
                else:
                    self.stop('Orange patch is centered. The cylinder rim is still needed for final alignment.')
                return
            if self.remaining == 1:
                if target.has_rim:
                    self.stop(f'Step limit reached with {error:.1f} px remaining.')
                else:
                    self.stop('Coarse step limit reached before the cylinder rim was visible.')
                return
            delta = 0.5 * wrist_delta
            step = self.step_mm()
            if not target.has_rim:
                step = min(step, cfg.WRIST_COARSE_STEP_MM)
            delta *= min(1.0, step / math.hypot(*delta))
            x, y = pose.tcp[:2] + delta
            self.expected = self.move_xy(start, model, x, y, reference)
            self.remaining -= 1
            stage = 'Rim alignment' if target.has_rim else 'Coarse orange alignment'
            self.message.set(f'{stage}, {error:.1f} px from pickup point.')
        except (ImportError, ValueError) as exc:
            self.stop(str(exc))

    def motion_event(self, stage):
        if not self.remaining or stage == 'moving':
            return
        if stage == 'done':
            callback = self.approach_step if self.approach is not None else self.step
            self.pending = self.after(350, callback)
        else:
            self.stop('Alignment stopped by the controller.')
