"""Closed-loop XY alignment at a taught wrist hover pose."""

from dataclasses import replace
import math
import tkinter as tk
from tkinter import ttk

from config.vision_config import PICKUP_MIN_RADIUS_PX, WRIST_CAMERA_ABOVE_TCP_MM, WRIST_CAMERA_INDEX
from vision.wrist_profile import HoverPose, WristAlignment, WristProfile, load_wrist_profile, save_wrist_profile


class WristServo(ttk.LabelFrame):
    def __init__(self, parent, app):
        super().__init__(parent, text='Wrist alignment', padding=8)
        self.app = app
        self.samples = []
        self.mapping = None
        self.reference = None
        self.frame_size = None
        self.capture = None
        self.pending = None
        self.expected = None
        self.remaining = 0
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
            if self.mapping is None:
                saved = load_wrist_profile()
                if saved is None:
                    self.message.set('Save the pickup point in wrist setup or finish Teach first.')
                    return
                save_wrist_profile(replace(saved, step_mm=step, camera_above_tcp_mm=offset))
                self.message.set('Lens offset and jog step saved.')
                return
            settings = self.settings()
            if settings != self.taught_settings:
                raise ValueError('Camera settings changed. Restore them or reset and teach again.')
            mapping = tuple(tuple(float(value) for value in row) for row in self.mapping)
            alignment = WristAlignment(self.reference, mapping)
            save_wrist_profile(WristProfile(*settings, self.frame_size, step, alignment, offset))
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

    def observe(self, camera, pickup, radius):
        from vision.pickup import orange_centers
        from vision.viewer import FrameSource

        if self.capture is None:
            try:
                self.capture = FrameSource(camera, frame_size=self.frame_size)
            except SystemExit as exc:
                raise ValueError(str(exc)) from exc
        try:
            # Discard buffered frames from before the hardware settled.
            for _ in range(4):
                frame = self.capture.read()
        except SystemExit as exc:
            raise ValueError(str(exc)) from exc
        frame_size = frame.shape[1], frame.shape[0]
        if self.frame_size is not None and self.frame_size != frame_size:
            raise ValueError('Wrist resolution changed. Restore the saved resolution or reset and teach again.')
        if pickup[0] >= frame_size[0] or pickup[1] >= frame_size[1]:
            raise ValueError('Pickup pixel is outside the wrist frame.')
        if radius is not None and radius > min(frame.shape[:2]) / 2:
            raise ValueError('Handle radius is too large for the wrist frame.')
        centers = orange_centers(frame, radius)
        if not centers:
            if radius is not None:
                raise ValueError('No orange rim detected. Check the measured radius, focus and lighting.')
            raise ValueError('No orange target detected. Check that the whole orange top is in view and lit.')
        if len(centers) > 1:
            raise ValueError(f'{len(centers)} orange targets detected. Clear other orange objects from the view.')
        self.frame_size = frame_size
        return centers[0]

    def release(self):
        if self.capture is not None:
            self.capture.close()
            self.capture = None

    def stop(self, message):
        if self.pending is not None:
            self.after_cancel(self.pending)
            self.pending = None
        if self.remaining:
            self.message.set(message)
        self.remaining = 0
        self.expected = None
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
        if (abs(pose.tcp[2] - reference.tcp[2]) > 1.0
                or abs(pose.pitch_deg - reference.pitch_deg) > 1.0
                or abs(pose.roll_deg - reference.roll_deg) > 1.0):
            raise ValueError('Use the taught hover Z, pitch and roll.')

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
            self.message.set('Wait for the arm to stop. Check that the orange center is in view.')
        except ValueError as exc:
            self.message.set(str(exc))

    def move_xy(self, start, model, x, y, reference):
        if math.dist((x, y), reference.tcp[:2]) > 15:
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
            center = self.observe(*settings)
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
        self.remaining = 9
        self.step()

    def step(self):
        self.pending = None
        try:
            settings = self.settings()
            if settings != self.taught_settings:
                raise ValueError('Camera, pickup pixel or handle radius changed. Reset and teach again.')
            start, model, pose = self.pose()
            self.check_hover(pose)
            reference = self.reference
            if math.dist(pose.tcp[:2], reference.tcp[:2]) > 15:
                raise ValueError('Arm is outside the 15 mm radius of the taught starting point.')
            if self.expected is not None and start != self.expected:
                raise ValueError('Arm command changed during alignment.')
            center = self.observe(*settings)
            pickup = settings[1]
            error = math.dist(center, pickup)
            if error <= 3:
                self.stop(f'Aligned within {error:.1f} px.')
                return
            if self.remaining == 1:
                self.stop(f'Step limit reached with {error:.1f} px remaining.')
                return
            delta = 0.5 * ((pickup[0] - center[0], pickup[1] - center[1]) @ self.mapping)
            delta *= min(1.0, self.step_mm() / math.hypot(*delta))
            x, y = pose.tcp[:2] + delta
            self.expected = self.move_xy(start, model, x, y, reference)
            self.remaining -= 1
            self.message.set(f'Aligning, {error:.1f} px from pickup point.')
        except (ImportError, ValueError) as exc:
            self.stop(str(exc))

    def motion_event(self, stage):
        if not self.remaining or stage == 'moving':
            return
        if stage == 'done':
            self.pending = self.after(350, self.step)
        else:
            self.stop('Alignment stopped by the controller.')
