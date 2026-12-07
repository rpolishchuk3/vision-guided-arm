"""Live wrist preview that shares its camera with Teach."""

from collections import deque
from dataclasses import replace
import math
import tkinter as tk
from tkinter import ttk

import cv2

from config import vision_config as cfg
from gui.window_layout import enlarge_and_center
from gui.wrist_ellipse_preview import WristEllipsePreview
from vision.pickup import WristCentroidWindow, largest_orange_component, orange_rims, sample_wrist_color, wrist_xy_mask
from vision.viewer import GREEN, YELLOW, FrameSource, draw_pickup_alignment
from vision.wrist_profile import load_wrist_color, load_wrist_profile, save_wrist_color, save_wrist_profile


def xy_measurement_text(history, pickup, unavailable=''):
    component = history.component
    area = component.area if component is not None else 0
    center, deviation = history.estimate()
    observed = '–'
    if component is not None and history.candidates and component.reliable_center:
        observed = f'{component.center[0]:.1f}, {component.center[1]:.1f} px'
    reference = (unavailable or 'Teach required') if pickup is None else f'{pickup[0]:.1f}, {pickup[1]:.1f} px'
    error = '–'
    if pickup is not None and center is not None:
        du, dv = pickup[0] - center[0], pickup[1] - center[1]
        error = f'ΔU {du:+.1f}, ΔV {dv:+.1f} px   |   {math.hypot(du, dv):.1f} px'
    spread = '–' if deviation is None else f'{deviation:.1f} px'
    return (f'Centroid {observed}   |   Area {area:,} px\n'
            f'Taught pickup {reference}\nXY correction {error}\n'
            f'Valid frames {len(history.samples)}/{cfg.PICKUP_SAMPLE_FRAMES}   |   Max median deviation {spread}')


class WristPreview(tk.Toplevel):
    ellipse_preview = None

    def __init__(self, panel, camera):
        self.color = load_wrist_color(camera)
        self.source = FrameSource(camera, frame_size=panel.frame_size, wrist=True)
        try:
            super().__init__(panel)
        except tk.TclError:
            self.source.close()
            raise
        self.panel = panel
        self.camera = camera
        self.pending = None
        self.photo = None
        self.sampling = False
        self.frames = deque(maxlen=cfg.PICKUP_SAMPLE_FRAMES)
        self.history = WristCentroidWindow()
        self.pose_signature = None
        self.discard_frames = 0
        self.pixel_notice = ''
        self.geometry_adjusted = False
        self.title('Wrist camera during Teach')
        self.protocol('WM_DELETE_WINDOW', panel.close_preview)
        self.image = ttk.Label(self, padding=0, borderwidth=0, anchor='nw')
        self.image.pack(padx=6, pady=6)
        self.image.bind('<Button-1>', self.on_image_click)
        self.show_mask = tk.BooleanVar(self, value=False)
        controls = ttk.Frame(self, padding=6)
        controls.pack(fill='x')
        ttk.Checkbutton(controls, text='Show orange mask', variable=self.show_mask).pack(side='left')
        ttk.Button(controls, text='Sample orange', command=self.begin_sample).pack(side='left', padx=6)
        ttk.Button(controls, text='Reset orange', command=self.reset_color).pack(side='left')
        threshold = ttk.Frame(self, padding=(6, 0))
        threshold.pack(fill='x')
        ttk.Label(threshold, text='Min orange pixels').pack(side='left')
        self.min_pixels_text = tk.StringVar(self, value=str(panel.coarse_min_pixels))
        ttk.Entry(threshold, textvariable=self.min_pixels_text, width=7).pack(side='left', padx=6)
        ttk.Button(threshold, text='Save minimum', command=self.save_minimum).pack(side='left')
        self.min_pixels_text.trace_add('write', self.update_minimum)
        self.pixel_status = ttk.Label(self, wraplength=cfg.WRIST_PREVIEW_MAX_PX * 2, padding=6)
        self.pixel_status.pack(fill='x')
        self.color_message = tk.StringVar(self, value='Default HSV range' if self.color is None else 'Sampled HSV range')
        ttk.Label(self, textvariable=self.color_message, wraplength=cfg.WRIST_PREVIEW_MAX_PX * 2, padding=6).pack(fill='x')
        self.status = ttk.Label(self, text='Opening wrist camera…', wraplength=cfg.WRIST_PREVIEW_MAX_PX * 2, padding=6)
        self.status.pack(fill='x')
        self.rim_status = ttk.Label(self, wraplength=cfg.WRIST_PREVIEW_MAX_PX * 2, padding=6)
        self.rim_status.pack(fill='x')
        self.ellipse_preview = WristEllipsePreview(self)
        self.pending = self.after(0, self.refresh)

    def on_image_click(self, event):
        if self.ellipse_preview.editing:
            self.ellipse_preview.add_vertex(event)
        else:
            self.sample_color(event)

    def pwm_signature(self):
        return tuple((joint, row['pulse']) for joint, row in sorted(self.panel.app.rows.items()))

    def update_minimum(self, *_args):
        if self.panel.remaining or self.panel.wrist_jog is not None:
            self.min_pixels_text.set(str(self.panel.coarse_min_pixels))
            self.pixel_notice = 'Wait for XY alignment before changing the minimum.'
            return False
        try:
            minimum = int(self.min_pixels_text.get())
        except ValueError:
            minimum = 0
        if minimum < 1:
            self.pixel_notice = f'Enter a positive whole number. Using {self.panel.coarse_min_pixels} px.'
            return False
        if self.panel.coarse_min_pixels != minimum:
            self.panel.coarse_min_pixels = minimum
            self.clear_samples()
        self.pixel_notice = ''
        return True

    def save_minimum(self):
        if not self.update_minimum():
            return
        try:
            profile = load_wrist_profile()
            if profile is None:
                self.pixel_notice = 'Minimum applied. Finish Teach to save it.'
                return
            save_wrist_profile(replace(profile, coarse_min_pixels=self.panel.coarse_min_pixels))
        except (OSError, ValueError) as exc:
            self.pixel_notice = f'Could not save the minimum. {exc}'
        else:
            self.pixel_notice = 'Minimum saved.'

    def refresh(self):
        self.pending = None
        try:
            if self.panel.camera_index() != self.camera:
                raise ValueError('Wrist settings changed. Reopen Preview wrist to apply them.')
            frame = self.source.read()
            experimental = self.ellipse_preview is not None and self.ellipse_preview.enabled.get()
            self.panel.validate_wrist_frame(frame, None)
            mask = wrist_xy_mask(frame, color=self.color)
            rows = self.panel.app.rows
            signature = self.pwm_signature()
            moving = self.panel.app.motion_locked or any(
                row['busy'] or row['awaiting'] or row['job'] is not None for row in rows.values())
            if moving or (self.pose_signature is not None and self.pose_signature != signature):
                self.clear_samples()
                self.discard_frames = cfg.WRIST_SETTLE_DISCARD_FRAMES
            self.pose_signature = signature
            settling = moving or self.discard_frames > 0
            if not moving and self.discard_frames:
                self.discard_frames -= 1
            if not settling:
                self.frames.append(frame.copy())
            if experimental:
                frame, status = self.ellipse_preview.render(frame, mask, settling)
                self.pixel_status.configure(text='')
                self.rim_status.configure(text='')
            else:
                frame, status = self.render_legacy(frame, mask, settling)
            scale = min(1.0, cfg.WRIST_PREVIEW_MAX_PX * 2 / max(frame.shape[:2]))
            if scale < 1.0:
                frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            height, width = rgb.shape[:2]
            ppm = f'P6\n{width} {height}\n255\n'.encode('ascii') + rgb.tobytes()
            self.photo = tk.PhotoImage(master=self, data=ppm, format='PPM')
            self.image.configure(image=self.photo)
            if not self.geometry_adjusted:
                self.geometry_adjusted = True
                self.after_idle(lambda: enlarge_and_center(self))
            self.status.configure(text=status)
        except (ValueError, SystemExit, cv2.error, tk.TclError) as exc:
            self.panel.close_preview()
            self.panel.message.set(str(exc))
            return
        self.pending = self.after(cfg.WRIST_PREVIEW_INTERVAL_MS, self.refresh)

    def render_legacy(self, frame, mask, settling):
        pickup, unavailable, tolerance, teach_view, clear_area = self.panel.preview_reference()
        self.panel.validate_wrist_frame(frame, pickup)
        targets = []
        color = YELLOW
        if settling:
            status = 'Wait for the arm to settle.'
            rim_status = 'Z rim waiting for a settled frame.'
        else:
            component, candidates = largest_orange_component(
                mask, self.panel.coarse_min_pixels, verify_center=tolerance is not None,
                clear_area=clear_area, pickup=pickup, teach_view=teach_view)
            self.history.add(component, candidates)
            if candidates == 1 and component.reliable_center:
                targets = [component.center]
            try:
                center = self.history.stable_center()
                targets = [center]
                if component.clipped:
                    status = 'Orange centroid stable. Show the whole handle for final XY alignment.'
                elif tolerance is None:
                    color = GREEN
                    status = unavailable or 'Orange centroid stable. Center the jaws over the handle and click Teach.'
                else:
                    color = GREEN
                    error = math.dist(center, pickup)
                    if error <= tolerance:
                        status = f'Orange center is within the {tolerance:g} px XY tolerance.'
                    else:
                        status = 'Orange centroid stable. XY not aligned.'
                    if component.center_quality != 'centroid':
                        status += f' {component.center_quality}.'
            except ValueError as exc:
                status = str(exc)
            rim_status = self.z_rim_status(frame)
        pixel_status = xy_measurement_text(self.history, pickup, 'Unavailable at this pose' if unavailable else '')
        if self.pixel_notice:
            pixel_status += '\n' + self.pixel_notice
        self.pixel_status.configure(text=pixel_status)
        self.rim_status.configure(text=rim_status)
        if self.show_mask.get():
            frame = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
        draw_pickup_alignment(frame, pickup, None, overlay_text=False, targets=targets, target_color=color)
        return frame, status

    def z_rim_status(self, frame):
        try:
            radius = self.panel.z_rim_radius()
        except ValueError:
            return 'Rim unavailable for Z estimation. Enter a valid Z rim radius.'
        if radius is None:
            return 'Rim unavailable for Z estimation. Set the Z rim radius to check it.'
        if radius > min(frame.shape[:2]) / 2:
            return 'Rim unavailable for Z estimation. Z rim radius is larger than the image.'
        try:
            rims = orange_rims(frame, radius, color=self.color)
        except (ValueError, cv2.error):
            rims = []
        if len(rims) == 1:
            return f'Rim detected for Z estimation   |   radius {rims[0][2]:.1f} px'
        return f'Rim unavailable for Z estimation   |   {len(rims)} rims detected'

    def begin_sample(self):
        if self.panel.remaining or self.panel.wrist_jog is not None:
            return
        if self.ellipse_preview is not None and self.ellipse_preview.editing:
            self.color_message.set('Save or cancel the gripper mask before sampling orange.')
            return
        self.sampling = True
        self.show_mask.set(False)
        self.color_message.set('Click inside the orange top, away from the rim and bright reflections.')

    def sample_color(self, event):
        if not self.sampling or self.photo is None:
            return
        if (self.panel.remaining or self.panel.wrist_jog is not None or self.panel.app.motion_locked
                or len(self.frames) < cfg.PICKUP_MIN_STABLE_FRAMES):
            self.color_message.set('Wait for the arm and handle to settle, then click again.')
            return
        display_width, display_height = self.photo.width(), self.photo.height()
        if not (0 <= event.x < display_width and 0 <= event.y < display_height):
            return
        height, width = self.frames[-1].shape[:2]
        pixel = (event.x * width // display_width, event.y * height // display_height)
        try:
            color = sample_wrist_color(self.frames, pixel)
            save_wrist_color(self.camera, color)
        except (OSError, ValueError, cv2.error) as exc:
            self.color_message.set(str(exc))
            return
        self.color = color
        self.sampling = False
        self.clear_samples()
        self.show_mask.set(True)
        self.color_message.set('Saved HSV {} to {}.'.format(color.low_hsv, color.high_hsv))

    def reset_color(self):
        if self.panel.remaining or self.panel.wrist_jog is not None:
            return
        try:
            save_wrist_color(self.camera, None)
        except (OSError, ValueError) as exc:
            self.color_message.set(str(exc))
            return
        self.color = None
        self.sampling = False
        self.clear_samples()
        self.color_message.set('Default HSV range restored.')

    def clear_samples(self):
        self.frames.clear()
        self.history.clear()

    def close(self):
        if self.pending is not None:
            self.after_cancel(self.pending)
        self.source.close()
        self.destroy()
