"""Live wrist preview that shares its camera with Teach."""

from collections import deque
from dataclasses import replace
import tkinter as tk
from tkinter import ttk

import cv2

from config import vision_config as cfg
from vision.pickup import (coarse_orange_patches, orange_centers, sample_wrist_color, stable_orange_center,
                           stable_wrist_target, wrist_orange_mask)
from vision.viewer import GREEN, YELLOW, FrameSource, draw_pickup_alignment
from vision.wrist_profile import load_wrist_color, load_wrist_profile, save_wrist_color, save_wrist_profile


class WristPreview(tk.Toplevel):
    def __init__(self, panel, settings):
        camera = settings[0]
        self.color = load_wrist_color(camera)
        self.source = FrameSource(camera, frame_size=panel.frame_size)
        try:
            super().__init__(panel)
        except tk.TclError:
            self.source.close()
            raise
        self.panel = panel
        self.settings = settings
        self.pending = None
        self.photo = None
        self.sampling = False
        self.frames = deque(maxlen=cfg.PICKUP_SAMPLE_FRAMES)
        self.samples = deque(maxlen=cfg.PICKUP_SAMPLE_FRAMES)
        self.coarse_samples = deque(maxlen=cfg.PICKUP_SAMPLE_FRAMES)
        self.pixel_notice = ''
        self.title('Wrist camera during Teach')
        self.protocol('WM_DELETE_WINDOW', panel.close_preview)
        self.image = ttk.Label(self, padding=0, borderwidth=0, anchor='nw')
        self.image.pack(padx=6, pady=6)
        self.image.bind('<Button-1>', self.sample_color)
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
        self.pixel_status = ttk.Label(self, wraplength=cfg.WRIST_PREVIEW_MAX_PX, padding=6)
        self.pixel_status.pack(fill='x')
        self.color_message = tk.StringVar(self, value='Default HSV range' if self.color is None else 'Sampled HSV range')
        ttk.Label(self, textvariable=self.color_message, wraplength=cfg.WRIST_PREVIEW_MAX_PX, padding=6).pack(fill='x')
        self.status = ttk.Label(self, text='Opening wrist camera…', wraplength=cfg.WRIST_PREVIEW_MAX_PX, padding=6)
        self.status.pack(fill='x')
        self.pending = self.after(0, self.refresh)

    def update_minimum(self, *_args):
        try:
            minimum = int(self.min_pixels_text.get())
        except ValueError:
            minimum = 0
        if minimum < 1:
            self.pixel_notice = f'Enter a positive whole number. Using {self.panel.coarse_min_pixels} px.'
            return False
        if self.panel.coarse_min_pixels != minimum:
            self.panel.coarse_min_pixels = minimum
            self.coarse_samples.clear()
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
            if self.panel.settings() != self.settings:
                raise ValueError('Wrist settings changed. Reopen Preview wrist to apply them.')
            frame = self.source.read()
            pickup, radius = self.settings[1:]
            self.panel.validate_wrist_frame(frame, pickup, radius)
            mask = wrist_orange_mask(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), radius, color=self.color)
            coarse, largest_pixels = coarse_orange_patches(mask, self.panel.coarse_min_pixels)
            pixel_status = f'Largest orange patch  {largest_pixels:,} px   |   {len(coarse)} at or above minimum'
            if self.pixel_notice:
                pixel_status += '\n' + self.pixel_notice
            self.pixel_status.configure(text=pixel_status)
            color = GREEN
            if self.panel.app.motion_locked:
                self.clear_samples()
                targets = []
                status = 'Wait for the arm to settle.'
            else:
                self.frames.append(frame.copy())
                visible = orange_centers(frame, radius, color=self.color)
                self.samples.append(visible)
                if radius is not None:
                    self.coarse_samples.append(coarse)
                try:
                    if radius is None:
                        targets = [stable_orange_center(self.samples)]
                        status = 'Orange center found. Save a handle radius before alignment.'
                    else:
                        target = stable_wrist_target(self.samples, self.coarse_samples)
                        targets = [target.center]
                        if target.has_rim:
                            count = sum(bool(sample) for sample in self.samples)
                            status = f'Stable orange center in {count}/{len(self.samples)} frames.'
                        else:
                            color = YELLOW
                            status = 'Orange patch found. Show more of the rim for Teach and final alignment.'
                except ValueError as exc:
                    targets = visible if radius is None or len(visible) > 1 else coarse
                    if len(targets) < 2:
                        targets = []
                    status = str(exc)
            if self.show_mask.get():
                frame = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
            draw_pickup_alignment(frame, pickup, None, radius, overlay_text=False, targets=targets, target_color=color)
            scale = min(1.0, cfg.WRIST_PREVIEW_MAX_PX / max(frame.shape[:2]))
            if scale < 1.0:
                frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            height, width = rgb.shape[:2]
            ppm = f'P6\n{width} {height}\n255\n'.encode('ascii') + rgb.tobytes()
            self.photo = tk.PhotoImage(master=self, data=ppm, format='PPM')
            self.image.configure(image=self.photo)
            self.status.configure(text=status)
        except (ValueError, SystemExit, cv2.error, tk.TclError) as exc:
            self.panel.close_preview()
            self.panel.message.set(str(exc))
            return
        self.pending = self.after(cfg.WRIST_PREVIEW_INTERVAL_MS, self.refresh)

    def begin_sample(self):
        self.sampling = True
        self.show_mask.set(False)
        self.color_message.set('Click inside the orange top, away from the rim and bright reflections.')

    def sample_color(self, event):
        if not self.sampling or self.photo is None:
            return
        if self.panel.app.motion_locked or len(self.frames) < cfg.PICKUP_MIN_STABLE_FRAMES:
            self.color_message.set('Wait for the arm and handle to settle, then click again.')
            return
        display_width, display_height = self.photo.width(), self.photo.height()
        if not (0 <= event.x < display_width and 0 <= event.y < display_height):
            return
        height, width = self.frames[-1].shape[:2]
        pixel = (event.x * width // display_width, event.y * height // display_height)
        try:
            color = sample_wrist_color(self.frames, pixel)
            save_wrist_color(self.settings[0], color)
        except (OSError, ValueError, cv2.error) as exc:
            self.color_message.set(str(exc))
            return
        self.color = color
        self.sampling = False
        self.clear_samples()
        self.show_mask.set(True)
        self.color_message.set('Saved HSV {} to {}.'.format(color.low_hsv, color.high_hsv))

    def reset_color(self):
        try:
            save_wrist_color(self.settings[0], None)
        except (OSError, ValueError) as exc:
            self.color_message.set(str(exc))
            return
        self.color = None
        self.sampling = False
        self.clear_samples()
        self.color_message.set('Default HSV range restored.')

    def clear_samples(self):
        self.frames.clear()
        self.samples.clear()
        self.coarse_samples.clear()

    def close(self):
        if self.pending is not None:
            self.after_cancel(self.pending)
        self.source.close()
        self.destroy()
