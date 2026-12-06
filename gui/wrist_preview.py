"""Live wrist preview that shares its camera with Teach."""

from collections import deque
import tkinter as tk
from tkinter import ttk

import cv2

from config import vision_config as cfg
from vision.pickup import coarse_orange_centers, orange_centers, orange_mask, stable_orange_center, stable_wrist_target
from vision.viewer import GREEN, YELLOW, FrameSource, draw_pickup_alignment


class WristPreview(tk.Toplevel):
    def __init__(self, panel, settings):
        camera = settings[0]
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
        self.samples = deque(maxlen=cfg.PICKUP_SAMPLE_FRAMES)
        self.coarse_samples = deque(maxlen=cfg.PICKUP_SAMPLE_FRAMES)
        self.title('Wrist camera during Teach')
        self.protocol('WM_DELETE_WINDOW', panel.close_preview)
        self.image = ttk.Label(self, padding=6)
        self.image.pack()
        self.show_mask = tk.BooleanVar(self, value=False)
        ttk.Checkbutton(self, text='Show orange mask', variable=self.show_mask).pack(anchor='w', padx=6)
        self.status = ttk.Label(self, text='Opening wrist camera…', wraplength=cfg.WRIST_PREVIEW_MAX_PX, padding=6)
        self.status.pack(fill='x')
        self.pending = self.after(0, self.refresh)

    def refresh(self):
        self.pending = None
        try:
            if self.panel.settings() != self.settings:
                raise ValueError('Wrist settings changed. Reopen Preview wrist to apply them.')
            frame = self.source.read()
            pickup, radius = self.settings[1:]
            self.panel.validate_wrist_frame(frame, pickup, radius)
            color = GREEN
            if self.panel.app.motion_locked:
                self.clear_samples()
                targets = []
                status = 'Wait for the arm to settle.'
            else:
                visible = orange_centers(frame, radius)
                self.samples.append(visible)
                coarse = []
                if radius is not None:
                    coarse = coarse_orange_centers(frame, radius)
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
                    targets = visible if len(visible) > 1 else coarse
                    if len(targets) < 2:
                        targets = []
                    status = str(exc)
            if self.show_mask.get():
                mask = orange_mask(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV))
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

    def clear_samples(self):
        self.samples.clear()
        self.coarse_samples.clear()

    def close(self):
        if self.pending is not None:
            self.after_cancel(self.pending)
        self.source.close()
        self.destroy()
