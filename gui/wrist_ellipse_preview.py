"""Mask editing and read-only cylinder diagnostics for the wrist preview."""

import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np

from config import vision_config as cfg
from robot.gripper import GRIPPER_MOTOR
from vision.wrist_ellipse import (GripperExclusion, fit_wrist_circle, fit_wrist_cylinder, load_gripper_exclusion,
                                  save_gripper_exclusion, save_wrist_capture)


MASK_COLOR = (218, 80, 223)
FIT_COLOR = (0, 225, 100)


class WristEllipsePreview:
    def __init__(self, preview):
        self.preview = preview
        self.enabled = tk.BooleanVar(preview, value=False)
        self.fit_model = tk.StringVar(preview, value='ellipse')
        self.notice = tk.StringVar(preview)
        self.edit_frame = None
        self.edit_pose = None
        self.polygons = []
        self.vertices = []
        self.mask = None
        self.mask_image = None
        self.mask_size = None
        row = ttk.Frame(preview, padding=6)
        row.pack(fill='x')
        ttk.Checkbutton(row, text='Experimental fit', variable=self.enabled, command=self.toggle).pack(side='left')
        ttk.Combobox(row, values=('ellipse', 'circle'), textvariable=self.fit_model, width=8,
                     state='readonly').pack(side='left', padx=(4, 0))
        ttk.Button(row, text='Draw gripper mask', command=self.begin_mask).pack(side='left', padx=5)
        ttk.Button(row, text='Save raw frames', command=self.save_frames).pack(side='left')
        self.edit_controls = ttk.Frame(row, padding=(6, 0))
        for label, action in (('Add polygon', self.add_polygon), ('Undo', self.undo),
                              ('Save mask', self.save_mask), ('Cancel', self.cancel_mask)):
            ttk.Button(self.edit_controls, text=label, command=action).pack(side='left', padx=2)
        ttk.Label(preview, textvariable=self.notice, wraplength=cfg.WRIST_PREVIEW_MAX_PX * 2).pack(anchor='w', padx=6)

    @property
    def editing(self):
        return self.edit_frame is not None

    def toggle(self):
        self.mask_size = None
        self.preview.clear_samples()
        self.notice.set('')
        if not self.enabled.get():
            self.cancel_mask()

    def check_open_gripper(self):
        panel = self.preview.panel
        if not panel.app.ready:
            raise ValueError('Connect the controller to verify the open gripper pulse.')
        s6 = panel.app.rows.get(GRIPPER_MOTOR)
        pulse = cfg.WRIST_ELLIPSE_GRIPPER_US
        if s6 is None or s6['pulse'] != pulse or s6['busy'] or s6['awaiting'] or s6['job'] is not None:
            raise ValueError(f'Wait for the open gripper at S6 {pulse} µs.')
        if panel.app.motion_locked or any(row['busy'] or row['awaiting'] or row['job'] is not None
                                         for row in panel.app.rows.values()):
            raise ValueError('Wait for the arm to settle.')

    def begin_mask(self):
        try:
            frames = self.settled_frames()
        except ValueError as exc:
            self.notice.set(str(exc))
            return
        self.edit_frame = frames[-1].copy()
        self.edit_pose = self.preview.pose_signature
        self.enabled.set(True)
        self.preview.sampling = False
        self.polygons.clear()
        self.vertices.clear()
        self.edit_controls.pack(side='left')
        self.notice.set('Click around the visible jaws. Use Add polygon for separate areas, then Save mask.')

    def add_vertex(self, event):
        if self.preview.photo is None:
            return
        width, height = self.preview.photo.width(), self.preview.photo.height()
        if 0 <= event.x < width and 0 <= event.y < height:
            rows, cols = self.edit_frame.shape[:2]
            point = (event.x * cols // width, event.y * rows // height)
            if len(self.vertices) >= 3 and point == self.vertices[0]:
                self.add_polygon()
            elif point not in self.vertices:
                self.vertices.append(point)

    def add_polygon(self):
        if len(self.vertices) < 3:
            self.notice.set('Click at least three vertices to close this polygon.')
            return
        self.polygons.append(tuple(self.vertices))
        self.vertices.clear()
        self.notice.set(f'{len(self.polygons)} polygon(s) drawn. Add another area or save the mask.')

    def undo(self):
        if self.vertices:
            self.vertices.pop()
        elif self.polygons:
            self.vertices = list(self.polygons.pop())

    def cancel_mask(self):
        self.edit_frame = None
        self.edit_pose = None
        self.vertices.clear()
        self.polygons.clear()
        self.edit_controls.pack_forget()

    def save_mask(self):
        if not self.editing:
            return
        try:
            self.check_open_gripper()
            if self.edit_pose != self.preview.pwm_signature():
                raise ValueError('The arm moved during editing. Draw the mask again on a settled frame.')
            polygons = [*self.polygons]
            if self.vertices:
                polygons.append(tuple(self.vertices))
            mask = GripperExclusion(self.preview.camera, self.edit_frame.shape[1::-1], tuple(polygons))
            save_gripper_exclusion(mask)
        except (OSError, ValueError, cv2.error) as exc:
            self.notice.set(str(exc))
            return
        self.cancel_mask()
        self.mask_size = None
        self.notice.set('Open gripper mask saved for this camera and resolution.')

    def load_mask(self, size):
        if size != self.mask_size:
            self.mask = load_gripper_exclusion(self.preview.camera, size)
            self.mask_image = self.mask.image() if self.mask is not None else None
            self.mask_size = size
        if self.mask is None:
            raise ValueError('Draw and save the open gripper mask at this resolution.')

    def save_frames(self):
        try:
            if self.editing:
                raise ValueError('Save or cancel the mask edit before capturing.')
            frames = self.settled_frames()
            self.load_mask(frames[-1].shape[1::-1])
            directory = save_wrist_capture(frames, self.mask, self.preview.color, model=self.fit_model.get())
        except (OSError, ValueError, cv2.error) as exc:
            self.notice.set(str(exc))
            return
        self.notice.set(f'Saved raw frames in {directory}')

    def settled_frames(self):
        self.check_open_gripper()
        if (not self.preview.frames or self.preview.discard_frames
                or self.preview.pose_signature != self.preview.pwm_signature()):
            raise ValueError('Wait for a settled camera frame.')
        return self.preview.frames

    def render(self, frame, orange, settling):
        if self.editing:
            image = self.edit_frame.copy()
            for polygon in self.polygons:
                cv2.polylines(image, [np.asarray(polygon, dtype=np.int32)], True, MASK_COLOR, 2)
            if self.vertices:
                cv2.polylines(image, [np.asarray(self.vertices, dtype=np.int32)], False, MASK_COLOR, 2)
                for point in self.vertices:
                    cv2.circle(image, point, 3, MASK_COLOR, -1)
            return image, 'Editing the gripper mask on a frozen frame.'

        image = cv2.cvtColor(orange, cv2.COLOR_GRAY2BGR) if self.preview.show_mask.get() else frame.copy()
        try:
            self.load_mask(frame.shape[1::-1])
            excluded = self.mask_image != 0
            image[excluded] = np.rint(0.60 * image[excluded] + 0.40 * np.array(MASK_COLOR)).astype(np.uint8)
            for polygon in self.mask.polygons:
                cv2.polylines(image, [np.asarray(polygon, dtype=np.int32)], True, MASK_COLOR, 1)
            self.check_open_gripper()
            if settling:
                return image, 'Waiting for settled camera frames.'
            detect = fit_wrist_circle if self.fit_model.get() == 'circle' else fit_wrist_cylinder
            fit, status = detect(orange, self.mask_image)
        except (OSError, ValueError, cv2.error) as exc:
            return image, str(exc)
        if fit is not None:
            cv2.ellipse(image, fit.ellipse, FIT_COLOR, 2, cv2.LINE_AA)
            cv2.drawMarker(image, tuple(map(round, fit.center)), FIT_COLOR, cv2.MARKER_CROSS, 16, 2)
        return image, status
