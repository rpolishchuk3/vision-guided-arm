"""Select a cell by camera and command an open-loop move to its fixed arm coordinates."""

import argparse
from collections import deque
from dataclasses import dataclass
import math
from threading import Event, Thread
import time
import tkinter as tk
from tkinter import ttk

import cv2
import numpy as np

from config import vision_config as cfg
from esp32.servo_config import SERVOS
from gui.robot_control import App as RobotControlApp
from robot.kinematics import ArmKinematics, IKSolution
from vision import board, viewer
from vision.tracker import BoardTracker


MAX_FRAME_AGE = 1.0  # seconds
CELLS = tuple((row, col) for row in range(cfg.GRID_CELLS) for col in range(cfg.GRID_CELLS))


@dataclass(frozen=True)
class CellTarget:
    cell: tuple[int, int]
    z: float
    pitch: float
    roll: float | None

    @property
    def pose(self):
        return (*board.cell_center_arm(*self.cell), self.z, self.pitch, self.roll)


@dataclass(frozen=True)
class CellPlan:
    target: CellTarget
    start_pwm: tuple[int, ...]
    solution: IKSolution


def check_reachability(model, z, pitch, roll):
    """Check each endpoint against IK, calibration, servo limits and table clearance."""
    results = {}
    for cell in CELLS:
        target = CellTarget(cell, z, pitch, roll)
        try:
            model.plan_move(*target.pose)
        except ValueError as exc:
            results[cell] = str(exc)
        else:
            results[cell] = None
    return results


@dataclass(frozen=True)
class CameraFrame:
    image: np.ndarray
    labels: list
    homography: np.ndarray | None
    board_valid: bool
    status: str
    effector_status: str
    captured_at: float

    def current_board(self):
        return (self.board_valid and self.homography is not None
                and time.monotonic() - self.captured_at <= MAX_FRAME_AGE)


def capture_frames(camera, latest, stopped):
    """Process only vision on the worker, so a camera read cannot block robot controls."""
    source = None
    try:
        tracker = BoardTracker(board.load_layout())
        source = viewer.FrameSource(camera, None)
        while not stopped.is_set():
            image = source.read()
            captured_at = time.monotonic()
            tags = tracker.update(image)
            labels = viewer.draw_tags(image, tags) or []
            if tracker.homography is not None:
                labels.extend(viewer.draw_grid(image, tracker.homography) or [])
            effector_status = viewer.draw_effector(image, tracker)
            latest.append(CameraFrame(image, labels, tracker.homography, tracker.valid_in_frame,
                                      tracker.status, effector_status, captured_at))
    except (SystemExit, OSError, ValueError, KeyError, TypeError, cv2.error) as exc:
        latest.append(f'Camera stopped. {exc}')
    finally:
        if source is not None:
            source.close()


@dataclass(frozen=True)
class PreviewPlacement:
    left: int
    top: int
    width: int
    height: int
    frame_width: int
    frame_height: int

    @classmethod
    def fit(cls, canvas_width, canvas_height, image):
        frame_height, frame_width = image.shape[:2]
        scale = min(canvas_width / frame_width, canvas_height / frame_height)
        width = max(1, round(frame_width * scale))
        height = max(1, round(frame_height * scale))
        return cls((canvas_width - width) // 2, (canvas_height - height) // 2,
                   width, height, frame_width, frame_height)

    def canvas_position(self, u, v):
        return (self.left + u * self.width / self.frame_width,
                self.top + v * self.height / self.frame_height)

    def cell_at(self, x, y, homography):
        if not (0 <= x - self.left < self.width and 0 <= y - self.top < self.height):
            return None
        u = (x - self.left) * self.frame_width / self.width
        v = (y - self.top) * self.frame_height / self.height
        return board.cell_at_board(*board.pixel_to_board(homography, u, v))


class CameraPreview(ttk.Frame):
    def __init__(self, parent, camera, on_select, on_update):
        super().__init__(parent)
        self.camera = camera
        self.on_select = on_select
        self.on_update = on_update
        self.selected = None
        self.frame = None
        self.placement = None
        self.photo = None
        self.latest = deque(maxlen=1)
        self.stopped = Event()
        self.worker = None

        self.canvas = tk.Canvas(self, width=400, height=310, background='#202428', highlightthickness=0)
        self.canvas.pack(fill='both', expand=True)
        self.image_item = self.canvas.create_image(0, 0, anchor='nw')
        self.highlight = self.canvas.create_polygon(0, 0, 0, 0, 0, 0, outline='#ffdc46',
                                                    fill='', width=3, state='hidden')
        self.canvas.bind('<Configure>', lambda event: self.render())
        self.canvas.bind('<Button-1>', self.select_from_preview)

        status_bar = ttk.Frame(self)
        status_bar.pack(fill='x', pady=(6, 0))
        self.restart_button = ttk.Button(status_bar, text='Start camera', command=self.start)
        self.restart_button.pack(side='right')
        self.status = tk.StringVar()
        ttk.Label(status_bar, textvariable=self.status, wraplength=360).pack(side='left', anchor='w')
        self.effector_status = tk.StringVar()
        ttk.Label(self, textvariable=self.effector_status, wraplength=480).pack(anchor='w', pady=(3, 0))

        self.start()
        self.poll_job = self.after(40, self.poll)

    def start(self):
        if self.worker is not None and self.worker.is_alive():
            return
        self.latest.clear()
        self.frame = None
        self.render()
        self.effector_status.set('')
        self.status.set(f'Opening camera {self.camera}…')
        self.restart_button.state(['disabled'])
        self.worker = Thread(target=capture_frames, args=(self.camera, self.latest, self.stopped), daemon=True)
        self.worker.start()

    def close(self):
        self.stopped.set()
        self.after_cancel(self.poll_job)

    def board_is_current(self):
        latest = self.latest[-1] if self.latest else None
        return (self.frame is not None and self.frame.current_board()
                and isinstance(latest, CameraFrame) and latest.current_board())

    def poll(self):
        latest = self.latest[-1] if self.latest else None
        if isinstance(latest, CameraFrame):
            if latest is not self.frame:
                self.frame = latest
                self.render()
                self.effector_status.set(latest.effector_status)
            self.status.set(latest.status if time.monotonic() - latest.captured_at <= MAX_FRAME_AGE
                            else 'Waiting for a fresh camera frame.')
        elif isinstance(latest, str):
            if self.frame is not None:
                self.frame = None
                self.render()
            self.status.set(latest)
            self.effector_status.set('')
            if not self.worker.is_alive():
                self.restart_button.state(['!disabled'])
        self.on_update()
        self.poll_job = self.after(40, self.poll)

    def render(self):
        if self.frame is None:
            self.placement = None
            self.canvas.itemconfigure(self.image_item, image='')
            self.photo = None
        else:
            frame = self.frame
            placement = PreviewPlacement.fit(self.canvas.winfo_width(), self.canvas.winfo_height(), frame.image)
            image = cv2.resize(frame.image, (placement.width, placement.height))
            for text, (u, v), font_scale, color in frame.labels:
                x, y = placement.canvas_position(u, v)
                position = (round(x - placement.left), round(y - placement.top))
                cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, 2)
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            header = f'P6\n{placement.width} {placement.height}\n255\n'.encode('ascii')
            self.photo = tk.PhotoImage(master=self, data=header + rgb.tobytes(), format='PPM')
            self.canvas.coords(self.image_item, placement.left, placement.top)
            self.canvas.itemconfigure(self.image_item, image=self.photo)
            self.placement = placement
        self.draw_selection()

    def select_from_preview(self, event):
        if self.board_is_current() and self.placement is not None:
            cell = self.placement.cell_at(event.x, event.y, self.frame.homography)
            if cell is not None:
                self.on_select(cell)

    def draw_selection(self):
        if self.selected is None or self.placement is None or self.frame.homography is None:
            self.canvas.itemconfigure(self.highlight, state='hidden')
            return
        x, y = board.cell_center_board(*self.selected)
        half = cfg.CELL_MM / 2
        corners = []
        for dx, dy in ((-half, -half), (half, -half), (half, half), (-half, half)):
            pixel = board.board_to_pixel(self.frame.homography, x + dx, y + dy)
            corners.extend(self.placement.canvas_position(*pixel))
        self.canvas.coords(self.highlight, *corners)
        self.canvas.itemconfigure(self.highlight, state='normal')


class CellControls(ttk.Frame):
    def __init__(self, parent, app, camera):
        super().__init__(parent, padding=8)
        self.app = app
        self.selected = None
        self.plan = None
        self.preview = CameraPreview(self, camera, self.select_cell, self.refresh)
        self.preview.pack(side='left', fill='both', expand=True, padx=(0, 12))

        panel = ttk.Frame(self, width=300)
        panel.pack(side='right', fill='y')
        ttk.Label(panel, text='Open-loop positioning. Keep the board fixed relative to the robot base.',
                  wraplength=285).pack(anchor='w', pady=(0, 10))
        self.selection = tk.StringVar(value='Click a cell in the camera image.')
        ttk.Label(panel, textvariable=self.selection).pack(anchor='w', pady=(0, 8))
        fields = ttk.Frame(panel)
        fields.pack(anchor='w')
        self.inputs = []
        for row, (label, default) in enumerate((('Z (mm)', ''), ('Pitch (°)', '0'), ('Roll (°)', ''))):
            value = tk.StringVar(value=default)
            ttk.Label(fields, text=label).grid(row=row, column=0, sticky='w', pady=2)
            ttk.Entry(fields, textvariable=value, width=9).grid(row=row, column=1, sticky='w', padx=5)
            self.inputs.append(value)
        ttk.Label(panel, text='Blank roll keeps the current commanded roll.').pack(anchor='w', pady=(4, 8))
        actions = ttk.Frame(panel)
        actions.pack(anchor='w')
        self.calculate_button = ttk.Button(actions, text='Calculate IK', command=self.calculate)
        self.calculate_button.pack(side='left')
        self.move_button = ttk.Button(actions, text='Move to Cell', command=self.move)
        self.move_button.pack(side='left', padx=(6, 0))
        self.result = tk.StringVar()
        ttk.Label(panel, textvariable=self.result, wraplength=285).pack(anchor='w', pady=8)

        reach = ttk.LabelFrame(panel, text='Cell reachability', padding=6)
        reach.pack(fill='x', pady=(5, 0))
        self.reach_labels = {}
        for row, col in CELLS:
            label = ttk.Label(reach, width=11, anchor='center', justify='center', relief='groove')
            label.grid(row=row, column=col, sticky='nsew', padx=2, pady=2)
            self.reach_labels[row, col] = label
        self.reach_status = tk.StringVar()
        ttk.Label(reach, textvariable=self.reach_status, wraplength=265).grid(
            row=cfg.GRID_CELLS, column=0, columnspan=cfg.GRID_CELLS, sticky='w', pady=(5, 0))

        for value in self.inputs:
            value.trace_add('write', self.settings_changed)
        self.update_reachability()
        self.refresh()

    def select_cell(self, cell):
        self.selected = cell
        self.preview.selected = cell
        self.preview.draw_selection()
        x, y = board.cell_center_arm(*cell)
        self.selection.set(f'Selected row {cell[0]}, column {cell[1]}\nTarget X {x:.1f} mm   Y {y:.1f} mm')
        self.invalidate('Calculate IK to preview this cell after S1–S5 are initialized and settled.')
        self.refresh()

    def pose_settings(self):
        values = [value.get().strip().replace(',', '.') for value in self.inputs]
        try:
            z, pitch = map(float, values[:2])
            roll = float(values[2]) if values[2] else None
        except ValueError as exc:
            raise ValueError('Enter numeric Z and pitch. Roll is optional.') from exc
        if not all(math.isfinite(value) for value in (z, pitch, roll) if value is not None):
            raise ValueError('Z, pitch and roll must be finite.')
        return z, pitch, roll

    def settings_changed(self, *_):
        self.invalidate('Target settings changed. Calculate IK again.' if self.selected else '')
        self.update_reachability()
        self.refresh()

    def update_reachability(self):
        try:
            settings = self.pose_settings()
            if self.app.ready:
                model = self.app.cartesian.model()
                limits = 'Controller limits'
            else:
                servo_limits = {joint: (servo['min_us'], servo['max_us']) for joint, servo in SERVOS.items()}
                model = ArmKinematics(self.app.calibrations, servo_limits)
                limits = 'Project limits (offline)'
            results = check_reachability(model, *settings)
            detail = f'{limits}. Endpoint check. Calculate IK to check the path from the current pose.'
        except ValueError as exc:
            results = {}
            detail = str(exc)
        for cell, label in self.reach_labels.items():
            status = '—' if cell not in results else 'Reachable' if results[cell] is None else 'Unreachable'
            label.config(text=f'{cell[0]},{cell[1]}\n{status}')
        self.reach_status.set(detail)

    def invalidate(self, reason):
        self.plan = None
        self.result.set(reason)

    def refresh(self):
        tracking = self.preview.board_is_current()
        start = self.app.cartesian.settled_pwm()
        if self.plan is not None and (not tracking or self.plan.start_pwm != start):
            self.invalidate('Board tracking or the starting pose changed. Calculate IK again.')
        can_calculate = self.selected is not None and tracking and start is not None
        can_move = can_calculate and self.plan is not None and self.app.sync_supported
        self.calculate_button.state(['!disabled' if can_calculate else 'disabled'])
        self.move_button.state(['!disabled' if can_move else 'disabled'])

    def target_and_start(self):
        if self.selected is None:
            raise ValueError('Select a cell in the camera image.')
        if not self.preview.board_is_current():
            raise ValueError('A fresh board fit is required. Keep the board tags visible.')
        start = self.app.cartesian.settled_pwm()
        if start is None:
            raise ValueError('Connect and initialize S1–S5. Wait for motion to settle.')
        return CellTarget(self.selected, *self.pose_settings()), start

    def calculate(self):
        self.plan = None
        try:
            target, start = self.target_and_start()
            solution = self.app.cartesian.model().plan_move(*target.pose, start_pwm=start)
            self.plan = CellPlan(target, start, solution)
            pulses = ', '.join(str(pulse) for pulse in solution.pwm)
            result = f'{solution.elbow}. Validated path. S1–S5 PWM (µs)\n{pulses}'
            if not self.app.sync_supported:
                result += '\nThe controller needs synchronized motion support to move.'
            self.result.set(result)
        except ValueError as exc:
            self.result.set(str(exc))
        self.refresh()

    def move(self):
        try:
            target, start = self.target_and_start()
            if not self.app.sync_supported:
                raise ValueError('The controller needs synchronized motion support.')
            if self.plan is None or self.plan.target != target or self.plan.start_pwm != start:
                raise ValueError('Calculate IK again for this cell and starting pose.')
            pwm = self.plan.solution.pwm
            self.app.cartesian.model().validate_path(start, pwm)
            if not self.preview.board_is_current():
                raise ValueError('Board tracking changed. Calculate IK again.')
        except ValueError as exc:
            self.invalidate(str(exc))
        else:
            self.plan = None
            self.app.move_cartesian(start, pwm)
            self.result.set('Cell move requested. See controller status.' if self.app.syncing
                            else 'Cell move could not be requested. See controller status.')
        self.refresh()


class CellControlApp(RobotControlApp):
    def __init__(self, root, camera=cfg.CAMERA_INDEX):
        super().__init__(root)
        root.title('Robot arm cell control')
        root.geometry('960x780')
        self.status_label.pack_configure(side='bottom', fill='x', before=self.tabs)
        self.bottom.pack_configure(side='bottom', after=self.status_label)
        self.cell_control = CellControls(self.cell_tab, self, camera)
        self.cell_control.pack(fill='both', expand=True)
        self.tabs.select(self.cell_tab)

    def joint_panel_parent(self, parent):
        self.tabs = ttk.Notebook(parent)
        self.tabs.pack(fill='both', expand=True, pady=(8, 8))
        manual_tab = ttk.Frame(self.tabs)
        self.cell_tab = ttk.Frame(self.tabs)
        self.tabs.add(manual_tab, text='Manual controls')
        self.tabs.add(self.cell_tab, text='Board cells')

        background = ttk.Style().lookup('TFrame', 'background') or self.root.cget('background')
        canvas = tk.Canvas(manual_tab, highlightthickness=0, background=background)
        scrollbar = ttk.Scrollbar(manual_tab, orient='vertical', command=canvas.yview)
        canvas.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side='right', fill='y')
        canvas.pack(side='left', fill='both', expand=True)
        content = ttk.Frame(canvas)
        window = canvas.create_window(0, 0, anchor='nw', window=content)
        content.bind('<Configure>', lambda event: canvas.configure(scrollregion=canvas.bbox(window)))
        canvas.bind('<Configure>', lambda event: canvas.itemconfigure(window, width=event.width))
        return content

    def on_view_changed(self):
        super().on_view_changed()
        self.cell_control.refresh()

    def on_event(self, event):
        super().on_event(event)
        if event['type'] in ('hello', 'disconnected'):
            self.cell_control.update_reachability()

    def close(self):
        preview = self.cell_control.preview
        preview.close()
        super().close()
        preview.worker.join(timeout=0.2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--camera', type=int, default=cfg.CAMERA_INDEX, help='OpenCV camera index')
    args = parser.parse_args()
    root = tk.Tk()
    CellControlApp(root, args.camera)
    root.mainloop()


if __name__ == '__main__':
    main()
