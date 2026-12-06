"""Small PWM control window for a single servo."""

import sys
import tkinter as tk
from tkinter import messagebox, ttk

from config import motion_config as cfg
from robot.client import RobotClient


class ServoCheckWindow:
    def __init__(self, root, motor, port, step, start_pwm):
        self.root = root
        self.motor = motor
        self.port = port
        self.start_pwm = start_pwm
        self.client = RobotClient(self.on_event)
        self.firmware_range = None
        self.pulse = None
        self.busy = False
        self.reply_timer = None
        self.title = tk.StringVar(root, value="S{}".format(motor))
        self.current = tk.StringVar(root, value="Commanded PWM: —")
        self.status = tk.StringVar(root, value="Connect to read the servo limits.")
        self.minimum = tk.StringVar(root)
        self.maximum = tk.StringVar(root)
        self.step = tk.StringVar(root, value=str(step))
        self.target = tk.StringVar(root)
        self.slider_value = tk.DoubleVar(root)

        root.title("Servo check")
        body = ttk.Frame(root, padding=14)
        body.pack(fill="both", expand=True)
        toolbar = ttk.Frame(body)
        toolbar.pack(fill="x")
        ttk.Label(toolbar, textvariable=self.title).pack(side="left")
        self.connect_button = ttk.Button(toolbar, command=self.toggle_connection)
        self.connect_button.pack(side="right")
        ttk.Label(toolbar, text=port).pack(side="right", padx=8)
        ttk.Label(body, textvariable=self.current).pack(anchor="w", pady=(8, 4))

        fields = ttk.Frame(body)
        fields.pack(fill="x")
        for label, variable in (("Min (µs)", self.minimum), ("Max (µs)", self.maximum),
                                ("Step (µs)", self.step), ("Target (µs)", self.target)):
            field = ttk.Frame(fields)
            field.pack(side="left", fill="x", expand=True, padx=(0, 5))
            ttk.Label(field, text=label).pack(anchor="w")
            ttk.Entry(field, textvariable=variable, width=8).pack(fill="x")
        self.slider = ttk.Scale(body, variable=self.slider_value, command=self.select_target)
        self.slider.pack(fill="x", pady=8)

        buttons = ttk.Frame(body)
        buttons.pack(fill="x")
        self.minus = ttk.Button(buttons, text="− Step", command=lambda: self.move_step(-1))
        self.plus = ttk.Button(buttons, text="+ Step", command=lambda: self.move_step(1))
        self.send_button = ttk.Button(buttons, command=self.send_target)
        self.hold_button = ttk.Button(buttons, text="Hold", command=self.hold)
        for button in (self.minus, self.plus, self.send_button, self.hold_button):
            button.pack(side="left", padx=(0, 5))
        ttk.Label(body, textvariable=self.status, wraplength=355).pack(anchor="w", pady=(8, 0))

        self.minimum.trace_add("write", self.update_slider)
        self.maximum.trace_add("write", self.update_slider)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.refresh_controls()
        self.poll()

    def toggle_connection(self):
        if self.client.connected:
            self.client.disconnect()
        elif messagebox.askokcancel("Connect to ESP32", "Support the arm and clear the travel of the selected "
                                    "joint. Starting the bridge can switch PWM off.", parent=self.root):
            self.client.connect(self.port)

    def poll(self):
        self.client.poll()
        self.root.after(round(1000 * cfg.POLL_INTERVAL_S), self.poll)

    def close(self):
        self.client.disconnect()
        self.root.destroy()

    def refresh_controls(self):
        connected = self.client.connected
        ready = self.client.ready
        idle = ready and not self.busy and self.reply_timer is None
        enabled = self.pulse is not None
        self.connect_button.configure(text="Disconnect" if connected else "Connect")
        self.send_button.configure(text="Move" if enabled else "Enable", state="normal" if idle else "disabled")
        for button in (self.minus, self.plus):
            button.configure(state="normal" if idle and enabled else "disabled")
        self.slider.state(["!disabled"] if ready else ["disabled"])
        self.hold_button.configure(state="normal" if ready else "disabled")
        if self.pulse is None:
            self.current.set("Commanded PWM: off" if ready else "Commanded PWM: —")
        else:
            self.current.set("Commanded PWM: {} µs".format(self.pulse))

    def on_event(self, event):
        kind = event["type"]
        if kind == "hello":
            servo = event["motors"][self.motor]
            self.pulse = event["current"][self.motor]
            self.title.set("S{} · {}".format(self.motor, servo["name"]))
            self.firmware_range = (servo["min_us"], servo["max_us"])
            self.minimum.set(str(servo["min_us"]))
            self.maximum.set(str(servo["max_us"]))
            self.slider_value.set(servo["center_us"])
            if self.pulse is None and self.start_pwm is None:
                self.target.set("")
            else:
                pulse = self.pulse if self.pulse is not None else self.start_pwm
                self.set_target(pulse)
            self.status.set("Firmware limits: {}–{} µs".format(*self.firmware_range))
        elif kind == "state" and event["motor"] == self.motor:
            self.pulse = event["pulse"]
            self.busy = event["busy"]
            if self.busy:
                self.status.set("Moving…")
            else:
                self.clear_timeout()
                self.status.set("Ready." if self.pulse is not None else "PWM off.")
        elif kind == "disconnected":
            self.clear_timeout()
            self.firmware_range = None
            self.pulse = None
            self.busy = False
            self.status.set(event["message"])
        elif kind == "error":
            self.clear_timeout()
            self.status.set(event["message"])
        elif kind == "status":
            self.status.set(event["message"])
        self.refresh_controls()

    def working_range(self):
        if self.firmware_range is None:
            raise ValueError("Connect to the ESP32 first.")
        try:
            minimum = int(self.minimum.get())
            maximum = int(self.maximum.get())
        except ValueError as exc:
            raise ValueError("Min and Max must be whole microseconds.") from exc
        low, high = self.firmware_range
        if not low <= minimum < maximum <= high:
            raise ValueError("Set Min < Max within the firmware limits {}–{} µs.".format(low, high))
        return minimum, maximum

    def update_slider(self, *args):
        try:
            minimum, maximum = self.working_range()
        except ValueError:
            return
        self.slider.configure(from_=minimum, to=maximum)

    def select_target(self, value):
        self.target.set(str(round(float(value))))

    def set_target(self, target):
        self.target.set(str(target))
        self.slider_value.set(target)

    def send_target(self):
        try:
            target = int(self.target.get())
        except ValueError:
            self.status.set("Enter a target in whole microseconds.")
            return
        self.move(target)

    def move_step(self, direction):
        try:
            step = int(self.step.get())
            if step <= 0:
                raise ValueError()
        except ValueError:
            self.status.set("Step must be a positive whole number of microseconds.")
            return
        if self.pulse is not None:
            self.move(self.pulse + direction * step)

    def move(self, target):
        if not self.client.ready or self.busy or self.reply_timer is not None:
            return
        try:
            minimum, maximum = self.working_range()
            if not minimum <= target <= maximum:
                raise ValueError("Target {} µs is outside {}–{} µs.".format(target, minimum, maximum))
        except ValueError as exc:
            self.status.set(str(exc))
            return

        if self.pulse is None:
            if not messagebox.askyesno("Enable S{}".format(self.motor),
                                       "Enable immediately at {} µs? Confirm the joint is already near that pose."
                                       .format(target), parent=self.root):
                return
            if self.client.enable(self.motor, target):
                self.set_target(target)
                self.wait_for_reply(cfg.ENABLE_TIMEOUT_S, "Enabling…")
        elif self.client.move(self.motor, target):
            self.set_target(target)
            self.wait_for_reply(cfg.MOVE_TIMEOUT_S, "Waiting for the servo…")

    def hold(self):
        if self.client.hold():
            self.wait_for_reply(cfg.ENABLE_TIMEOUT_S, "Holding…")

    def wait_for_reply(self, seconds, message):
        self.clear_timeout()
        self.reply_timer = self.root.after(round(1000 * seconds), self.on_timeout)
        self.status.set(message)
        self.refresh_controls()

    def clear_timeout(self):
        if self.reply_timer is not None:
            self.root.after_cancel(self.reply_timer)
            self.reply_timer = None

    def on_timeout(self):
        self.reply_timer = None
        self.client.disconnect("ESP32 did not confirm the command. Hold requested.")


def run(motor, port, step, start_pwm):
    try:
        root = tk.Tk()
    except tk.TclError as exc:
        print("Could not open the servo window: " + str(exc), file=sys.stderr)
        return 1
    ServoCheckWindow(root, motor, port, step, start_pwm)
    root.mainloop()
    return 0
