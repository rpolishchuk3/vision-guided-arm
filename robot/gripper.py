"""Gripper calibration values and the pulse logic behind grip() and release().

Three pulses are calibrated: fully open, just touching the orange cylinder, and a firm grip a
little past touching. Which way is "closing" depends on how the servo horn was mounted, so it is
worked out from the open and touching pulses instead of being assumed.
"""

from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from config import motion_config as cfg


GRIPPER_MOTOR = 6
CALIBRATION_PATH = Path(__file__).resolve().parents[1] / "config" / cfg.GRIPPER_CALIBRATION_FILE


def firmware_limit_message(limits):
    """Explain how to widen the gripper's firmware limits, which this code must not change."""

    return ("Gripper pulses are limited to {}-{} us by motor 6 min_us/max_us in esp32/servo_config.py. "
            "To go further, widen those values and re-upload the firmware with "
            "python scripts/upload_esp32.py.".format(limits[0], limits[1]))


def closing_direction(open_us, touch_us):
    """+1 if closing the jaws increases the pulse, -1 if it decreases it."""

    if touch_us == open_us:
        raise ValueError("The open and touching pulses must differ.")
    if touch_us > open_us:
        return 1
    return -1


def suggest_firm(open_us, touch_us, limits):
    """Suggested firm grip pulse: FIRM_PAST_TOUCH_US past touching, in the closing direction.
    Returns (pulse, clamped). clamped is True when the firmware limit cut the suggestion short."""

    direction = closing_direction(open_us, touch_us)
    wanted = touch_us + direction * cfg.FIRM_PAST_TOUCH_US

    # Keep the suggestion inside the pulses the firmware accepts
    low = limits[0]
    high = limits[1]
    if wanted < low:
        return low, True
    if wanted > high:
        return high, True
    return wanted, False


@dataclass(frozen=True)
class GripperCalibration:
    open_us: int
    touch_us: int
    firm_us: int

    @property
    def direction(self):
        return closing_direction(self.open_us, self.touch_us)

    @property
    def hold_us(self):
        """Pulse to hold a piece after the firm squeeze: backed off toward touching, never past it."""

        backed_off = self.firm_us - self.direction * cfg.GRIP_HOLD_BACKOFF_US

        # How far past touching each pulse is, measured in the closing direction
        backed_off_past_touch = (backed_off - self.touch_us) * self.direction
        if backed_off_past_touch < 0:
            return self.touch_us
        return backed_off

    def validate(self, limits):
        """Raise ValueError unless the three pulses are in order and inside the firmware limits."""

        for name, pulse in (("open", self.open_us), ("touching", self.touch_us), ("firm grip", self.firm_us)):
            if type(pulse) is not int:
                raise ValueError("The {} pulse must be a whole number of microseconds.".format(name))
            if pulse < limits[0] or pulse > limits[1]:
                raise ValueError("The {} pulse {} us is outside the firmware limits. {}".format(
                    name, pulse, firmware_limit_message(limits)))

        direction = closing_direction(self.open_us, self.touch_us)

        # The firm grip must be further closed than touching, otherwise the piece can slip out
        firm_past_touch = (self.firm_us - self.touch_us) * direction
        if firm_past_touch <= 0:
            raise ValueError("The firm grip pulse must be past the touching pulse, in the closing direction.")


def load_gripper_calibration(path=CALIBRATION_PATH):
    """Read the saved calibration, or return None if the gripper was never calibrated."""

    path = Path(path)
    if not path.exists():
        return None

    with open(path, encoding="utf-8") as file:
        data = json.load(file)

    if not isinstance(data, dict) or data.get("version") != 1:
        raise ValueError("Invalid gripper calibration file " + str(path))

    return GripperCalibration(data["open_us"], data["touch_us"], data["firm_us"])


def save_gripper_calibration(calibration, limits, path=CALIBRATION_PATH):
    """Check the calibration, then write it. A temporary file is renamed over the old one, so a
    crash during the write cannot leave a half-written file."""

    calibration.validate(limits)
    path = Path(path)
    data = {
        "version": 1,
        "open_us": calibration.open_us,
        "touch_us": calibration.touch_us,
        "firm_us": calibration.firm_us,
    }

    staged = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as output:
            staged = Path(output.name)
            json.dump(data, output, indent=2)
            output.write("\n")
        staged.replace(path)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)
