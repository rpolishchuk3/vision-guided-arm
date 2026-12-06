"""A simulated arm and overhead camera for the go-to-point loop, used by the tests and by
scripts/goto_point.py --simulate. Nothing here touches the serial port or a camera.

The simulated arm is the measured model with a position error of about 40 mm that changes
slowly across the workspace, like a model with wrong offsets and sag. The simulated camera sees
the tag centre of that real grip point, minus the fixed tag offset, with frame noise.
"""

import numpy as np

from robot.goto import ROLL_INDEX
from robot.pick_place import offline_kinematics, park_pwm

# Error of the simulated arm at (150, 0, 60) mm: (-25, 30, -10), 40 mm long. It changes by these
# amounts per mm of x, y and z, so a correction learned at one cell does not fit the next exactly.
SIM_ERROR_MM = (-25.0, 30.0, -10.0)
SIM_ERROR_SLOPE = 0.08

# Noise of one averaged measurement: horizontal and height, mm, one standard deviation
SIM_NOISE_XY_MM = 0.7
SIM_NOISE_Z_MM = 2.0


def sim_error(point):
    """Real grip point minus the model's grip point at a model point."""
    return (SIM_ERROR_MM[0] + SIM_ERROR_SLOPE * point[1],
            SIM_ERROR_MM[1] + 0.6 * SIM_ERROR_SLOPE * (point[0] - 150.0),
            SIM_ERROR_MM[2] + 0.6 * SIM_ERROR_SLOPE * (point[2] - 60.0))


class SimArm:
    """Arm stand-in with the interface GotoSession uses. Refuses any command that changes S5."""

    def __init__(self):
        self.kinematics = offline_kinematics(None)
        self.pwm = park_pwm()
        self.roll_pulse = self.pwm[ROLL_INDEX]
        self.moves = 0
        self.holds = 0

    def joint_pwm(self):
        return self.pwm

    def start_move(self, pwm):
        pwm = tuple(pwm)
        if pwm[ROLL_INDEX] != self.roll_pulse:
            raise AssertionError("The wrist roll S5 was commanded: {} instead of {}".format(
                pwm[ROLL_INDEX], self.roll_pulse))
        if pwm == self.pwm:
            return False
        self.kinematics.validate_path(self.pwm, pwm)
        self.pwm = pwm
        self.moves = self.moves + 1
        return True

    def move_finished(self, pwm):
        return True

    def hold(self):
        self.holds = self.holds + 1

    def real_grip(self):
        model = self.kinematics.forward_pwm(self.pwm).tcp
        error = sim_error(model)
        return (model[0] + error[0], model[1] + error[1], model[2] + error[2])


class SimEye:
    """Camera stand-in: measures the tag centre of the simulated arm's real grip point."""

    def __init__(self, arm, tag_offset, seed=1):
        self.arm = arm
        self.tag_offset = tag_offset
        self.random = np.random.default_rng(seed)
        self.hidden = 0             # how many measurements in a row do not see the tag
        self.shown = []

    def pump(self):
        pass

    def hold_requested(self):
        return False

    def show(self, target, measured, command):
        self.shown.append((target, measured, command))

    def measure_tag(self, frames, max_frames):
        if self.hidden > 0:
            self.hidden = self.hidden - 1
            return None
        grip = self.arm.real_grip()
        noise = self.random.normal(0.0, [SIM_NOISE_XY_MM, SIM_NOISE_XY_MM, SIM_NOISE_Z_MM])
        tag = (grip[0] - self.tag_offset.offset_mm[0] + float(noise[0]),
               grip[1] - self.tag_offset.offset_mm[1] + float(noise[1]),
               grip[2] - self.tag_offset.offset_mm[2] + float(noise[2]))
        return tag, 0.5, frames


class SimClock:
    """Time that only moves when something sleeps, so the settling waits take no real time."""

    def __init__(self):
        self.now = 0.0

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.now = self.now + seconds

