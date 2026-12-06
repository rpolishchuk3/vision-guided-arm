"""One go-to-point session: plan, confirm, move, correct with the camera, log, and train.

The arm and the camera are passed in, so the same code runs with the real ones in
scripts/goto_point.py and with simulated ones in the tests.

arm needs: kinematics, joint_pwm(), start_move(pwm), move_finished(pwm), hold().
eye needs: pump() (keep the window alive), hold_requested() (True once after Space),
measure_tag(frames, max_frames) returning (tag centre xyz in the arm frame, spread mm, frames)
or None, and show(target, measured, command) for the drawing.
"""

import time

from config import goto_config as cfg
from robot.goto import (ServoSettings, grip_point, horizontal_length, length, plan_correction, plan_goto,
                        record_line, servo, table_entry)


class HoldRequested(RuntimeError):
    """Space was pressed in the camera window. The arm has been told to hold."""


class GotoSession:
    def __init__(self, arm, eye, tag_offset, *, table=None, ask=input, say=print, log_file=None,
                 settings=ServoSettings(), clock=time.monotonic, sleep=time.sleep):
        self.arm = arm
        self.eye = eye
        self.tag_offset = tag_offset
        self.table = table
        self.ask = ask
        self.say = say
        self.log_file = log_file
        self.settings = settings
        self.clock = clock
        self.sleep = sleep
        self.ask_each_move = True
        self.last_tag = None
        self.target = None

    # Step 1: moving while watching for Space

    def check_hold(self):
        self.eye.pump()
        if self.eye.hold_requested():
            self.arm.hold()
            raise HoldRequested("Space pressed: the arm holds where it is.")

    def wait_move(self, pwm):
        """One synchronized move, keeping the camera window alive and watching for Space."""

        if not self.arm.start_move(pwm):
            return
        while not self.arm.move_finished(pwm):
            self.check_hold()
            self.sleep(0.01)

    def settle(self):
        deadline = self.clock() + cfg.SETTLE_S
        while self.clock() < deadline:
            self.check_hold()
            self.sleep(0.02)

    # Step 2: measuring

    def measure(self):
        """Grip point from the averaged tag 4 centre plus the fixed offset. Holds and asks when
        the tag cannot be seen. Returns None when the person stops."""

        while True:
            reading = self.eye.measure_tag(cfg.MEASURE_FRAMES, cfg.MEASURE_MAX_FRAMES)
            if reading is not None:
                break
            self.arm.hold()
            answer = self.ask("Tag 4 is not visible. [Enter] look again, s = stop: ").strip().lower()
            if answer != "":
                return None

        tag, spread, frames = reading
        if spread > cfg.MEASURE_SPREAD_WARN_MM:
            self.say("  The tag centre scattered {:.1f} mm over {} frames. Is the arm still moving?".format(
                spread, frames))
        self.last_tag = tag
        measured = grip_point(tag, self.tag_offset)
        return measured

    # Step 3: one target

    def confirm(self, text):
        """Ask before a move. Enter goes, a goes and stops asking, anything else cancels."""

        if not self.ask_each_move:
            self.say(text)
            return True
        answer = self.ask(text + " [Enter] go, a = go without asking again, anything else cancels: ").strip().lower()
        if answer == "a":
            self.ask_each_move = False
            return True
        return answer == ""

    def go(self, target, label, use_table=True):
        """Move the grip point to target (arm frame, mm) and correct it. Returns a ServoResult,
        or None when the person cancelled before moving."""

        target = (float(target[0]), float(target[1]), float(target[2]))
        self.target = target
        command = target
        from_table = False
        if use_table and self.table is not None and len(self.table) > 0:
            command = self.table.start_command(target)
            from_table = True

        plan = plan_goto(self.arm.kinematics, self.arm.joint_pwm(), command, label)
        text = "{}: target ({:.0f}, {:.0f}, {:.0f}) mm, pitch {:.0f}, {} steps".format(
            label, target[0], target[1], target[2], plan.pitch_deg, len(plan.waypoints))
        if from_table:
            text = text + ", starting from the table's command ({:.0f}, {:.0f}, {:.0f})".format(*command)
        text = text + "."
        for warning in plan.warnings:
            self.say("  Watch for: " + warning)
        self.eye.show(target, None, command)
        if not self.confirm(text):
            self.say("Cancelled.")
            return None

        for pwm in plan.waypoints:
            self.wait_move(pwm)
        self.settle()

        pitch = {"deg": plan.pitch_deg}

        def move(new_command):
            pwm, new_pitch = plan_correction(self.arm.kinematics, self.arm.joint_pwm(), new_command, pitch["deg"])
            if abs(new_pitch - pitch["deg"]) > 1e-9:
                self.say("  The corrected point needs pitch {:.0f} instead of {:.0f}.".format(new_pitch, pitch["deg"]))
                pitch["deg"] = new_pitch
            self.eye.show(target, None, new_command)
            self.wait_move(pwm)
            self.settle()

        def confirm_step(step):
            self.arm.hold()
            answer = self.ask("  The next correction is {:.0f} mm, more than {:.0f} mm. y = apply it, anything else "
                              "stops: ".format(length(step), self.settings.max_step_mm)).strip().lower()
            return answer == "y"

        def report(number, iteration):
            self.eye.show(target, iteration.measured, iteration.command)
            self.say("  Measurement {}: error x {:+.1f} y {:+.1f} z {:+.1f} mm, horizontal {:.1f} mm".format(
                number, iteration.error[0], iteration.error[1], iteration.error[2], horizontal_length(iteration.error)))

        result = servo(target, command, self.measure, move, self.settings, confirm_step, report)
        if result.converged:
            self.say("  Converged after {} correction(s).".format(len(result.iterations) - 1))
            self.log(label, target, result, pitch["deg"], from_table)
        else:
            self.arm.hold()
            self.say("  Stopped: " + result.reason + ".")
        return result

    def log(self, label, target, result, pitch_deg, from_table):
        if self.log_file is None:
            return
        line = record_line(label, target, result, self.arm.joint_pwm(), self.last_tag, self.tag_offset, pitch_deg,
                           from_table)
        with open(self.log_file, "a", encoding="utf-8") as file:
            file.write(line + "\n")

    # Step 4: training

    def train(self, targets, use_table=True):
        """Visit every (label, target) and converge at each. Returns the table entries of the
        converged ones, and whether every target converged."""

        entries = []
        complete = True
        for label, target in targets:
            result = self.go(target, label, use_table)
            if result is None:
                complete = False
                break
            if result.converged:
                entries.append(table_entry(self.target, result.command))
            else:
                complete = False
                if result.reason == "tag 4 not visible":
                    break
        return entries, complete
