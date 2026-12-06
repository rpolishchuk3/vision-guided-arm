"""Blocking arm control for scripts: connect, enable, synchronized moves, grip and release.

robot/client.py is event driven for the GUI. This module polls it and waits for each command to
finish, so a script can run one step after another. Any failure or timeout holds the arm where it
is and raises ArmError.
"""

from collections import deque
import time

from config import geometry_config as geom
from config import motion_config as cfg
from robot.client import JOINT_COUNT, RobotClient
from robot.gripper import GRIPPER_MOTOR, firmware_limit_message, load_gripper_calibration
from robot.joint_calibration import load_calibrations
from robot.kinematics import ArmKinematics
from robot.pick_place import read_servo_config


# Sync and park replies from the bridge that mean the motion did not happen or was cut short
FAILED_STAGES = {
    "busy": "the controller was busy",
    "init": "some motors are not enabled",
    "limits": "a target is outside the PWM limits",
    "start": "the starting pulses did not match the controller",
    "invalid": "a park pulse is outside the PWM limits",
    "held": "motion was held",
    "stopped": "motion was stopped and PWM disabled",
}


class ArmError(RuntimeError):
    """A command failed, timed out, or was cancelled. The arm has been told to hold."""


class Arm:
    def __init__(self, *, client_factory=RobotClient, clock=time.monotonic, sleep=time.sleep,
                 ask=input, say=print):
        self.events = deque()
        self.client = client_factory(self.events.append)
        self.clock = clock
        self.sleep = sleep
        self.ask = ask
        self.say = say
        self.motors = {}
        self.pulses = {}
        for motor in range(1, JOINT_COUNT + 1):
            self.pulses[motor] = None
        self.kinematics = None
        self.gripper = None
        self.last_error = None

    # Step 1: waiting for replies

    def _handle(self, event):
        """Keep the latest commanded pulses and errors up to date from one client event."""

        kind = event["type"]
        if kind == "state":
            self.pulses[int(event["motor"])] = event["pulse"]
        elif kind == "pose":
            # Reply to a pose request: the pulses the bridge holds for every motor
            for motor, pulse in event["current"].items():
                self.pulses[int(motor)] = pulse
        elif kind == "hello":
            self.motors = event["motors"]
            for motor, pulse in event["current"].items():
                self.pulses[int(motor)] = pulse
        elif kind == "error":
            # The bridge splits long errors into pieces, so join consecutive pieces
            if self.last_error is None:
                self.last_error = event["message"]
            else:
                self.last_error = self.last_error + event["message"]
        elif kind == "disconnected":
            raise ArmError("Disconnected: " + event.get("message", ""))

    def _wait_for(self, done, timeout, description):
        """Poll the client until done(event) returns True for some event, or done(None) after
        processing all waiting events. Holds the arm and raises ArmError on timeout."""

        deadline = self.clock() + timeout
        while True:
            self.client.poll()
            while self.events:
                event = self.events.popleft()
                self._handle(event)
                if done(event):
                    return event
            if done(None):
                return None
            if self.clock() > deadline:
                self.hold()
                raise ArmError("Timed out after {:.0f} s waiting for {}.".format(timeout, description))
            self.sleep(cfg.POLL_INTERVAL_S)

    def wait(self, seconds):
        """Pause while still reading the serial link, so no reply is missed."""

        deadline = self.clock() + seconds

        def finished(event):
            return event is None and self.clock() >= deadline

        self._wait_for(finished, seconds + cfg.MOVE_TIMEOUT_S, "a pause")

    # Step 2: connecting and enabling

    def connect_controller(self, port):
        """Read the bridge's limits and pulses for direct servo control."""

        self.last_error = None
        self.client.connect(port)
        if not self.client.connected:
            raise ArmError("Could not open {}: {}".format(port, self.last_error or self._pop_error()))

        def hello(event):
            return event is not None and event["type"] == "hello"

        self._wait_for(hello, cfg.CONNECT_TIMEOUT_S, "the ESP32 handshake")

    def connect(self, port, correction=None):
        """Connect to the bridge and build the kinematics with the optional correction."""

        self.connect_controller(port)
        if "sync" not in self.client.capabilities:
            raise ArmError("This bridge cannot do synchronized moves. Upload the current firmware.")

        limits = {}
        for motor in geom.JOINTS:
            limits[motor] = (self.motors[motor]["min_us"], self.motors[motor]["max_us"])
        self.kinematics = ArmKinematics(load_calibrations(), limits, correction)
        self.gripper = load_gripper_calibration()

    def _pop_error(self):
        # connect() reports a failed open as an error event, which may not be handled yet
        while self.events:
            event = self.events.popleft()
            if event["type"] == "error":
                return event["message"]
        return "unknown error"

    def limits(self, motor):
        return self.motors[motor]["min_us"], self.motors[motor]["max_us"]

    def enable(self, pulses):
        """Enable each motor in pulses ({motor: pulse}) that is still off. Enabling writes the pulse
        at once, so it must be close to where the joint really is or the joint snaps."""

        for motor in sorted(pulses):
            if self.pulses[motor] is not None:
                continue
            pulse = pulses[motor]
            low, high = self.limits(motor)
            if pulse < low or pulse > high:
                raise ArmError("Motor {} pulse {} us is outside {}-{} us.".format(motor, pulse, low, high))
            if not self.client.enable(motor, pulse):
                raise ArmError("Could not send the enable command for motor {}.".format(motor))

            def enabled(event, motor=motor):
                return event is None and self.pulses[motor] is not None

            self._wait_for(enabled, cfg.ENABLE_TIMEOUT_S, "motor {} to enable".format(motor))

    def enable_at_park(self):
        """Ask the person whether the arm is in the park pose, then enable every motor that is off,
        either at the park pulses or at pulses they type in."""

        off = []
        for motor in sorted(self.pulses):
            if self.pulses[motor] is None:
                off.append(motor)
        if not off:
            self.say("All motors are already enabled.")
            return

        park = read_servo_config()["PARK_POSITION"]
        self.say("These motors are off and will be enabled:")
        for motor in off:
            self.say("  motor {} ({}): park pulse {} us".format(motor, self.motors[motor]["name"], park[motor]))

        answer = self.ask("Is the arm physically in the park pose? [y/N] ").strip().lower()
        chosen = {}
        if answer == "y":
            for motor in off:
                chosen[motor] = park[motor]
        else:
            self.say("Enter the pulse closest to where each joint is now (q to cancel).")
            for motor in off:
                chosen[motor] = self._ask_pulse(motor)

        self.enable(chosen)

    def _ask_pulse(self, motor):
        low, high = self.limits(motor)
        while True:
            text = self.ask("  motor {} ({}) pulse, {}-{} us: ".format(
                motor, self.motors[motor]["name"], low, high)).strip().lower()
            if text == "q":
                raise ArmError("Cancelled before enabling.")
            try:
                pulse = int(text)
            except ValueError:
                self.say("  Type a whole number of microseconds.")
                continue
            if pulse < low or pulse > high:
                self.say("  Outside the limits.")
                continue
            return pulse

    # Step 3: moving

    def joint_pwm(self):
        """Current S1 to S5 pulses as a tuple. Raises ArmError if any of them is off."""

        pulses = []
        for motor in geom.JOINTS:
            pulse = self.pulses[motor]
            if pulse is None:
                raise ArmError("Motor {} is off. Enable all motors first.".format(motor))
            pulses.append(pulse)
        return tuple(pulses)

    def start_move(self, target):
        """Check that the path clears the table, then send a synchronized move of S1 to S5 to the
        target pulses and return at once. Returns False when the arm is already there. Follow
        with move_finished() until it returns True."""

        target = tuple(target)
        start = self.joint_pwm()
        if start == target:
            return False
        try:
            self.kinematics.validate_path(start, target)
        except ValueError as exc:
            raise ArmError("Move refused: " + str(exc)) from exc

        self.last_error = None
        if not self.client.move_group(start, target):
            raise ArmError("Could not send the synchronized move.")
        return True

    def refresh_pose(self):
        """Ask the bridge for every motor's pulse and wait for the reply, so the pulses kept here
        are fresh even if a state frame was lost on the serial line."""

        if not self.client.request_pose():
            raise ArmError("Could not request the pose from the bridge.")

        def pose_reply(event):
            return event is not None and event["type"] == "pose"

        self._wait_for(pose_reply, cfg.POSE_TIMEOUT_S, "the pose reply")

    def _finish_move(self, event, target):
        # A failed, held or stopped move raises here
        self._check_stage("Move", event)
        if self.joint_pwm() == target:
            return
        # A lost state frame leaves a stale pulse behind, so compare with a fresh pose before
        # deciding the move really ended somewhere else
        stale = self.joint_pwm()
        self.refresh_pose()
        if self.joint_pwm() != target:
            self.hold()
            raise ArmError("The move finished at {} instead of {} (fresh pose from the bridge).".format(
                self.joint_pwm(), target))
        self.say("Move check: the pulses read during the move were {}, the fresh pose matches the target.".format(
            stale))

    def move_joints(self, target):
        """Synchronized move of S1 to S5 to the target pulses, after checking the path clears the table."""

        target = tuple(target)
        if not self.start_move(target):
            return

        def sync_finished(event):
            return event is not None and event["type"] == "sync" and event["stage"] != "moving"

        event = self._wait_for(sync_finished, cfg.MOVE_TIMEOUT_S, "the synchronized move")
        self._finish_move(event, target)

    def poll(self):
        """Read every waiting reply without blocking, so the serial link keeps up while a script
        does something else. Returns the events read."""

        self.client.poll()
        handled = []
        while self.events:
            event = self.events.popleft()
            self._handle(event)
            handled.append(event)
        return handled

    def move_finished(self, target):
        """Read waiting replies without blocking. Returns True once the move to target sent by
        start_move has ended, False while it runs. Raises ArmError if it failed or was held."""

        target = tuple(target)
        finished = None
        for event in self.poll():
            if event["type"] == "sync" and event["stage"] != "moving":
                finished = event
        if finished is None:
            return False
        self._finish_move(finished, target)
        return True

    def _check_stage(self, what, event):
        stage = event["stage"]
        if stage == "done":
            return
        reason = FAILED_STAGES.get(stage, stage)
        motors = ""
        if event["motors"]:
            motors = " (motors {})".format(", ".join(str(motor) for motor in event["motors"]))
        raise ArmError("{} failed: {}{}.".format(what, reason, motors))

    def move_to(self, x, y, z, pitch_deg, roll_deg=None):
        """Move the grip point to (x, y, z) mm at the given pitch and roll, using the IK branch
        closest to the current pose whose path clears the table."""

        start = self.joint_pwm()
        current = self.kinematics.pwm_to_angles(start)
        try:
            solutions = self.kinematics.inverse_kinematics(x, y, z, pitch_deg, roll_deg, current=current)
        except ValueError as exc:
            raise ArmError("No IK solution: " + str(exc)) from exc

        problems = []
        for solution in solutions:
            try:
                self.kinematics.validate_path(start, solution.pwm)
            except ValueError as exc:
                problems.append(str(exc))
                continue
            self.move_joints(solution.pwm)
            return solution
        raise ArmError("No IK solution passed the table check: " + problems[0])

    # Step 4: individual servo moves

    def move_servo(self, motor, pulse):
        """Send one enabled motor a PWM target. The bridge reports commanded PWM.

        The caller must check physical clearance for this direct joint move.
        """

        name = self.motors[motor]["name"]
        if self.pulses[motor] is None:
            raise ArmError("Motor {} ({}) is off. Enable it first.".format(motor, name))
        low, high = self.limits(motor)
        if pulse < low or pulse > high:
            if motor == GRIPPER_MOTOR:
                raise ArmError(firmware_limit_message((low, high)))
            raise ArmError("Motor {} pulse {} us is outside {}-{} us.".format(motor, pulse, low, high))
        if self.pulses[motor] == pulse:
            return
        self.last_error = None
        if not self.client.move(motor, pulse):
            raise ArmError("Could not send the move for motor {}.".format(motor))

        # The bridge sends a busy state when the move starts and a final one when it ends
        def arrived(event):
            if event is None:
                if self.last_error is not None:
                    raise ArmError(self.last_error)
                return False
            if event["type"] != "state" or int(event["motor"]) != motor:
                return False
            return event["pulse"] == pulse and not event["busy"]

        self._wait_for(arrived, cfg.MOVE_TIMEOUT_S, "motor {} ({})".format(motor, name))

    def set_gripper(self, pulse):
        """Move the gripper to a pulse and wait until the bridge finishes the move."""

        self.move_servo(GRIPPER_MOTOR, pulse)

    def _calibration(self):
        if self.gripper is None:
            raise ArmError("The gripper is not calibrated. Run python tools/servo-calibration/calibration_gui.py "
                           "and use the Gripper button on motor 6.")
        return self.gripper

    def grip(self):
        """Squeeze to the firm grip, let the jaws settle on the cylinder, then back off to the
        hold pulse so the MG996R does not stall at full force for long."""

        calibration = self._calibration()
        self.set_gripper(calibration.firm_us)
        self.wait(cfg.GRIP_SETTLE_S)
        self.set_gripper(calibration.hold_us)

    def release(self):
        """Open the jaws to the release pulse and wait for the piece to come free."""

        calibration = self._calibration()
        self.set_gripper(calibration.release_us)
        self.wait(cfg.RELEASE_SETTLE_S)

    # Step 5: stopping

    def hold(self):
        """Cancel any motion and keep PWM at the last commanded pulses."""

        if self.client.ready:
            self.client.hold()

    def park(self):
        """Move to the park pose. The bridge then disables PWM."""

        if not self.client.park():
            raise ArmError("This bridge cannot park.")

        def park_finished(event):
            return event is not None and event["type"] == "park" and event["stage"] not in ("moving", "settling")

        event = self._wait_for(park_finished, cfg.MOVE_TIMEOUT_S, "parking")
        self._check_stage("Park", event)

    def disconnect(self):
        self.client.disconnect()
