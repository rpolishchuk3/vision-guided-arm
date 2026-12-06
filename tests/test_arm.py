import contextlib
import io
import json
from pathlib import Path
import runpy
import sys
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from robot.arm import Arm, ArmError
from robot.client import RobotClient
from robot.gripper import GripperCalibration


SERVO_CONFIG = runpy.run_path(str(Path(__file__).resolve().parents[1] / "esp32" / "servo_config.py"))
PARK = SERVO_CONFIG["PARK_POSITION"]
PARK_JOINTS = tuple(PARK[motor] for motor in range(1, 6))
# A short lift at park gives the protocol tests a valid path with the measured tool length.
LIFT_JOINTS = (PARK[1], PARK[2] + 25, PARK[3], PARK[4], PARK[5])


class FakeBridge:
    """Serial port stand-in that answers like esp32/serial_bridge.py, finishing every motion at once."""

    def __init__(self):
        self.incoming = bytearray()
        self.written = []
        self.is_open = False
        self.port = None
        self.dtr = False
        self.rts = False
        self.current = {}
        for motor in SERVO_CONFIG["SERVOS"]:
            self.current[motor] = None
        self.ignore_sync = False
        self.sync_reply = None
        # Motor whose state frame after a sync is lost, as when two frames arrive glued together
        self.drop_state_motor = None
        # Pulse the bridge really ends at for one motor, to simulate a move that ends elsewhere
        self.actual_override = None
        self.text = ""

    @property
    def in_waiting(self):
        return len(self.incoming)

    def read(self, count):
        data = bytes(self.incoming[:count])
        del self.incoming[:count]
        return data

    def open(self):
        self.is_open = True

    def close(self):
        self.is_open = False

    def frame(self, *data):
        self.incoming.extend(b"@" + json.dumps(list(data)).encode() + b"\r\n")

    def state(self, motor, busy=False):
        self.frame("s", motor, self.current[motor], busy)

    def write(self, data):
        self.text = self.text + data.decode()
        while True:
            positions = []
            for separator in ("\r", "\n"):
                if separator in self.text:
                    positions.append(self.text.index(separator))
            if not positions:
                break
            end = min(positions)
            line = self.text[:end].strip()
            self.text = self.text[end + 1:]
            if line:
                self.written.append(line)
                self.command(line.split())

    def command(self, parts):
        op = parts[0]
        if op == "hello2":
            self.frame("h2", 6)
            self.frame("cap", "park")
            self.frame("cap", "sync")
        elif op == "joint":
            motor = int(parts[1])
            servo = SERVO_CONFIG["SERVOS"][motor]
            self.frame("j", motor, servo["min_us"], servo["max_us"], servo["center_us"], self.current[motor])
            self.frame("n", motor, servo["name"], servo["model"])
            self.frame("v", motor, 500, 1500)
        elif op == "enable":
            motor = int(parts[1])
            self.current[motor] = int(parts[2])
            self.state(motor)
        elif op == "move":
            motor = int(parts[1])
            self.state(motor, True)
            self.current[motor] = int(parts[2])
            self.state(motor)
        elif op == "sync":
            if self.ignore_sync:
                return
            if self.sync_reply is not None:
                self.frame("sync", self.sync_reply, 2)
                return
            self.frame("sync", "moving")
            for index in range(5):
                self.current[index + 1] = int(parts[6 + index])
                if self.actual_override is not None and self.actual_override[0] == index + 1:
                    self.current[index + 1] = self.actual_override[1]
                if self.drop_state_motor != index + 1:
                    self.state(index + 1)
            self.frame("sync", "done")
        elif op == "pose":
            values = []
            for motor in range(1, 7):
                values.append(self.current[motor])
            self.frame("p", *values)
        elif op == "park":
            self.frame("park", "moving")
            for motor in self.current:
                self.current[motor] = None
                self.state(motor)
            self.frame("park", "done")


class FakeTime:
    def __init__(self):
        self.now = 100.0

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.now = self.now + seconds


class ArmTests(unittest.TestCase):
    def setUp(self):
        self.bridge = FakeBridge()
        self.time = FakeTime()
        self.answers = []
        self.said = []

        def make_client(on_event):
            return RobotClient(on_event, serial_factory=lambda **options: self.bridge, clock=self.time.clock)

        self.arm = Arm(client_factory=make_client, clock=self.time.clock, sleep=self.time.sleep,
                       ask=self.answer, say=self.said.append)

        # The client prints every serial line, which would clutter the test output
        with contextlib.redirect_stdout(io.StringIO()):
            self.arm.connect("COM10")

    def answer(self, prompt):
        return self.answers.pop(0)

    def quietly(self, action, *arguments):
        with contextlib.redirect_stdout(io.StringIO()):
            return action(*arguments)

    def commands(self, op):
        found = []
        for line in self.bridge.written:
            if line.split()[0] == op:
                found.append(line)
        return found

    def test_connect_reads_limits_and_builds_the_kinematics(self):
        self.assertEqual(self.arm.limits(6), (SERVO_CONFIG["SERVOS"][6]["min_us"], SERVO_CONFIG["SERVOS"][6]["max_us"]))
        self.assertIsNotNone(self.arm.kinematics)
        self.assertIsNone(self.arm.pulses[1])

    def test_enable_at_park_after_confirmation(self):
        self.answers = ["y"]
        self.quietly(self.arm.enable_at_park)
        for motor in range(1, 7):
            self.assertEqual(self.arm.pulses[motor], PARK[motor])
        self.assertEqual(len(self.commands("enable")), 6)

    def test_enable_with_typed_pulses_when_not_in_park(self):
        # No, then one invalid entry that is asked again, then a pulse for each motor
        self.answers = ["n", "abc", "1500", "900", "1900", "2000", "1400", "1600"]
        self.quietly(self.arm.enable_at_park)
        self.assertEqual(self.commands("enable")[0], "enable 1 1500")
        self.assertEqual(self.arm.pulses[6], 1600)

    def test_typed_pulse_outside_the_limits_is_asked_again(self):
        # Wrist roll is limited to 1500 us, so 2000 is refused and 1500 is asked for again
        self.answers = ["n", "1500", "900", "1900", "2000", "2000", "1500", "1800"]
        self.quietly(self.arm.enable_at_park)
        self.assertEqual(self.arm.pulses[5], 1500)
        self.assertIn("  Outside the limits.", self.said)

    def test_cancel_while_typing_pulses_enables_nothing(self):
        self.answers = ["n", "q"]
        with self.assertRaisesRegex(ArmError, "Cancelled"):
            self.quietly(self.arm.enable_at_park)
        self.assertEqual(self.commands("enable"), [])

    def test_move_joints_sends_one_synchronized_move(self):
        self.answers = ["y"]
        self.quietly(self.arm.enable_at_park)
        target = LIFT_JOINTS
        self.quietly(self.arm.move_joints, target)
        start_text = " ".join(str(pulse) for pulse in PARK_JOINTS)
        target_text = " ".join(str(pulse) for pulse in target)
        self.assertEqual(self.commands("sync"), ["sync " + start_text + " " + target_text])
        self.assertEqual(self.arm.joint_pwm(), target)

    def test_move_needs_every_joint_enabled(self):
        with self.assertRaisesRegex(ArmError, "off"):
            self.arm.move_joints(PARK_JOINTS)

    def test_failed_sync_is_reported(self):
        self.answers = ["y"]
        self.quietly(self.arm.enable_at_park)
        self.bridge.sync_reply = "start"
        target = LIFT_JOINTS
        with self.assertRaisesRegex(ArmError, "starting pulses"):
            self.quietly(self.arm.move_joints, target)

    def test_timeout_holds_the_arm(self):
        self.answers = ["y"]
        self.quietly(self.arm.enable_at_park)
        self.bridge.ignore_sync = True
        target = LIFT_JOINTS
        with self.assertRaisesRegex(ArmError, "Timed out"):
            self.quietly(self.arm.move_joints, target)
        self.assertEqual(self.bridge.written[-1], "hold")

    def test_move_without_waiting(self):
        self.answers = ["y"]
        self.quietly(self.arm.enable_at_park)
        target = LIFT_JOINTS
        self.assertTrue(self.quietly(self.arm.start_move, target))
        self.assertTrue(self.quietly(self.arm.move_finished, target))
        self.assertEqual(self.arm.joint_pwm(), target)
        # Already there, so nothing is sent
        self.assertFalse(self.quietly(self.arm.start_move, target))
        self.assertEqual(len(self.commands("sync")), 1)

    def test_held_move_without_waiting_is_reported(self):
        self.answers = ["y"]
        self.quietly(self.arm.enable_at_park)
        self.bridge.ignore_sync = True
        target = LIFT_JOINTS
        self.quietly(self.arm.start_move, target)
        self.assertFalse(self.quietly(self.arm.move_finished, target))
        # The bridge answers a hold during a synchronized move like this
        self.bridge.frame("sync", "held")
        with self.assertRaisesRegex(ArmError, "held"):
            self.quietly(self.arm.move_finished, target)

    def target_from_park(self):
        return self.arm.kinematics.inverse_kinematics(140, 0, 100, -60, None,
                                                     current=self.arm.kinematics.pwm_to_angles(PARK_JOINTS))[0].pwm

    def test_lost_state_frame_is_checked_against_a_fresh_pose(self):
        self.answers = ["y"]
        self.quietly(self.arm.enable_at_park)
        self.bridge.drop_state_motor = 2
        target = self.target_from_park()
        self.quietly(self.arm.move_joints, target)
        self.assertEqual(self.arm.joint_pwm(), target)
        self.assertEqual(self.commands("pose"), ["pose"])
        self.assertNotIn("hold", self.bridge.written)

    def test_move_that_really_ends_elsewhere_still_aborts(self):
        self.answers = ["y"]
        self.quietly(self.arm.enable_at_park)
        target = self.target_from_park()
        self.bridge.actual_override = (3, target[2] + 40)
        with self.assertRaisesRegex(ArmError, "fresh pose"):
            self.quietly(self.arm.move_joints, target)
        self.assertEqual(self.commands("pose"), ["pose"])
        self.assertEqual(self.bridge.written[-1], "hold")

    def test_grip_squeezes_then_backs_off_and_release_opens(self):
        self.answers = ["y"]
        self.quietly(self.arm.enable_at_park)
        self.arm.gripper = GripperCalibration(1800, 1950, 2000)
        self.quietly(self.arm.grip)
        self.quietly(self.arm.release)
        self.assertEqual(self.commands("move"), ["move 6 2000", "move 6 " + str(self.arm.gripper.hold_us),
                                                 "move 6 1800"])

    def test_grip_without_calibration_explains_what_to_run(self):
        self.answers = ["y"]
        self.quietly(self.arm.enable_at_park)
        self.arm.gripper = None
        with self.assertRaisesRegex(ArmError, "calibration_gui.py"):
            self.quietly(self.arm.grip)

    def test_gripper_pulse_outside_the_firmware_limits_is_refused(self):
        self.answers = ["y"]
        self.quietly(self.arm.enable_at_park)
        above_limit = self.arm.limits(6)[1] + 1
        with self.assertRaisesRegex(ArmError, "servo_config.py"):
            self.quietly(self.arm.set_gripper, above_limit)


if __name__ == "__main__":
    unittest.main()
