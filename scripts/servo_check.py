"""Jog one servo by PWM through the ESP32 bridge."""

import argparse
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from robot.arm import Arm, ArmError
from robot.client import JOINT_COUNT
from robot.pick_place import read_servo_config


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("motor", type=int, choices=range(1, JOINT_COUNT + 1), help="servo ID")
    parser.add_argument("--port", default="/dev/ttyACM0", help="ESP32 serial port (default: %(default)s)")
    parser.add_argument("--step", type=int, default=read_servo_config()["DEFAULT_STEP_US"],
                        help="PWM change per key command, in us (default: %(default)s)")
    parser.add_argument("--start-pwm", type=int, help="initial pulse matching the physical pose if the motor is off")
    parser.add_argument("--gui", action="store_true", help="open the single-servo window")
    arguments = parser.parse_args(argv)
    if arguments.step <= 0:
        parser.error("--step must be positive")

    if arguments.gui:
        from gui.servo_check import run

        return run(arguments.motor, arguments.port, arguments.step, arguments.start_pwm)

    arm = Arm()
    motor = arguments.motor
    print("Support the arm and clear the joint's travel. If the bridge restarts, PWM may switch off.")
    try:
        arm.connect_controller(arguments.port)
        low, high = arm.limits(motor)
        print("Motor {} ({}) | PWM limits {}-{} us".format(motor, arm.motors[motor]["name"], low, high))
        if arm.pulses[motor] is None:
            if arguments.start_pwm is None:
                raise ArmError("Motor is off. Pass --start-pwm with the pulse matching its current physical pose.")
            if not low <= arguments.start_pwm <= high:
                raise ArmError("--start-pwm must be within {}-{} us.".format(low, high))
            answer = input("Enable immediately at {} us? Confirm the joint is already near that pose [y/N] ".format(
                arguments.start_pwm)).strip().lower()
            if answer != "y":
                return 0
            arm.enable({motor: arguments.start_pwm})

        print("+ or - changes PWM by {} us. Press Enter after each command, or q to quit and hold.".format(
            arguments.step))
        print("The prompt shows commanded PWM. Measure the actual joint angle separately.")
        while True:
            pulse = arm.pulses[motor]
            command = input("M{} at {} us > ".format(motor, pulse)).strip().lower()
            if command == "q":
                return 0
            if command == "+":
                target = pulse + arguments.step
            elif command == "-":
                target = pulse - arguments.step
            else:
                print("Use +, - or q.")
                continue

            if not low <= target <= high:
                print("{} us is outside {}-{} us.".format(target, low, high))
                continue
            arm.move_servo(motor, target)
    except (KeyboardInterrupt, EOFError):
        print("\nStopped. The controller keeps the last commanded PWM.")
        return 130
    except ArmError as exc:
        print("Stopped: " + str(exc), file=sys.stderr)
        return 1
    finally:
        arm.disconnect()


if __name__ == "__main__":
    sys.exit(main())
