"""Open-loop pick-and-place of one piece, confirmed move by move.

    python scripts/pick_place_demo.py --pick-cell 1 1 --place-cell 0 2 --dry-run
    python scripts/pick_place_demo.py --pick-cell 1 1 --place-cell 0 2 --hover-only
    python scripts/pick_place_demo.py --pick-xy 78.4 -55.6 --taught-hover
    python scripts/pick_place_demo.py --pick-cell 1 1 --place-cell 0 2
    python scripts/pick_place_demo.py --pick-xy 140 0 --place-cell 2 0 --port /dev/ttyACM0

Cells are (row, col) as in vision/board.py: row 0 is the far row next to the title, row 2 is
next to the arm, col 0 is on the arm's left. --pick-xy is in the arm frame (x forward, y left, mm).
--dry-run plans from the park pose without connecting, and moves nothing.
--hover-only visits the hover points above the piece and the target and holds at the final pose.
Use it to check where the arm really goes before trusting a full run.
--taught-hover holds over the pickup point at the wrist camera's saved Teach height and orientation.
"""

import argparse
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from robot.arm import Arm, ArmError
from robot.gripper import load_gripper_calibration
from robot.kinematic_correction import saved_correction_or_none
from robot.pick_place import (GripperStep, PlanError, describe_waypoint, execute, hover_only, offline_kinematics,
                              park_pwm, plan_pick_place, plan_taught_pickup_hover)
from vision.board import cell_center_arm
from vision.wrist_profile import load_wrist_profile


def parse_arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pick = parser.add_mutually_exclusive_group(required=True)
    pick.add_argument("--pick-cell", nargs=2, type=int, metavar=("ROW", "COL"), help="cell the piece is in")
    pick.add_argument("--pick-xy", nargs=2, type=float, metavar=("X", "Y"), help="piece handle in the arm frame, mm")
    parser.add_argument("--place-cell", nargs=2, type=int, metavar=("ROW", "COL"),
                        help="cell to place the piece in")
    parser.add_argument("--port", default="/dev/ttyACM0", help="ESP32 serial port (default: %(default)s)")
    parser.add_argument("--dry-run", action="store_true", help="plan from the park pose and print it, no serial")
    hover = parser.add_mutually_exclusive_group()
    hover.add_argument("--hover-only", action="store_true",
                       help="visit the pick and place hover points and hold at the final pose")
    hover.add_argument("--taught-hover", action="store_true",
                       help="hold over the piece at the saved wrist Teach height, pitch, and roll")
    arguments = parser.parse_args(argv)
    if not arguments.taught_hover and arguments.place_cell is None:
        parser.error("--place-cell is required for pick and place.")

    for name in ("pick_cell", "place_cell"):
        cell = getattr(arguments, name)
        if cell is not None:
            for value in cell:
                if value < 0 or value > 2:
                    parser.error("Cell rows and columns go from 0 to 2.")
    return arguments


def describe_step(step, arm):
    """Text shown before each step, with the pulses that will be sent."""

    if not isinstance(step, GripperStep):
        return describe_waypoint(step)

    if arm is not None:
        calibration = arm.gripper
    else:
        # Dry run: show the pulses saved by the calibration tool
        calibration = load_gripper_calibration()
    if calibration is None:
        return "{} (gripper not calibrated)".format(step.label)
    if step.action == "grip":
        return "{}: gripper to firm {} us, then hold {} us".format(step.label, calibration.firm_us, calibration.hold_us)
    return "{}: gripper to release {} us".format(step.label, calibration.release_us)


def print_plan(plan, arm):
    print("Plan:")
    for number, step in enumerate(plan.steps, 1):
        print("  {:2d}. {}".format(number, describe_step(step, arm)))
    if plan.warnings:
        print("Watch for:")
        for warning in plan.warnings:
            print("  - " + warning)


def make_confirm(arm):
    """Ask before every step. Enter runs it, a runs the rest without asking, anything else stops."""

    state = {"ask": True}

    def confirm(step):
        if not state["ask"]:
            print("  " + describe_step(step, arm))
            return True
        print()
        print("Next: " + describe_step(step, arm))
        answer = input("[Enter] run, a = run all remaining, s = stop and hold: ").strip().lower()
        if answer == "":
            return True
        if answer == "a":
            state["ask"] = False
            return True
        return False

    return confirm


def main(argv=None):
    arguments = parse_arguments(argv)

    if arguments.pick_cell is not None:
        pick_xy = cell_center_arm(arguments.pick_cell[0], arguments.pick_cell[1])
    else:
        pick_xy = (arguments.pick_xy[0], arguments.pick_xy[1])
    if arguments.taught_hover:
        try:
            profile = load_wrist_profile()
        except (OSError, ValueError) as exc:
            print("Cannot load wrist Teach. " + str(exc))
            return 1
        if (profile is None or profile.alignment is None or profile.alignment.pickup_centroid is None
                or not profile.alignment.matches_kinematics):
            print("Finish wrist Teach for the current kinematics in Robot Arm Control before using --taught-hover.")
            return 1
        print("Check wrist camera hover at x {:.1f} y {:.1f} mm.".format(*pick_xy))
    else:
        place_xy = cell_center_arm(*arguments.place_cell)
        print("Pick at x {:.1f} y {:.1f} mm, place at x {:.1f} y {:.1f} mm.".format(*pick_xy, *place_xy))

    def make_plan(kinematics, start):
        if arguments.taught_hover:
            return plan_taught_pickup_hover(kinematics, start, pick_xy, profile.alignment.hover)
        plan = plan_pick_place(kinematics, start, pick_xy, place_xy)
        return hover_only(plan) if arguments.hover_only else plan

    hover_test = arguments.hover_only or arguments.taught_hover

    # The camera calibration, if it has been run, corrects the joint angles and link lengths
    correction = saved_correction_or_none()
    if correction is None:
        print("No kinematic correction saved, using the measured model.")
    else:
        print("Using the kinematic correction in config/kinematic_correction.json.")

    # Step 1: dry run plans from the park pose with the firmware limits, without the arm
    if arguments.dry_run:
        try:
            plan = make_plan(offline_kinematics(correction), park_pwm())
        except PlanError as exc:
            print("Cannot plan: " + str(exc))
            return 1
        print_plan(plan, None)
        return 0

    # Step 2: connect and enable. Enabling asks whether the arm is really in the park pose.
    print("Support the arm and clear its path before continuing.")
    arm = Arm()
    try:
        arm.connect(arguments.port, correction)
        arm.enable_at_park()

        # Hovering never touches the gripper, so it does not need the gripper calibration
        if arm.gripper is None and not hover_test:
            print("The gripper is not calibrated. Run python tools/servo-calibration/calibration_gui.py first.")
            return 1

        # Step 3: plan from where the arm actually is, and show the whole plan first
        plan = make_plan(arm.kinematics, arm.joint_pwm())
        print_plan(plan, arm)

        # Step 4: run it, one confirmed step at a time
        finished = execute(arm, plan, make_confirm(arm))
        if not finished:
            print("Stopped. The arm holds its last pose.")
            return 1
        if hover_test:
            print("Hover test complete. The arm holds its last pose.")
            return 0

        answer = input("Done. Park and disable PWM? [y/N] ").strip().lower()
        if answer == "y":
            arm.park()
        return 0
    except PlanError as exc:
        print("Cannot plan: " + str(exc))
        return 1
    except ArmError as exc:
        arm.hold()
        print("Stopped: " + str(exc))
        return 1
    except KeyboardInterrupt:
        arm.hold()
        print("Interrupted. The arm holds its last pose.")
        return 130
    finally:
        # Disconnecting sends hold, so PWM stays on at the last commanded pose
        arm.disconnect()


if __name__ == "__main__":
    sys.exit(main())
