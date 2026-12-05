"""Open-loop pick-and-place of one piece, confirmed move by move.

    python scripts/pick_place_demo.py --pick-cell 1 1 --place-cell 0 2 --dry-run
    python scripts/pick_place_demo.py --pick-cell 1 1 --place-cell 0 2 --hover-only
    python scripts/pick_place_demo.py --pick-cell 1 1 --place-cell 0 2
    python scripts/pick_place_demo.py --pick-xy 140 0 --place-cell 2 0 --port /dev/ttyACM0

Cells are (row, col) as in vision/board.py: row 0 is the far row next to the title, row 2 is
next to the arm, col 0 is on the arm's left. --pick-xy is in the arm frame (x forward, y left, mm).
--dry-run plans from the park pose without connecting, and moves nothing.
--hover-only visits the hover points above the piece and the target and never descends or uses
the gripper. Use it to check where the arm really goes before trusting a full run.

Every move is a staged transit: straight up to the travel height, across, straight down, in
short steps. The plan is shown and confirmed one segment at a time. Each step prints the planned
upper arm and forearm angles from horizontal and the gripper angle from vertical, to check with a
phone level held along each link.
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
                              park_pwm, plan_park_return, plan_pick_place, step_groups)
from vision.board import cell_center_arm


def parse_arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    pick = parser.add_mutually_exclusive_group(required=True)
    pick.add_argument("--pick-cell", nargs=2, type=int, metavar=("ROW", "COL"), help="cell the piece is in")
    pick.add_argument("--pick-xy", nargs=2, type=float, metavar=("X", "Y"), help="piece handle in the arm frame, mm")
    parser.add_argument("--place-cell", nargs=2, type=int, metavar=("ROW", "COL"), required=True,
                        help="cell to place the piece in")
    parser.add_argument("--port", default="/dev/ttyACM0", help="ESP32 serial port (default: %(default)s)")
    parser.add_argument("--dry-run", action="store_true", help="plan from the park pose and print it, no serial")
    parser.add_argument("--hover-only", action="store_true",
                        help="stop at the hover points, never descend or move the gripper")
    arguments = parser.parse_args(argv)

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
    """One line per segment: a transit's short steps share a label, so only the segment's last
    step (where it ends) is shown, with the number of steps."""

    print("Plan:")
    for number, group in enumerate(step_groups(plan.steps), 1):
        if len(group) == 1:
            count = ""
        else:
            count = " ({} steps, ends at)".format(len(group))
        print("  {:2d}.{} {}".format(number, count, describe_step(group[-1], arm)))
    if plan.warnings:
        print("Watch for:")
        for warning in plan.warnings:
            print("  - " + warning)


def make_confirm(arm):
    """Ask before every segment (steps sharing a label). Enter runs it, a runs the rest without
    asking, anything else stops. Every step is printed as it runs."""

    state = {"ask": True, "label": None}

    def confirm(step):
        new_segment = step.label != state["label"]
        state["label"] = step.label
        if not state["ask"] or not new_segment:
            print("  " + describe_step(step, arm))
            return True
        print()
        print("Next: " + describe_step(step, arm))
        answer = input("[Enter] run this segment, a = run all remaining, s = stop and hold: ").strip().lower()
        if answer == "":
            return True
        if answer == "a":
            state["ask"] = False
            return True
        return False

    return confirm


def return_and_park(arm, confirm):
    """Staged transit back to the park pulses, then the firmware park, which disables PWM."""

    plan = plan_park_return(arm.kinematics, arm.joint_pwm())
    print_plan(plan, arm)
    if not execute(arm, plan, confirm):
        print("Stopped. The arm holds its last pose.")
        return False
    arm.park()
    return True


def main(argv=None):
    arguments = parse_arguments(argv)

    if arguments.pick_cell is not None:
        pick_xy = cell_center_arm(arguments.pick_cell[0], arguments.pick_cell[1])
    else:
        pick_xy = (arguments.pick_xy[0], arguments.pick_xy[1])
    place_xy = cell_center_arm(arguments.place_cell[0], arguments.place_cell[1])
    print("Pick at x {:.1f} y {:.1f} mm, place at x {:.1f} y {:.1f} mm.".format(
        pick_xy[0], pick_xy[1], place_xy[0], place_xy[1]))

    # The camera calibration, if it has been run, corrects the joint angles and link lengths
    correction = saved_correction_or_none()
    if correction is None:
        print("No kinematic correction saved, using the measured model.")
    else:
        print("Using the kinematic correction in config/kinematic_correction.json.")

    # Step 1: dry run plans from the park pose with the firmware limits, without the arm
    if arguments.dry_run:
        try:
            plan = plan_pick_place(offline_kinematics(correction), park_pwm(), pick_xy, place_xy)
        except PlanError as exc:
            print("Cannot plan: " + str(exc))
            return 1
        if arguments.hover_only:
            plan = hover_only(plan)
        print_plan(plan, None)
        return 0

    # Step 2: connect and enable. Enabling asks whether the arm is really in the park pose.
    print("Support the arm and clear its path before continuing.")
    arm = Arm()
    try:
        arm.connect(arguments.port, correction)
        arm.enable_at_park()

        # Hovering never touches the gripper, so it does not need the gripper calibration
        if arm.gripper is None and not arguments.hover_only:
            print("The gripper is not calibrated. Run python tools/servo-calibration/calibration_gui.py first.")
            return 1

        # Step 3: plan from where the arm actually is, and show the whole plan first
        plan = plan_pick_place(arm.kinematics, arm.joint_pwm(), pick_xy, place_xy)
        if arguments.hover_only:
            plan = hover_only(plan)
            print("Hover only: the arm stops at each hover point and never descends.")
        print_plan(plan, arm)

        # Step 4: run it, one confirmed segment at a time
        confirm = make_confirm(arm)
        finished = execute(arm, plan, confirm)
        if not finished:
            print("Stopped. The arm holds its last pose.")
            return 1

        answer = input("Done. Go back to park and disable PWM? [y/N] ").strip().lower()
        if answer == "y":
            return_and_park(arm, make_confirm(arm))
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
