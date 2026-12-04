"""Camera calibration of the arm kinematics, from tag 4 on the wrist.

    python scripts/calibrate_kinematics.py --list-poses
    python scripts/calibrate_kinematics.py --port /dev/ttyACM0 --camera 0
    python scripts/calibrate_kinematics.py --fit-only data/kinematic_calibration/run-20261204-150000.json

--list-poses plans every move from the park pose and prints it. No serial, no camera.

The live run moves the arm. Before it, check with python vision/viewer.py that the camera sees
all four board tags with the arm parked, and tag 4 when the arm is above the board. Then:

  1. The camera is located from the four board tags, before the arm is connected.
  2. The arm is enabled at the park pose (you confirm the pose), and the whole list of moves is
     shown. You answer once, then the arm visits every pose. Ctrl+C holds the arm at any time.
  3. At each pose the arm settles, then tag 4 is averaged over several frames. Every pose is
     saved to a data file in data/kinematic_calibration/ right away.
  4. The joint offsets (and, if needed, link lengths) are fitted. Errors per pose before and
     after are printed. You decide whether to save config/kinematic_correction.json.
  5. Optionally, 4 other poses check the fit with the corrected model.

--fit-only repeats steps 4 and 5 offline on a saved data file (5 only if it has check poses).
The upper arm and forearm lengths are fitted along with the offsets. A wrong link length hardly
shows in the tag error (the tag is 159 mm from the grip point, on the other side of the wrist)
but moves the grip point by several mm, so --offsets-only should only be used for comparison.
--fixed-board keeps BOARD_CENTER_ARM_MM as it is instead of fitting a shift of the board.
"""

import argparse
from datetime import datetime
import math
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import calibration_config as cal
from config import geometry_config as geom
from config import vision_config
from robot.arm import Arm, ArmError
from robot.calibration_poses import make_poses, plan_calibration
from robot.joint_calibration import load_calibrations
from robot.kinematic_correction import (CORRECTION_PATH, KinematicCorrection, saved_correction_or_none,
                                        save_kinematic_correction)
from robot.kinematic_fit import (FitProblem, PoseMeasurement, average_samples, current_board_placement,
                                 errors_with_correction, fit_correction, load_run, rms_height, rms_xy, save_run,
                                 tag_center_pixel)
from robot.kinematics import ArmKinematics
from robot.pick_place import PlanError, describe_waypoint, offline_kinematics, park_pwm


REPOSITORY = Path(__file__).resolve().parents[1]


class CalibrationError(RuntimeError):
    """The calibration cannot go on. The arm has been told to hold."""


def parse_arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--list-poses", action="store_true", help="print the planned moves, move nothing")
    mode.add_argument("--fit-only", metavar="DATAFILE", help="fit a saved data file, move nothing")
    parser.add_argument("--port", default="/dev/ttyACM0", help="ESP32 serial port (default: %(default)s)")
    parser.add_argument("--camera", type=int, default=vision_config.CAMERA_INDEX,
                        help="OpenCV camera index (default: %(default)s)")
    parser.add_argument("--offsets-only", action="store_true",
                        help="fit only the joint offsets (and board), not the link lengths")
    parser.add_argument("--fixed-board", action="store_true", help="keep BOARD_CENTER_ARM_MM, do not fit it")
    return parser.parse_args(argv)


def ask_yes(question):
    """True only when the answer is y."""
    answer = input(question + " [y/N] ").strip().lower()
    return answer == "y"


def raw_angles(measurements):
    """Kinematic angles of each measurement's pulses, without any correction. The firmware limits
    do not matter here, only the calibration curves, so the limits are left open."""

    limits = {}
    for joint in geom.JOINTS:
        limits[joint] = (float("-inf"), float("inf"))
    kinematics = ArmKinematics(load_calibrations(), limits)

    angles = []
    for measurement in measurements:
        angles.append(kinematics.pwm_to_angles(measurement.pwm))
    return angles


def raw_error(measurement, camera, placement):
    """Predicted minus measured tag position of one pose with the measured model, in mm."""

    problem = FitProblem([measurement], raw_angles([measurement]), camera, placement, False, False)
    return problem.pose_errors([0.0, 0.0, 0.0, 0.0])[0]


# Step 1: printing plans and results

def print_plan(title, plan):
    print(title)
    for number, step in enumerate(plan.steps, 1):
        print("  {:2d}. {}".format(number, describe_waypoint(step)))
    if plan.warnings:
        print("Watch for:")
        for warning in plan.warnings:
            print("  - " + warning)


def print_errors(labels, columns):
    """Table of per-pose errors. columns is a list of (heading, list of (dx, dy, dz))."""

    header = "  {:<18}".format("pose")
    for heading, errors in columns:
        header = header + " | {:^23}".format(heading + " dx dy dz")
    print(header)
    for index, label in enumerate(labels):
        line = "  {:<18}".format(label)
        for heading, errors in columns:
            dx, dy, dz = errors[index]
            line = line + " | {:7.1f} {:7.1f} {:7.1f}".format(dx, dy, dz)
        print(line)
    for heading, errors in columns:
        print("  {}: RMS across the table {:.1f} mm, RMS height {:.1f} mm".format(
            heading, rms_xy(errors), rms_height(errors)))


def print_fit(result, labels):
    print()
    print("Fitted values (change from the measured model, plus or minus one standard deviation):")
    for name, value, error in zip(result.names, result.values, result.std_errors):
        if "offset" in name:
            unit = "deg"
        else:
            unit = "mm"
        print("  {:<16} {:+7.2f} +- {:5.2f} {}".format(name, value, error, unit))
    print("  links: upper arm {:.1f}, forearm {:.1f}, tool {:.1f} mm".format(
        result.links_mm[0], result.links_mm[1], result.links_mm[2]))
    print("  board centre in the arm frame: ({:.1f}, {:.1f}) mm".format(
        result.board_center_arm_mm[0], result.board_center_arm_mm[1]))
    for first, second, correlation in result.correlated:
        print("  The data barely separates {} and {} (correlation {:+.2f}). Together they fit, each alone is "
              "uncertain.".format(first, second, correlation))

    print()
    print("Error per pose, predicted minus measured tag position (mm):")
    print_errors(labels, [("before", result.errors_before), ("after", result.errors_after)])


def print_tag_noise(measurements):
    """Average scatter of the samples. A bigger wrist tag gives a steadier height."""

    if len(measurements) == 0:
        return
    total_xy = 0.0
    total_height = 0.0
    for measurement in measurements:
        total_xy = total_xy + max(measurement.spread_mm[0], measurement.spread_mm[1])
        total_height = total_height + measurement.spread_mm[2]
    mean_xy = total_xy / len(measurements)
    mean_height = total_height / len(measurements)
    print("Tag scatter within a pose: {:.2f} mm across the table, {:.2f} mm in height.".format(mean_xy, mean_height))
    if mean_height > cal.HEIGHT_SPREAD_WARN_MM:
        print("The height scatters a lot. Its noise shrinks with the tag's size in the image, so a 36 mm tag "
              "instead of 18 mm would roughly halve it. Update GRIPPER_TAG_MM and TAG_ABOVE_WRIST_MM after.")


# Step 2: fitting

def fit(camera, placement, measurements, arguments):
    """Fit the fit poses, leaving the check poses out."""

    used = []
    for measurement in measurements:
        if not measurement.validation:
            used.append(measurement)
    angles = raw_angles(used)
    fit_links = not arguments.offsets_only
    fit_board = not arguments.fixed_board
    result = fit_correction(used, angles, camera, placement, fit_links, fit_board)

    labels = []
    for measurement in used:
        labels.append(measurement.label)
    print_fit(result, labels)
    print_tag_noise(used)
    return result


def make_correction(result, data_file):
    return KinematicCorrection(result.offsets_deg, result.links_mm, result.board_center_arm_mm,
                               rms_xy(result.errors_before), rms_xy(result.errors_after), str(data_file))


def offer_save(correction):
    """Ask before writing the correction, and say what else has to change with it."""

    print()
    if not ask_yes("Save the correction to {}?".format(CORRECTION_PATH)):
        print("Not saved.")
        return False

    save_kinematic_correction(correction)
    print("Saved. The demo, robot/arm.py and the Cartesian GUI now use it.")
    current = vision_config.BOARD_CENTER_ARM_MM
    center = correction.board_center_arm_mm
    if abs(center[0] - current[0]) > 0.05 or abs(center[1] - current[1]) > 0.05:
        print("Now set BOARD_CENTER_ARM_MM = ({:.1f}, {:.1f}) in config/vision_config.py. The correction only "
              "holds with that board placement, and the demo warns until it matches.".format(center[0], center[1]))
    return True


def report_validation(camera, placement, measurements, correction):
    checks = []
    for measurement in measurements:
        if measurement.validation:
            checks.append(measurement)
    if len(checks) == 0:
        return

    angles = raw_angles(checks)
    without = errors_with_correction(checks, angles, camera, placement,
                                     KinematicCorrection((0.0,) * 5, (geom.UPPER_ARM_MM, geom.FOREARM_MM,
                                                                      geom.TOOL_MM), placement.center_arm_mm))
    with_fit = errors_with_correction(checks, angles, camera, placement, correction)
    labels = []
    for measurement in checks:
        labels.append(measurement.label)
    print()
    print("Check poses, not used in the fit, predicted minus measured (mm):")
    print_errors(labels, [("measured model", without), ("corrected", with_fit)])


# Step 3: measuring with the camera

class TagMeter:
    """Camera, board tracking and tag averaging for the live run."""

    def __init__(self, camera_index):
        # Imported here so --list-poses and --fit-only work without opening a camera
        from vision import board as board_geometry
        from vision.tracker import BoardTracker
        from vision.viewer import FrameSource

        self.board_geometry = board_geometry
        self.source = FrameSource(camera_index, None)
        self.tracker = BoardTracker(board_geometry.load_layout())
        self.camera = None
        self.start_center_pixel = None

    def locate_camera(self):
        """Find the camera from all four board tags. Run it with the arm out of the way."""

        for frame_number in range(cal.MAX_FRAMES_PER_POSE):
            self.tracker.update(self.source.read())
            board_tags = self.tracker.board_tags
            if board_tags is not None and len(board_tags) == 4:
                self.camera = self.tracker.camera()
                if self.camera is not None:
                    break
        if self.camera is None:
            raise CalibrationError("The camera does not see all four board tags ({}). Check with "
                                   "python vision/viewer.py.".format(self.tracker.status))

        center = self.board_geometry.GRID_MM / 2
        self.start_center_pixel = self.board_geometry.board_to_pixel(self.tracker.homography, center, center)
        height = abs(float(self.camera.position[2][0]))
        print("Camera located {:.0f} mm above the board.".format(height))

    def check_board(self):
        """Stop if the board or the camera moved since the start, because the camera model is then wrong."""

        if self.tracker.homography is None:
            return
        center = self.board_geometry.GRID_MM / 2
        u, v = self.board_geometry.board_to_pixel(self.tracker.homography, center, center)
        du = u - self.start_center_pixel[0]
        dv = v - self.start_center_pixel[1]
        shift = math.sqrt(du**2 + dv**2)
        if shift > vision_config.BOARD_MOVED_PX:
            raise CalibrationError("The board or the camera moved by {:.0f} px since the start. Fix them in "
                                   "place and run the calibration again.".format(shift))

    def measure(self, label, pwm, validation):
        """Average tag 4 over several frames. Returns a PoseMeasurement, or None if it was not seen enough."""

        from vision.camera import gripper_tag_position

        # Cameras buffer a few frames, so throw away the ones taken while the arm was moving
        for frame_number in range(cal.FLUSH_FRAMES):
            self.source.read()

        samples = []
        frames = 0
        while len(samples) < cal.SAMPLES_PER_POSE and frames < cal.MAX_FRAMES_PER_POSE:
            frames = frames + 1
            self.tracker.update(self.source.read())
            self.check_board()
            corners = self.tracker.gripper_tag
            if corners is None:
                continue
            position = gripper_tag_position(self.camera, corners)
            if position is None:
                continue
            height = self.camera.up_sign * float(position[2][0])
            u, v = tag_center_pixel(corners)
            samples.append((float(position[0][0]), float(position[1][0]), height, u, v))

        averaged = average_samples(samples)
        if averaged is None or averaged.kept < cal.MIN_SAMPLES_PER_POSE:
            return None
        return PoseMeasurement(label, tuple(pwm), averaged.board_mm, averaged.pixel, averaged.spread_mm,
                               averaged.kept, validation)

    def close(self):
        self.source.close()


def run_poses(arm, meter, plan, measured, measurements, placement, data_file, created):
    """Move through a plan, measuring at the calibration poses and saving after each one."""

    for step in plan.steps:
        print(describe_waypoint(step))
        arm.move_joints(step.pwm)
        pose = measured.get(step.label)
        if pose is None:
            continue

        # Let the arm stop swaying, while still reading the serial port
        arm.wait(cal.SETTLE_S)
        measurement = meter.measure(step.label, step.pwm, pose.validation)
        if measurement is None:
            print("  tag 4 not seen in enough frames, pose skipped")
            continue
        measurements.append(measurement)
        save_run(data_file, meter.camera, placement, measurements, created)

        dx, dy, dz = raw_error(measurement, meter.camera, placement)
        print("  tag at board ({:.1f}, {:.1f}) mm, height {:.1f} mm, from {} samples, scatter {:.1f} {:.1f} {:.1f} mm"
              .format(measurement.tag_board_mm[0], measurement.tag_board_mm[1], measurement.tag_board_mm[2],
                      measurement.samples, measurement.spread_mm[0], measurement.spread_mm[1],
                      measurement.spread_mm[2]))
        print("  measured model error (predicted minus measured): dx {:.1f}  dy {:.1f}  dz {:.1f} mm".format(dx, dy, dz))

        # A pose much lower than predicted means later, lower poses could come close to the handles
        if dz > cal.STOP_LOW_BY_MM:
            arm.hold()
            if not ask_yes("  The tag is {:.0f} mm lower than predicted. Go on to the next poses?".format(dz)):
                raise CalibrationError("Stopped after {}, which was {:.0f} mm lower than predicted.".format(
                    step.label, dz))


def run_live(arguments):
    placement = current_board_placement()
    created = datetime.now().strftime("%Y%m%d-%H%M%S")
    data_file = REPOSITORY / cal.DATA_FOLDER / "run-{}.json".format(created)
    measurements = []

    # Step 1: camera first, so a camera problem stops the run before the arm is enabled
    meter = TagMeter(arguments.camera)
    arm = None
    try:
        print("Keep the arm parked, away from the board tags.")
        meter.locate_camera()

        # Step 2: connect, confirm the park pose, plan every move and ask once
        print("Support the arm and clear its path before continuing.")
        correction = saved_correction_or_none()
        if correction is not None:
            print("Planning with the saved kinematic correction. The fit itself starts from the measured model.")
        arm = Arm()
        arm.connect(arguments.port, correction)
        arm.enable_at_park()

        poses = make_poses(cal.FIT_POSES, False)
        plan, measured = plan_calibration(arm.kinematics, arm.joint_pwm(), poses)
        print_plan("Calibration moves:", plan)
        print("Ctrl+C holds the arm at any time. Measurements are saved to {}.".format(data_file))
        if not ask_yes("Run all {} moves without asking again?".format(len(plan.steps))):
            print("Nothing moved.")
            return 1

        # Step 3: measure
        run_poses(arm, meter, plan, measured, measurements, placement, data_file, created)
        if len(measurements) == 0:
            print("No pose was measured. Check that the camera sees tag 4 above the board.")
            return 1

        # Step 4: fit
        result = fit(meter.camera, placement, measurements, arguments)
        fitted = make_correction(result, data_file)
        offer_save(fitted)

        # Step 5: check poses, planned with the corrected model
        print()
        if ask_yes("Measure the {} check poses with the corrected model?".format(len(cal.VALIDATION_POSES))):
            limits = {}
            for joint in geom.JOINTS:
                limits[joint] = arm.limits(joint)
            corrected = ArmKinematics(load_calibrations(), limits, fitted)
            check_plan, check_measured = plan_calibration(corrected, arm.joint_pwm(),
                                                          make_poses(cal.VALIDATION_POSES, True))
            print_plan("Check moves:", check_plan)
            if ask_yes("Run all {} moves without asking again?".format(len(check_plan.steps))):
                run_poses(arm, meter, check_plan, check_measured, measurements, placement, data_file, created)
                report_validation(meter.camera, placement, measurements, fitted)

        print()
        if ask_yes("Park and disable PWM?"):
            arm.park()
        print("Raw data: {}".format(data_file))
        return 0
    except (PlanError, CalibrationError, ArmError) as exc:
        if arm is not None:
            arm.hold()
        print("Stopped: " + str(exc))
        return 1
    except KeyboardInterrupt:
        if arm is not None:
            arm.hold()
        print("Interrupted. The arm holds its last pose.")
        return 130
    finally:
        if measurements:
            print("Measurements so far are in {}. Fit them again with --fit-only.".format(data_file))
        if arm is not None:
            # Disconnecting sends hold, so PWM stays on at the last commanded pose
            arm.disconnect()
        meter.close()


def run_fit_only(arguments):
    camera, placement, measurements, data = load_run(arguments.fit_only)
    print("{} poses from {} (board centre then {}).".format(len(measurements), arguments.fit_only,
                                                            placement.center_arm_mm))
    try:
        result = fit(camera, placement, measurements, arguments)
    except ValueError as exc:
        print("Cannot fit: " + str(exc))
        return 1
    fitted = make_correction(result, arguments.fit_only)
    report_validation(camera, placement, measurements, fitted)
    offer_save(fitted)
    return 0


def list_poses():
    correction = saved_correction_or_none()
    kinematics = offline_kinematics(correction)
    try:
        plan, measured = plan_calibration(kinematics, park_pwm(), make_poses(cal.FIT_POSES, False))
        print_plan("Calibration moves from the park pose:", plan)
        print()
        plan, measured = plan_calibration(kinematics, plan.steps[-1].pwm, make_poses(cal.VALIDATION_POSES, True))
        print_plan("Check moves (planned here with the current model, live with the fitted one):", plan)
    except PlanError as exc:
        print("Cannot plan: " + str(exc))
        return 1
    return 0


def main(argv=None):
    arguments = parse_arguments(argv)
    if arguments.list_poses:
        return list_poses()
    if arguments.fit_only is not None:
        return run_fit_only(arguments)
    return run_live(arguments)


if __name__ == "__main__":
    sys.exit(main())
