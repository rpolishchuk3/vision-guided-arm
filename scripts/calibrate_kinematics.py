"""Camera calibration of the arm kinematics, from tag 4 on the wrist.

    python scripts/calibrate_kinematics.py --list-poses
    python scripts/calibrate_kinematics.py --port /dev/ttyACM0 --camera 0
    python scripts/calibrate_kinematics.py --fit-only data/kinematic_calibration/run-20261204-150000.json

--list-poses plans every move from the park pose and prints it. No serial, no camera.

The live run moves the arm. Before it, check with python vision/viewer.py that the camera sees
all four board tags with the arm parked, and tag 4 when the arm is above the board. Then:

  1. The camera is located from the four board tags, before the arm is connected.
  2. The arm is enabled at the park pose (you confirm the pose), and the whole list of moves is
     shown, one line per segment. You answer once, then the arm visits every pose by staged
     transits (straight up, across, straight down). Ctrl+C holds the arm at any time.
  3. At each pose the arm settles, then tag 4 is averaged over several frames: its position and
     its tilt, which gives the gripper pitch. Every pose is saved to a data file in
     data/kinematic_calibration/ right away. The arm holds and asks before going on when a pose
     is measured much lower than predicted, or when the grip point is measured below
     MIN_MEASURED_GRIP_Z_MM.
  4. The joint offsets, link lengths and sag are fitted. Errors per pose before and after are
     printed. You decide whether to save config/kinematic_correction.json.
  5. Optionally, 4 other poses check the fit with the corrected model.
  6. Optionally, back to park by a staged transit, then PWM off.

--fit-only repeats steps 4 and 5 offline on a saved data file (5 only if it has check poses).
The upper arm and forearm lengths are fitted along with the offsets. A wrong link length hardly
shows in the tag error (the tag is 159 mm from the grip point, on the other side of the wrist)
but moves the grip point by several mm, so --offsets-only should only be used for comparison.
Sag (shoulder and elbow drooping more the further the arm reaches) is fitted too, because in
simulation an unfitted sag of 3 to 4 degrees per 100 mm left 9 to 23 mm at the cells while the
tag errors still looked small. --no-sag turns it off. --no-tilt ignores the measured tag tilt.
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
from robot.kinematic_correction import (CORRECTION_PATH, SAVE_ANYWAY_TEXT, KinematicCorrection, save_kinematic_correction,
                                        save_warning, saved_correction_or_none)
from robot.kinematic_fit import (FitProblem, PoseMeasurement, average_samples, current_board_placement,
                                 errors_with_correction, fit_correction, load_run, measured_pitch_deg, rms_height,
                                 rms_pitch, rms_xy, save_run, tag_center_pixel, uncorrected_angles)
from robot.kinematics import ArmKinematics
from robot.pick_place import (PlanError, describe_waypoint, execute, offline_kinematics, park_pwm, plan_park_return,
                              step_groups)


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
    parser.add_argument("--no-sag", action="store_true", help="do not fit shoulder and elbow sag")
    parser.add_argument("--no-tilt", action="store_true", help="ignore the measured tag tilt in the fit")
    return parser.parse_args(argv)


def confirm_save(correction):
    """Ask before saving a correction. One with implausible values or a bad park pose needs the
    words SAVE_ANYWAY_TEXT typed out, not just y."""

    warning = save_warning(correction)
    if warning is None:
        return ask_yes("Save the kinematic correction to {}?".format(CORRECTION_PATH))
    print(warning)
    answer = input("Type '{}' to save it to {} regardless, anything else does not save: ".format(
        SAVE_ANYWAY_TEXT, CORRECTION_PATH)).strip().lower()
    return answer == SAVE_ANYWAY_TEXT


def ask_yes(question):
    """True only when the answer is y."""
    answer = input(question + " [y/N] ").strip().lower()
    return answer == "y"


def raw_angles(measurements):
    """Kinematic angles of each measurement's pulses, without any correction."""

    pwm_list = []
    for measurement in measurements:
        pwm_list.append(measurement.pwm)
    return uncorrected_angles(pwm_list)


def raw_error(measurement, camera, placement):
    """Predicted minus measured tag position (mm) and gripper pitch (degrees, or None) of one
    pose with the measured model."""

    problem = FitProblem([measurement], raw_angles([measurement]), camera, placement, False, False)
    zeros = [0.0, 0.0, 0.0, 0.0]
    return problem.pose_errors(zeros)[0], problem.pitch_errors(zeros)[0]


# Step 1: printing plans and results

def print_plan(title, plan):
    """One line per segment. A transit has many short steps, only where it ends is shown."""

    print(title)
    for number, group in enumerate(step_groups(plan.steps), 1):
        if len(group) == 1:
            count = ""
        else:
            count = " ({} steps, ends at)".format(len(group))
        print("  {:2d}.{} {}".format(number, count, describe_waypoint(group[-1])))
    if plan.warnings:
        print("Watch for:")
        for warning in plan.warnings:
            print("  - " + warning)


def pitch_text(error):
    if error is None:
        return "    -"
    return "{:5.1f}".format(error)


def print_errors(labels, columns):
    """Table of per-pose errors. columns is a list of (heading, list of (dx, dy, dz), list of
    pitch errors or None)."""

    header = "  {:<18}".format("pose")
    for heading, errors, pitches in columns:
        header = header + " | {:^29}".format(heading + " dx dy dz dpitch")
    print(header)
    for index, label in enumerate(labels):
        line = "  {:<18}".format(label)
        for heading, errors, pitches in columns:
            dx, dy, dz = errors[index]
            line = line + " | {:7.1f} {:7.1f} {:7.1f} {}".format(dx, dy, dz, pitch_text(pitches[index]))
        print(line)
    for heading, errors, pitches in columns:
        pitch_rms = rms_pitch(pitches)
        if pitch_rms is None:
            pitch_part = ""
        else:
            pitch_part = ", RMS pitch {:.1f} deg".format(pitch_rms)
        print("  {}: RMS across the table {:.1f} mm, RMS height {:.1f} mm{}".format(
            heading, rms_xy(errors), rms_height(errors), pitch_part))


def print_fit(result, labels):
    print()
    print("Fitted values (change from the measured model, plus or minus one standard deviation):")
    for name, value, error in zip(result.names, result.values, result.std_errors):
        if "offset" in name:
            unit = "deg"
        elif "sag" in name:
            unit = "deg per 100 mm of reach"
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
    print("Error per pose, predicted minus measured tag position (mm) and gripper pitch (deg):")
    print_errors(labels, [("before", result.errors_before, result.pitch_errors_before),
                          ("after", result.errors_after, result.pitch_errors_after)])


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
    tilt_total = 0.0
    tilt_count = 0
    for measurement in measurements:
        if measurement.axis_spread_deg is not None:
            tilt_total = tilt_total + measurement.axis_spread_deg
            tilt_count = tilt_count + 1
    if tilt_count > 0:
        print("Tag tilt scatter within a pose: {:.1f} deg.".format(tilt_total / tilt_count))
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
    fit_sag = not arguments.no_sag
    use_tilt = not arguments.no_tilt
    result = fit_correction(used, angles, camera, placement, fit_links, fit_board, fit_sag, use_tilt)

    labels = []
    for measurement in used:
        labels.append(measurement.label)
    print_fit(result, labels)
    print_tag_noise(used)
    return result


def make_correction(result, data_file):
    return KinematicCorrection(result.offsets_deg, result.links_mm, result.board_center_arm_mm,
                               rms_xy(result.errors_before), rms_xy(result.errors_after), str(data_file),
                               result.sag_deg_per_100mm)


def offer_save(correction):
    """Ask before writing the correction, and say what else has to change with it."""

    print()
    if not confirm_save(correction):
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
    measured_model = KinematicCorrection((0.0,) * 5, (geom.UPPER_ARM_MM, geom.FOREARM_MM, geom.TOOL_MM),
                                         placement.center_arm_mm)
    without, without_pitch = errors_with_correction(checks, angles, camera, placement, measured_model)
    with_fit, with_fit_pitch = errors_with_correction(checks, angles, camera, placement, correction)
    labels = []
    for measurement in checks:
        labels.append(measurement.label)
    print()
    print("Check poses, not used in the fit, predicted minus measured (mm, deg):")
    print_errors(labels, [("measured model", without, without_pitch), ("corrected", with_fit, with_fit_pitch)])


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

        from vision.camera import gripper_tag_pose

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
            pose = gripper_tag_pose(self.camera, corners)
            if pose is None:
                continue
            position, direction = pose
            height = self.camera.up_sign * float(position[2][0])
            u, v = tag_center_pixel(corners)
            samples.append((float(position[0][0]), float(position[1][0]), height, u, v,
                            direction[0], direction[1], direction[2]))

        averaged = average_samples(samples)
        if averaged is None or averaged.kept < cal.MIN_SAMPLES_PER_POSE:
            return None
        return PoseMeasurement(label, tuple(pwm), averaged.board_mm, averaged.pixel, averaged.spread_mm,
                               averaged.kept, validation, averaged.axis, averaged.axis_spread_deg)

    def close(self):
        self.source.close()


def measured_grip_height(measurement, planned_pitch):
    """Grip point height estimated from the measured tag: TAG_ABOVE_WRIST_MM plus TOOL_MM further
    along the gripper. Uses the measured tilt, or the planned pitch when there is none."""

    if measurement.tag_axis is not None:
        down = measurement.tag_axis[2]
    else:
        down = math.sin(math.radians(planned_pitch))
    return measurement.tag_board_mm[2] + (cal.TAG_ABOVE_WRIST_MM + geom.TOOL_MM) * down


def return_to_park(arm):
    """Staged transit back to the park pulses, then the firmware park, which disables PWM."""

    plan = plan_park_return(arm.kinematics, arm.joint_pwm())
    print_plan("Back to park:", plan)
    if not ask_yes("Run these {} moves?".format(len(plan.steps))):
        print("The arm holds where it is.")
        return
    for step in plan.steps:
        print(describe_waypoint(step))
    execute(arm, plan)
    arm.park()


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

        errors, pitch_error = raw_error(measurement, meter.camera, placement)
        dx, dy, dz = errors
        print("  tag at board ({:.1f}, {:.1f}) mm, height {:.1f} mm, from {} samples, scatter {:.1f} {:.1f} {:.1f} mm"
              .format(measurement.tag_board_mm[0], measurement.tag_board_mm[1], measurement.tag_board_mm[2],
                      measurement.samples, measurement.spread_mm[0], measurement.spread_mm[1],
                      measurement.spread_mm[2]))
        if pitch_error is None:
            pitch_part = ""
        else:
            measured_pitch = measured_pitch_deg(measurement, placement, raw_angles([measurement])[0][0])
            pitch_part = ", gripper pitch measured {:.1f} deg (planned {:.1f}), model error {:.1f} deg".format(
                measured_pitch, step.pitch_deg, pitch_error)
        print("  measured model error (predicted minus measured): dx {:.1f}  dy {:.1f}  dz {:.1f} mm{}".format(
            dx, dy, dz, pitch_part))

        # A pose much lower than predicted means later, lower poses could come close to the handles
        if dz > cal.STOP_LOW_BY_MM:
            arm.hold()
            if not ask_yes("  The tag is {:.0f} mm lower than predicted. Go on to the next poses?".format(dz)):
                raise CalibrationError("Stopped after {}, which was {:.0f} mm lower than predicted.".format(
                    step.label, dz))

        # The grip point is below the tag along the gripper: use the measured tilt when there is one
        grip_z = measured_grip_height(measurement, step.pitch_deg)
        if grip_z < cal.MIN_MEASURED_GRIP_Z_MM:
            arm.hold()
            if not ask_yes("  The grip point is measured at about {:.0f} mm above the table. Go on?".format(grip_z)):
                raise CalibrationError("Stopped after {}, with the grip point measured at {:.0f} mm.".format(
                    step.label, grip_z))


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
        if ask_yes("Go back to park and disable PWM?"):
            return_to_park(arm)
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
