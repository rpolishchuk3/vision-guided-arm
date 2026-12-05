"""Teach the arm cell positions by hand, then fit the kinematics and the camera's effector to them.

    python scripts/teach_points.py --port /dev/ttyACM0 --camera 0
    python scripts/teach_points.py --fit-only data/teach_points/run-20261205-150000.json

The first calibration step, before scripts/calibrate_kinematics.py. It moves the arm, one small
step per key press, while you support it.

  1. The camera is located from the four board tags while the arm is parked.
  2. The arm is enabled at the park pose (you confirm the pose) and, after you agree, goes to the
     ready pose above the board by a staged transit.
  3. Jog with the keys below in the camera window. It shows the cell dots, the camera's effector
     cross and the jog state. Every step is solved by IK and refused when it leaves the servo
     limits or the table clearance, tilts the gripper more than TEACH_MAX_TILT_DEG, or turns a
     joint by a lot at once. The table check uses the model, which placed the real arm about
     50 mm too low, so watch the real height yourself.
  4. When the grip point (the middle of the jaw pads) is directly above a cell's centre dot,
     measure its height above the table with a ruler and press p. The tag is averaged over
     several frames, then you type the cell and the height in the terminal, for example 1 0 14.
     Every point is saved at once to data/teach_points/.
  5. Teach 6 to 9 cells: the corners 0,0 0,2 2,0 2,2, the centre 1,1, and 1,0 0,1 2,1 1,2 if
     reachable. n moves the arm above the next cell in that order by itself.
  6. q ends the teaching: the S1 to S4 offsets and the shoulder sag are fitted, then the camera's
     effector offset. Errors per point are printed before and after, and with each point left
     out of its own fit. You decide whether to save config/kinematic_correction.json (the same
     file calibrate_kinematics.py writes) and config/effector_calibration.json.
  7. Optionally, back to park by a staged transit, then PWM off.

Keys (the camera window must have the focus):
  w / s   grip point away from / toward the base (arm x)
  a / d   to the arm's left / right (arm y)
  r / f   up / down
  t / g   gripper pitch: tip away from the base / toward it
  1 2 3   step size 10, 5 or 1 mm (5, 2 or 1 degrees of pitch)
  space   hold: stop the arm at once, during any move
  n       go above the next cell to teach, at TEACH_APPROACH_Z_MM (asks first)
  p       teach this point (then answer in the terminal)
  u       forget the last taught point
  q       finish and fit
Ctrl+C in the terminal holds the arm at any time.

--fit-only repeats step 6 offline on a saved data file. --fit-board also fits a shift of the
board, --elbow-sag the elbow sag, --no-tilt ignores the measured tag tilt in the kinematic fit.
"""

import argparse
from datetime import datetime
import math
from pathlib import Path
import sys
import time

import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import calibration_config as cal
from config import motion_config as motion
from config import vision_config
from robot.arm import Arm, ArmError
from robot.jog import (JOG_KEYS, STEP_KEYS, JogRefused, next_cell, plan_approach, plan_jog, plan_ready, step_target,
                       target_from_pwm, target_text)
from robot.kinematic_correction import (CORRECTION_PATH, SAVE_ANYWAY_TEXT, KinematicCorrection, save_kinematic_correction,
                                        save_warning, saved_correction_or_none)
from robot.kinematic_fit import current_board_placement, rms_height, rms_pitch, rms_xy, uncorrected_angles
from robot.kinematics import LINKS, forward_kinematics
from robot.pick_place import PlanError, describe_waypoint, plan_park_return, step_groups
from robot.teach_fit import (TeachPoint, average_tag_poses, cell_label, effector_errors, fit_effector,
                             fit_teach_points, load_teach_run, rms_3d, save_teach_run, true_arm_point,
                             true_board_point)
from vision.camera import (EFFECTOR_CALIBRATION_PATH, default_effector_calibration, effector_point_board,
                           load_effector_calibration, save_effector_calibration)


REPOSITORY = Path(__file__).resolve().parents[1]

# Key codes from cv2.waitKey for the keys that are not letters
SPACE_KEY = 32
ENTER_KEYS = (10, 13)

# Milliseconds cv2.waitKey waits for a key per frame
FRAME_WAIT_MS = 15


class TeachError(RuntimeError):
    """Teaching cannot go on. The arm has been told to hold."""


def parse_arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fit-only", metavar="DATAFILE", help="fit a saved taught points file, move nothing")
    parser.add_argument("--port", default="/dev/ttyACM0", help="ESP32 serial port (default: %(default)s)")
    parser.add_argument("--camera", type=int, default=vision_config.CAMERA_INDEX,
                        help="OpenCV camera index (default: %(default)s)")
    parser.add_argument("--fit-board", action="store_true", help="also fit a shift of BOARD_CENTER_ARM_MM")
    parser.add_argument("--elbow-sag", action="store_true", help="also fit the elbow sag")
    parser.add_argument("--no-tilt", action="store_true", help="ignore the measured tag tilt in the kinematic fit")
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


# Step 1: printing the fits

def print_point_errors(title, labels, columns):
    """Table of per-point errors. columns is a list of (heading, list of (dx, dy, dz))."""

    print(title)
    header = "  {:<10}".format("point")
    for heading, errors in columns:
        header = header + " | {:^25}".format(heading + " dx dy dz")
    print(header)
    for index, label in enumerate(labels):
        line = "  {:<10}".format(label)
        for heading, errors in columns:
            if index < len(errors):
                dx, dy, dz = errors[index]
                line = line + " | {:7.1f} {:7.1f} {:7.1f}  ".format(dx, dy, dz)
            else:
                line = line + " | {:^25}".format("-")
        print(line)
    for heading, errors in columns:
        if len(errors) == 0:
            continue
        print("  {}: RMS {:.1f} mm (across the table {:.1f}, height {:.1f})".format(
            heading, rms_3d(errors), rms_xy(errors), rms_height(errors)))


def print_kinematic_fit(result, points):
    labels = []
    for point in points:
        labels.append(cell_label(point.cell))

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
    print("  board centre in the arm frame: ({:.1f}, {:.1f}) mm".format(
        result.board_center_arm_mm[0], result.board_center_arm_mm[1]))
    for first, second, correlation in result.correlated:
        print("  The points barely separate {} and {} (correlation {:+.2f}). Together they fit, each alone is "
              "uncertain.".format(first, second, correlation))

    print()
    columns = [("before", result.errors_before), ("after", result.errors_after)]
    if len(result.held_out) > 0:
        columns.append(("held out", result.held_out))
    print_point_errors("Grip point, model minus true (mm). Held out: fitted without that point.", labels, columns)
    before = rms_pitch(result.pitch_before)
    after = rms_pitch(result.pitch_after)
    if before is not None:
        print("  Gripper pitch, model minus tag tilt: RMS {:.1f} deg before, {:.1f} deg after.".format(before, after))


def print_effector_fit(points, up_sign, fit, name):
    print()
    offset = fit.calibration.offset_mm
    print("Camera effector, {}: offset in the tag's axes ({:.1f}, {:.1f}, {:.1f}) mm".format(
        name, offset[0], offset[1], offset[2]))
    before = effector_errors(points, up_sign, default_effector_calibration())
    print_point_errors("Camera estimate minus true point (mm):", fit.labels,
                       [("default", before), ("fitted", fit.errors), ("held out", fit.held_out)])


# Step 2: fitting and saving

def fit_all(points, placement, up_sign, data_file, arguments):
    """Fit and print both, then offer to save each. Returns nothing."""

    pwm_list = []
    for point in points:
        pwm_list.append(point.pwm)
    raw = uncorrected_angles(pwm_list)

    result = fit_teach_points(points, raw, placement, up_sign, arguments.fit_board, arguments.elbow_sag,
                              not arguments.no_tilt)
    print_kinematic_fit(result, points)
    correction = KinematicCorrection(result.offsets_deg, LINKS, result.board_center_arm_mm,
                                     rms_3d(result.errors_before), rms_3d(result.errors_after), str(data_file),
                                     result.sag_deg_per_100mm)
    offer_correction(correction)

    following = fit_effector(points, up_sign, True)
    level = fit_effector(points, up_sign, False)
    if following is None:
        print()
        print("The tag was seen at fewer than {} points, so the camera effector is not fitted.".format(
            cal.TEACH_MIN_POINTS))
        return
    print_effector_fit(points, up_sign, following, "following the tag's tilt")
    print_effector_fit(points, up_sign, level, "straight below the tag, turning with its heading")

    # The held-out error says which one predicts a new point better
    chosen = following
    if rms_3d(level.held_out) < rms_3d(following.held_out):
        chosen = level
    if chosen.calibration.follow_tilt:
        description = "following the tag's tilt"
    else:
        description = "straight below the tag"
    print()
    if ask_yes("Save the camera effector {} (held out RMS {:.1f} mm) to {}?".format(
            description, rms_3d(chosen.held_out), EFFECTOR_CALIBRATION_PATH)):
        default = effector_errors(points, up_sign, default_effector_calibration())
        save_effector_calibration(chosen.calibration, rms_3d(default), rms_3d(chosen.errors), data_file)
        print("Saved. vision/viewer.py uses it from now on.")
    else:
        print("Not saved.")


def offer_correction(correction):
    """Ask before writing the correction, and say what else has to change with it."""

    print()
    if CORRECTION_PATH.exists():
        print("{} exists and would be replaced. This fit starts from the measured model, not from it.".format(
            CORRECTION_PATH))
    if not confirm_save(correction):
        print("Not saved.")
        return
    save_kinematic_correction(correction)
    print("Saved. The demo, robot/arm.py and the Cartesian GUI now use it. Check it with "
          "scripts/pick_place_demo.py --hover-only before anything else.")
    current = vision_config.BOARD_CENTER_ARM_MM
    center = correction.board_center_arm_mm
    if abs(center[0] - current[0]) > 0.05 or abs(center[1] - current[1]) > 0.05:
        print("Now set BOARD_CENTER_ARM_MM = ({:.1f}, {:.1f}) in config/vision_config.py. The correction only "
              "holds with that board placement, and the demo warns until it matches.".format(center[0], center[1]))
    print("DESCENT_SAFETY_OFFSET_MM in config/motion_config.py is still {:.0f} mm. Lower it step by step while "
          "--hover-only runs land where planned.".format(motion.DESCENT_SAFETY_OFFSET_MM))


# Step 3: the camera window and moves

class TeachSession:
    """Camera window, board tracking, arm moves that can be held with the space key, and the
    taught points."""

    def __init__(self, camera_index):
        # Imported here so --fit-only works without a camera or a display
        import cv2
        from vision import board as board_geometry
        from vision import viewer
        from vision.tracker import BoardTracker

        self.cv2 = cv2
        self.board_geometry = board_geometry
        self.viewer = viewer
        self.window = "Teach points"
        self.source = viewer.FrameSource(camera_index, None)
        self.effector_calibration = load_effector_calibration()
        if self.effector_calibration is None:
            self.effector_calibration = default_effector_calibration()
        self.tracker = BoardTracker(board_geometry.load_layout(), self.effector_calibration)
        self.camera = None
        self.start_center_pixel = None
        self.arm = None
        self.target = None
        self.level = 0
        self.message = ""
        self.points = []

    # Showing the camera

    def refresh(self, lines=None):
        """Read and show one frame with the grid, the effector cross and the jog state. Returns
        the key pressed (lower case letter or code), or None."""

        frame = self.source.read()
        tags = self.tracker.update(frame)
        image = frame.copy()
        self.viewer.draw_tags(image, tags)
        if self.tracker.homography is not None:
            self.viewer.draw_grid(image, self.tracker.homography)
        effector_line = self.viewer.draw_effector(image, self.tracker)
        if lines is None:
            lines = self.jog_lines()
        self.viewer.draw_text(image, [self.tracker.status, effector_line] + lines)
        self.viewer.show(self.window, image, self.viewer.display_scale(frame))

        code = self.cv2.waitKey(FRAME_WAIT_MS)
        if code < 0:
            return None
        code = code & 0xFF
        if code == SPACE_KEY or code in ENTER_KEYS:
            return code
        return chr(code).lower()

    def idle_poll(self):
        """Read the serial replies while no move runs, so the link keeps up. During a move,
        move_finished() reads them instead, because it needs the reply that ends the move."""
        if self.arm is not None:
            self.arm.poll()

    def jog_lines(self):
        taught = []
        for point in self.points:
            taught.append("{},{}".format(point.cell[0], point.cell[1]))
        if len(taught) == 0:
            taught_text = "none"
        else:
            taught_text = " ".join(taught)
        target = "no target"
        if self.target is not None:
            target = target_text(self.target)
        step = "step {:.0f} mm / {:.0f} deg".format(cal.TEACH_STEPS_MM[self.level], cal.TEACH_PITCH_STEPS_DEG[self.level])
        return ["Model: " + target + " | " + step,
                "Taught: " + taught_text,
                self.message,
                "wasd rf: move | tg: pitch | 123: step | space: hold | n: next cell | p: teach | u: undo | q: fit"]

    def locate_camera(self):
        """Find the camera from all four board tags. Run it with the arm out of the way."""

        for frame_number in range(cal.MAX_FRAMES_PER_POSE):
            self.refresh(["Locating the camera from the four board tags"])
            board_tags = self.tracker.board_tags
            if board_tags is not None and len(board_tags) == 4 and self.tracker.camera() is not None:
                self.camera = self.tracker.camera()
                break
        if self.camera is None:
            raise TeachError("The camera does not see all four board tags ({}). Check with "
                             "python vision/viewer.py.".format(self.tracker.status))
        center = self.board_geometry.GRID_MM / 2
        self.start_center_pixel = self.board_geometry.board_to_pixel(self.tracker.homography, center, center)
        print("Camera located {:.0f} mm above the board.".format(abs(float(self.camera.position[2][0]))))

    def board_moved(self):
        """True when the board or the camera moved since the start, which spoils the camera model."""

        if self.tracker.homography is None:
            return False
        center = self.board_geometry.GRID_MM / 2
        u, v = self.board_geometry.board_to_pixel(self.tracker.homography, center, center)
        du = u - self.start_center_pixel[0]
        dv = v - self.start_center_pixel[1]
        return math.sqrt(du**2 + dv**2) > vision_config.BOARD_MOVED_PX

    # Moving

    def run_moves(self, pwm_list):
        """Move through pulses one synchronized move at a time, showing the camera. The space key
        holds the arm and raises ArmError."""

        for pwm in pwm_list:
            if not self.arm.start_move(pwm):
                continue
            started = time.monotonic()
            while True:
                key = self.refresh()
                if key == SPACE_KEY:
                    self.arm.hold()
                    # Read the hold reply, which updates the pulses to where the arm stopped
                    self.arm.wait(cal.TEACH_HOLD_WAIT_S)
                    raise ArmError("Held with the space key.")
                if self.arm.move_finished(pwm):
                    break
                if time.monotonic() - started > motion.MOVE_TIMEOUT_S:
                    self.arm.hold()
                    raise ArmError("Timed out waiting for the move.")

    def run_plan(self, title, plan):
        """Show a plan, ask once, then run it in the window. Returns True when it ran."""

        print_plan(title, plan)
        if not ask_yes("Run these {} moves? Space in the window holds the arm.".format(len(plan.steps))):
            return False
        pwm_list = []
        for step in plan.steps:
            pwm_list.append(step.pwm)
        self.run_moves(pwm_list)
        return True

    def sync_target(self):
        """Jog target from where the model puts the arm now."""
        self.target = target_from_pwm(self.arm.kinematics, self.arm.joint_pwm())

    def jog(self, key):
        """One jog step. A refused step changes nothing."""

        target = step_target(self.target, key, self.level)
        start = self.arm.joint_pwm()
        try:
            solution = plan_jog(self.arm.kinematics, start, target)
        except JogRefused as exc:
            self.message = "Refused: " + str(exc)
            print(self.message)
            return
        self.message = ""
        self.run_moves([solution.pwm])
        self.target = target

    def approach_next(self):
        taught = set()
        for point in self.points:
            taught.add(tuple(point.cell))
        cell = next_cell(taught)
        if cell is None:
            self.message = "Every suggested cell is taught."
            return
        plan = plan_approach(self.arm.kinematics, self.arm.joint_pwm(), cell)
        if self.run_plan("Above cell {},{} (model height {:.0f} mm, about 50 mm lower in reality until "
                         "calibrated):".format(cell[0], cell[1], cal.TEACH_APPROACH_Z_MM), plan):
            self.sync_target()
            self.message = "Above cell {},{}. Jog down onto its centre dot.".format(cell[0], cell[1])

    # Teaching

    def measure_tag(self):
        """Average the wrist tag over several frames. Returns (TagPose or None, effector estimate
        (board x, board y, height) or None)."""

        from robot.kinematic_fit import tag_center_pixel
        from vision.camera import tag_pose_board

        # Cameras buffer a few frames, so throw away the ones taken while the arm was moving
        for frame_number in range(cal.FLUSH_FRAMES):
            self.refresh(["Measuring tag 4, keep still"])
            self.idle_poll()

        samples = []
        frames = 0
        while len(samples) < cal.TEACH_TAG_SAMPLES and frames < cal.TEACH_TAG_MAX_FRAMES:
            frames = frames + 1
            self.refresh(["Measuring tag 4, keep still ({} frames)".format(len(samples))])
            self.idle_poll()
            corners = self.tracker.gripper_tag
            if corners is None:
                continue
            pose = tag_pose_board(self.camera, corners)
            if pose is None:
                continue
            samples.append((pose[0], pose[1], tag_center_pixel(corners)))
        if self.board_moved():
            print("The board or the camera moved since the start. The camera numbers of this point are not "
                  "trustworthy. Restart to locate the camera again.")

        tag = average_tag_poses(samples)
        if tag is None or tag.samples < cal.MIN_SAMPLES_PER_POSE:
            return None, None

        center = np.array([[tag.center_mm[0]], [tag.center_mm[1]], [tag.center_mm[2]]])
        point = effector_point_board(self.camera.up_sign, center, np.array(tag.rotation), self.effector_calibration)
        estimate = (float(point[0][0]), float(point[1][0]), self.camera.up_sign * float(point[2][0]))
        return tag, estimate

    def ask_cell_and_height(self, guess):
        """Ask for 'row col height'. Returns ((row, col), height) or None to cancel."""

        while True:
            text = input("Cell and measured height in mm, for example '{} {} 14' (Enter cancels): ".format(
                guess[0], guess[1])).strip()
            if text == "":
                return None
            parts = text.replace(",", " ").split()
            if len(parts) != 3:
                print("Type three numbers: row, column and height.")
                continue
            try:
                row = int(parts[0])
                col = int(parts[1])
                height = float(parts[2])
            except ValueError:
                print("Row and column are whole numbers 0 to 2, the height a number of mm.")
                continue
            if row < 0 or row > 2 or col < 0 or col > 2:
                print("Row and column go from 0 to 2.")
                continue
            low, high = cal.TEACH_HEIGHT_RANGE_MM
            if height < low or height > high:
                print("{:.1f} mm is outside {:.0f} to {:.0f} mm. Measure again.".format(height, low, high))
                continue
            return (row, col), height

    def model_cell(self, pwm):
        """Cell under the model's grip point, as a guess for the prompt."""

        tcp = self.arm.kinematics.forward_pwm(pwm).tcp
        board_x, board_y = self.board_geometry.arm_to_board(tcp[0], tcp[1])
        cell = self.board_geometry.cell_at_board(board_x, board_y)
        if cell is None:
            return (1, 1)
        return cell

    def teach(self, placement, data_file, created):
        """Measure the tag, ask for the cell and height, save the point."""

        pwm = self.arm.joint_pwm()
        tag, estimate = self.measure_tag()
        if tag is None:
            print("Tag 4 was not seen in enough frames. The point still fits the kinematics, not the camera.")
        else:
            print("Tag 4: {} of {} frames kept, scatter {:.2f} mm and {:.1f} deg.".format(
                tag.samples, tag.total, tag.spread_mm, tag.tilt_spread_deg))

        answer = self.ask_cell_and_height(self.model_cell(pwm))
        if answer is None:
            print("Not taught.")
            return
        cell, height = answer
        for index, point in enumerate(self.points):
            if tuple(point.cell) == cell:
                if not ask_yes("Cell {},{} is already taught. Replace it?".format(cell[0], cell[1])):
                    print("Not taught.")
                    return
                self.points.pop(index)
                break

        point = TeachPoint(cell, height, pwm, true_board_point(cell[0], cell[1], height), tag, estimate)
        self.points.append(point)
        save_teach_run(data_file, created, placement, self.camera.up_sign, self.camera, self.effector_calibration,
                       self.points)
        report_point(point, placement, self.arm.kinematics)
        self.message = "Taught {} at {:.1f} mm.".format(cell_label(cell), height)

    def close(self):
        self.source.close()
        self.cv2.destroyAllWindows()


def report_point(point, placement, kinematics):
    """Where the models put the grip point compared with the true point, right after teaching."""

    true = true_arm_point(placement, point)
    raw = forward_kinematics(uncorrected_angles([point.pwm])[0]).tcp
    used = kinematics.forward_pwm(point.pwm).tcp
    print("{} taught. True grip point in the arm frame ({:.1f}, {:.1f}, {:.1f}) mm.".format(
        cell_label(point.cell), true[0], true[1], true[2]))
    print("  measured model puts it {:+.1f} {:+.1f} {:+.1f} mm off".format(
        raw[0] - true[0], raw[1] - true[1], raw[2] - true[2]))
    if used != raw:
        print("  model in use (with the saved correction) {:+.1f} {:+.1f} {:+.1f} mm off".format(
            used[0] - true[0], used[1] - true[1], used[2] - true[2]))
    if point.camera_effector_mm is not None:
        estimate = point.camera_effector_mm
        print("  camera effector estimate {:+.1f} {:+.1f} {:+.1f} mm off (board x, board y, height)".format(
            estimate[0] - point.true_board_mm[0], estimate[1] - point.true_board_mm[1],
            estimate[2] - point.true_board_mm[2]))


# Step 4: the live run

def jog_loop(session, placement, data_file, created):
    """Keys until q. Returns when the person finishes."""

    session.sync_target()
    print("Jog in the camera window. Keys: see the help at the top of scripts/teach_points.py.")
    while True:
        key = session.refresh()
        session.idle_poll()
        if key is None:
            continue
        try:
            if key in JOG_KEYS:
                session.jog(key)
            elif key in STEP_KEYS:
                session.level = STEP_KEYS[key]
            elif key == "n":
                session.approach_next()
            elif key == "p" or key in ENTER_KEYS:
                session.teach(placement, data_file, created)
            elif key == "u":
                if session.points:
                    removed = session.points.pop()
                    save_teach_run(data_file, created, placement, session.camera.up_sign, session.camera,
                                   session.effector_calibration, session.points)
                    session.message = "Forgot {}.".format(cell_label(removed.cell))
            elif key == "q":
                return
        except (ArmError, PlanError) as exc:
            if str(exc).startswith("Disconnected"):
                raise
            session.message = "Stopped: " + str(exc)
            print(session.message)
            session.sync_target()


def run_live(arguments):
    placement = current_board_placement()
    created = datetime.now().strftime("%Y%m%d-%H%M%S")
    data_file = REPOSITORY / cal.TEACH_DATA_FOLDER / "run-{}.json".format(created)

    # Step 1: camera first, so a camera problem stops the run before the arm is enabled
    session = TeachSession(arguments.camera)
    arm = None
    try:
        print("Keep the arm parked, away from the board tags.")
        session.locate_camera()

        # Step 2: connect, confirm the park pose, go to the ready pose
        print("Support the arm and clear its path before continuing.")
        correction = saved_correction_or_none()
        if correction is not None:
            print("Jogging with the saved kinematic correction. The fit itself starts from the measured model.")
        arm = Arm()
        arm.connect(arguments.port, correction)
        arm.enable_at_park()
        session.arm = arm
        if not session.run_plan("To the ready pose:", plan_ready(arm.kinematics, arm.joint_pwm())):
            print("Jogging from the park pose.")

        # Step 3: teach
        print("Taught points are saved to {}.".format(data_file))
        jog_loop(session, placement, data_file, created)

        # Step 4: fit
        if len(session.points) >= cal.TEACH_MIN_POINTS:
            fit_all(session.points, placement, session.camera.up_sign, data_file, arguments)
        else:
            print("{} points taught, at least {} are needed to fit.".format(len(session.points), cal.TEACH_MIN_POINTS))

        # Step 5: park
        print()
        if ask_yes("Go back to park and disable PWM?"):
            if session.run_plan("Back to park:", plan_park_return(arm.kinematics, arm.joint_pwm())):
                arm.park()
        return 0
    except (PlanError, TeachError, ArmError) as exc:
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
        if session.points:
            print("Taught points are in {}. Fit them again with --fit-only.".format(data_file))
        if arm is not None:
            # Disconnecting sends hold, so PWM stays on at the last commanded pose
            arm.disconnect()
        session.close()


def run_fit_only(arguments):
    placement, up_sign, camera, points, data = load_teach_run(arguments.fit_only)
    print("{} taught points from {}.".format(len(points), arguments.fit_only))
    if len(points) < cal.TEACH_MIN_POINTS:
        print("At least {} are needed to fit.".format(cal.TEACH_MIN_POINTS))
        return 1
    fit_all(points, placement, up_sign, arguments.fit_only, arguments)
    return 0


def main(argv=None):
    arguments = parse_arguments(argv)
    if arguments.fit_only is not None:
        return run_fit_only(arguments)
    return run_live(arguments)


if __name__ == "__main__":
    sys.exit(main())
