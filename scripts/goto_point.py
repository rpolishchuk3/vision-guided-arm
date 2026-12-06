"""Move the grip point to a cell or a point, and correct it with the overhead camera.

    python scripts/goto_point.py                       interactive, port /dev/ttyACM0
    python scripts/goto_point.py --train               visit every cell at 60 and 90 mm, save the table
    python scripts/goto_point.py --no-table            ignore config/goto_correction.json
    python scripts/goto_point.py --simulate            the same, with a simulated arm and camera

Targets, typed in the terminal:
    r c         centre of cell (row, col) as in vision/board.py, at the current height
    x y z       a point in the arm frame (x forward, y left, z up from the table), mm
    h 40        grip point height above the board for cell and click targets (default 60)
    park        staged return to the park pose, the wrist roll unchanged
    q           quit (the arm holds where it is)
Clicking a point on the board in the camera window works as a target too.

Every move is asked for once in the terminal. Space in the camera window, or Ctrl+C, holds
the arm. The wrist roll (S5) is never commanded: every waypoint keeps its current pulse.

After the open-loop move the overhead camera measures the grip point from tag 4 (the averaged
tag centre plus a fixed offset fitted from data/teach_points/), and the arm is moved by half the
error until it is within 5 mm or after 6 corrections. Converged moves are logged in
data/goto_points/.
"""

import argparse
from datetime import datetime
from pathlib import Path
import select
import signal
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from config import goto_config as cfg
from config import vision_config
from robot.goto import (GotoError, LatestClick, click_on_paper, load_table, load_tag_offset, plan_park_pulses,
                        save_table, tag_center_arm, median_point, train_targets, CorrectionTable)
from robot.goto_session import GotoSession, HoldRequested
from robot.pick_place import PlanError
from vision import board as board_geometry
from vision import cameras
from vision.board import cell_center_arm
from vision.camera import estimate_camera, project_board_point, tag_pose_board
from vision.markers import BOARD_TAG_IDS, board_tags_only, create_detector, detect_tags


ROOT = Path(__file__).resolve().parents[1]
TABLE_PATH = ROOT / "config" / cfg.TABLE_FILE
PARTIAL_TABLE_PATH = ROOT / "config" / (Path(cfg.TABLE_FILE).stem + ".partial.json")

# Window drawing colours (blue, green, red)
GREEN = (0, 255, 0)
RED = (0, 0, 255)
YELLOW = (0, 255, 255)
CYAN = (255, 255, 0)
MAGENTA = (255, 0, 255)
GREY = (160, 160, 160)


def parse_arguments(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", default="/dev/ttyACM0", help="ESP32 serial port (default: %(default)s)")
    parser.add_argument("--camera", type=int, default=None,
                        help="FireWire index of the overhead camera (default: search for the one that sees the board)")
    parser.add_argument("--train", action="store_true",
                        help="visit every cell centre at {} mm and save {}".format(
                            " and ".join("{:.0f}".format(height) for height in cfg.TRAIN_HEIGHTS_MM), cfg.TABLE_FILE))
    parser.add_argument("--no-table", action="store_true", help="ignore the saved correction table")
    parser.add_argument("--simulate", action="store_true",
                        help="simulated arm and camera, no ESP32 and no camera (for trying the program offline)")
    return parser.parse_args(argv)


# Step 1: the overhead camera, with the board pose locked

class CameraEye:
    """The overhead camera with the board pose locked from all four tags. Measures tag 4, draws
    the target, the measured grip point and the error, and reads clicks and Space."""

    def __init__(self, camera_index, tag_offset):
        self.tag_offset = tag_offset
        self.detector = create_detector()
        self.capture, self.index, self.resolution = cameras.open_overhead(camera_index, detector=self.detector)
        self.window = "Go to point (overhead camera {})".format(self.index)
        self.frame = None
        self.hold_flag = False
        self.clicks = LatestClick()
        self.click_marks = []       # recent ClickPoints, drawn on the image
        self.target = None
        self.measured = None
        self.command = None

        # Step 1a: lock the board pose from a frame that shows all four board tags
        layout = board_geometry.load_layout()
        self.camera = None
        for attempt in range(vision_config.OVERHEAD_PROBE_FRAMES * 4):
            frame = self.read()
            tags = board_tags_only(detect_tags(self.detector, frame))
            if len(tags) < len(BOARD_TAG_IDS):
                continue
            result = board_geometry.compute_homography(tags, layout)
            if result is None or result[1] > vision_config.MAX_REPROJECTION_PX:
                continue
            self.camera = estimate_camera(tags, layout, frame.shape[1], frame.shape[0])
            if self.camera is not None:
                print("Board pose locked from tags 0 to 3 (fit error {:.1f} px).".format(result[1]))
                break
        if self.camera is None:
            self.close()
            raise cameras.CameraError("Could not lock the board pose: tags 0 to 3 were not all seen with a good fit. "
                                      "The arm is not moved without it. Check the board with "
                                      "python -m vision.viewer.")

        cv2.namedWindow(self.window)
        cv2.setMouseCallback(self.window, self.on_mouse)

    def read(self):
        return cameras.read_frame(self.capture)

    def board_to_arm(self, x, y):
        return board_geometry.board_to_arm(x, y)

    def arm_to_pixel(self, point):
        board_x, board_y = board_geometry.arm_to_board(point[0], point[1])
        u, v = project_board_point(self.camera, board_x, board_y, point[2] - cfg.BOARD_SURFACE_Z_MM)
        return int(round(u)), int(round(v))

    def on_mouse(self, event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        # The clicked pixel is a point on the paper (z = 0). The target height goes above it later.
        click = click_on_paper(self.camera, x, y)
        print("\n" + click.describe())
        self.clicks.put(click)
        self.click_marks.append(click)
        # Only the last few clicks are drawn
        if len(self.click_marks) > cfg.CLICK_MARKS_SHOWN:
            self.click_marks.pop(0)

    def discard_clicks(self):
        """Forget clicks made before now, for example during a move or a question."""
        self.clicks.discard()

    def take_click(self):
        """The newest click since discard_clicks as a ClickPoint, or None."""
        return self.clicks.take()

    def tag_center(self, frame):
        """Tag 4 centre in the arm frame in one frame, or None."""
        tags = detect_tags(self.detector, frame)
        corners = tags.get(vision_config.GRIPPER_TAG_ID)
        if corners is None:
            return None
        pose = tag_pose_board(self.camera, corners)
        if pose is None:
            return None
        return tag_center_arm(self.camera.up_sign, pose[0], self.board_to_arm)

    def draw(self, frame):
        image = frame.copy()
        # Clicked points on the paper, the newest brightest, labelled with their cell
        for number, click in enumerate(self.click_marks):
            pixel = (int(round(click.pixel[0])), int(round(click.pixel[1])))
            if number == len(self.click_marks) - 1:
                color = MAGENTA
            else:
                color = GREY
            cv2.circle(image, pixel, 6, color, 2)
            if click.cell is not None:
                text = "{},{}".format(click.cell[0], click.cell[1])
            else:
                text = "off grid"
            cv2.putText(image, text, (pixel[0] + 8, pixel[1] + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        if self.target is not None:
            # The target's point on the paper, joined to the target cross drawn at its height, which
            # appears shifted because the camera looks obliquely
            paper = self.arm_to_pixel((self.target[0], self.target[1], cfg.BOARD_SURFACE_Z_MM))
            raised = self.arm_to_pixel(self.target)
            cv2.drawMarker(image, paper, GREEN, cv2.MARKER_TILTED_CROSS, 12, 1)
            cv2.line(image, paper, raised, GREEN, 1)
            u, v = self.arm_to_pixel(self.target)
            cv2.drawMarker(image, (u, v), GREEN, cv2.MARKER_CROSS, 30, 2)
            cv2.putText(image, "target", (u + 10, v - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, GREEN, 2)
        if self.measured is not None:
            u, v = self.arm_to_pixel(self.measured)
            cv2.circle(image, (u, v), 8, RED, 2)
            if self.target is not None:
                target_pixel = self.arm_to_pixel(self.target)
                cv2.arrowedLine(image, (u, v), target_pixel, YELLOW, 2, tipLength=0.2)
        lines = ["Space holds the arm. Click a board point to target it."]
        if self.target is not None and self.measured is not None:
            dx = self.target[0] - self.measured[0]
            dy = self.target[1] - self.measured[1]
            dz = self.target[2] - self.measured[2]
            lines.append("error x {:+.1f} y {:+.1f} z {:+.1f} mm".format(dx, dy, dz))
        for number, line in enumerate(lines):
            cv2.putText(image, line, (10, 25 + 25 * number), cv2.FONT_HERSHEY_SIMPLEX, 0.6, CYAN, 2)
        return image

    def pump(self):
        """Show the latest frame with the drawing and read the window's keys."""
        self.frame = self.read()
        cv2.imshow(self.window, self.draw(self.frame))
        key = cv2.waitKey(1) & 0xFF
        if key == ord(" "):
            self.hold_flag = True

    def hold_requested(self):
        held = self.hold_flag
        self.hold_flag = False
        return held

    def show(self, target, measured, command):
        self.target = target
        self.measured = measured
        self.command = command

    def measure_tag(self, frames, max_frames):
        points = []
        for attempt in range(max_frames):
            self.pump()
            point = self.tag_center(self.frame)
            if point is not None:
                points.append(point)
            if len(points) >= frames:
                break
        if len(points) < frames:
            return None
        middle, spread = median_point(points)
        return middle, spread, len(points)

    def close(self):
        cameras.release(self.capture)
        cv2.destroyAllWindows()


# Step 2: terminal input that keeps the camera window alive

class Terminal:
    """Reads terminal lines without blocking the camera window. A click in the window can stand
    in for a typed target while waiting for one."""

    def __init__(self, eye, arm):
        self.eye = eye
        self.arm = arm

    def wait_line(self, prompt, accept_click=False):
        """A typed line, or ("click", (x, y)) when accept_click and the board was clicked."""

        print(prompt, end="", flush=True)
        if accept_click:
            # Clicks made while the arm moved or a question waited are not targets
            self.eye.discard_clicks()
        while True:
            self.eye.pump()
            if self.eye.hold_requested():
                self.arm.hold()
                print("\n(Space: the arm holds.) " + prompt, end="", flush=True)
            if accept_click:
                click = self.eye.take_click()
                if click is not None:
                    return ("click", click)
            # select with no timeout only says whether a typed line is waiting
            readable = select.select([sys.stdin], [], [], 0.0)[0]
            if readable:
                line = sys.stdin.readline()
                if line == "":
                    raise EOFError()
                return line.rstrip("\n")

    def ask(self, prompt):
        return self.wait_line(prompt)


class SimTerminal:
    """Plain input() for --simulate, where there is no window."""

    def wait_line(self, prompt, accept_click=False):
        return input(prompt)

    def ask(self, prompt):
        return input(prompt)


# Step 3: targets

def parse_target(text, height):
    """(label, arm point) from "r c" or "x y z", or a message saying what is wrong."""

    parts = text.split()
    if len(parts) == 2:
        try:
            row = int(parts[0])
            col = int(parts[1])
        except ValueError:
            return None, "Type a cell as two whole numbers, for example 0 0."
        if row < 0 or row > 2 or col < 0 or col > 2:
            return None, "Rows and columns go from 0 to 2."
        x, y = cell_center_arm(row, col)
        return ("cell {} {} at {:.0f} mm".format(row, col, height), (x, y, cfg.BOARD_SURFACE_Z_MM + height)), None
    if len(parts) == 3:
        try:
            point = (float(parts[0]), float(parts[1]), float(parts[2]))
        except ValueError:
            return None, "Type a point as three numbers in mm: x y z."
        return ("point ({:.0f}, {:.0f}, {:.0f})".format(*point), point), None
    return None, "Type r c, x y z, h HEIGHT, park or q."


def parse_height(text):
    parts = text.split()
    try:
        height = float(parts[1])
    except (IndexError, ValueError):
        return None, "Type the height in mm, for example h 40."
    if height < cfg.MIN_HEIGHT_MM or height > cfg.MAX_HEIGHT_MM:
        return None, "The height must be between {:.0f} and {:.0f} mm.".format(cfg.MIN_HEIGHT_MM, cfg.MAX_HEIGHT_MM)
    return height, None


# Step 4: running

def return_to_park(session):
    """Staged return to above the park pose with the wrist roll unchanged. PWM stays on."""

    arm = session.arm
    pulses = plan_park_pulses(arm.kinematics, arm.joint_pwm())
    if not session.confirm("Return to the park pose ({} steps, wrist roll unchanged).".format(len(pulses))):
        return
    for step_pwm in pulses:
        session.wait_move(step_pwm)
    print("At the park pose. PWM stays on: use the robot GUI's Park & Disable to power down.")


def interactive(session, terminal, eye_has_clicks):
    height = cfg.DEFAULT_HEIGHT_MM
    print("Targets: r c | x y z | h HEIGHT | park | q. Height above the board: {:.0f} mm.".format(height))
    while True:
        line = terminal.wait_line("Target: ", accept_click=eye_has_clicks)
        if isinstance(line, tuple):
            click = line[1]
            x, y = click.arm_mm
            if click.cell is None:
                label = "click ({:.0f}, {:.0f})".format(x, y)
            else:
                label = "click ({:.0f}, {:.0f}) in cell {},{}".format(x, y, click.cell[0], click.cell[1])
            # The clicked point is on the paper. The target is the height above it.
            target = (x, y, cfg.BOARD_SURFACE_Z_MM + height)
            print("Target {}: ({:.1f}, {:.1f}, {:.1f}) mm.".format(label, target[0], target[1], target[2]))
        else:
            text = line.strip().lower()
            if text == "":
                continue
            if text in ("q", "quit", "exit"):
                return
            if text == "park":
                try:
                    return_to_park(session)
                except (PlanError, GotoError) as exc:
                    print("Cannot plan: " + str(exc))
                continue
            if text.startswith("h"):
                new_height, problem = parse_height(text)
                if problem is not None:
                    print(problem)
                else:
                    height = new_height
                    print("Height above the board: {:.0f} mm.".format(height))
                continue
            parsed, problem = parse_target(text, height)
            if problem is not None:
                print(problem)
                continue
            label, target = parsed
            print("Target {}: ({:.1f}, {:.1f}, {:.1f}) mm.".format(label, target[0], target[1], target[2]))
        try:
            session.go(target, label, use_table=session.table is not None)
        except GotoError as exc:
            print("Cannot go there: " + str(exc))
        except HoldRequested as exc:
            print(str(exc))


def train(session, use_table):
    targets = train_targets()
    print("Training: {} targets, the cell centres at {} mm.".format(
        len(targets), " and ".join("{:.0f}".format(height) for height in cfg.TRAIN_HEIGHTS_MM)))
    entries = []
    complete = False
    try:
        entries, complete = session.train(targets, use_table)
    except (GotoError, HoldRequested) as exc:
        print("Training stopped: " + str(exc))
    finally:
        created = datetime.now().isoformat(timespec="seconds")
        if entries and complete:
            save_table(TABLE_PATH, entries, created, session.tag_offset, True)
            print("Saved the correction table with {} entries to {}.".format(len(entries), TABLE_PATH))
        elif entries:
            save_table(PARTIAL_TABLE_PATH, entries, created, session.tag_offset, False)
            print("Not every target converged. Saved the {} converged entries to {}. Rename it to {} to use "
                  "it.".format(len(entries), PARTIAL_TABLE_PATH, TABLE_PATH.name))


def make_log_file():
    folder = ROOT / cfg.DATA_FOLDER
    folder.mkdir(parents=True, exist_ok=True)
    return folder / "run-{}.jsonl".format(datetime.now().strftime("%Y%m%d-%H%M%S"))


def describe_offset(tag_offset):
    if tag_offset.points == 0:
        return "Grip point: straight below the tag centre (no taught points found, default offset)."
    return ("Grip point: tag centre + ({:.1f}, {:.1f}, {:.1f}) mm, fitted from {} taught points "
            "({:.1f} mm horizontal and {:.1f} mm height RMS when each is left out).".format(
                tag_offset.offset_mm[0], tag_offset.offset_mm[1], tag_offset.offset_mm[2], tag_offset.points,
                tag_offset.held_out_rms_xy_mm, tag_offset.held_out_rms_z_mm))


def load_correction_table(arguments):
    if arguments.no_table:
        print("Correction table ignored (--no-table).")
        return None
    table = load_table(TABLE_PATH)
    if table is None:
        print("No correction table yet ({}). Run --train to make one.".format(TABLE_PATH.name))
    else:
        print("Correction table: {} entries from {}.".format(len(table), TABLE_PATH.name))
    return table


def run_simulated(arguments, tag_offset, table):
    from robot.goto_sim import SimArm, SimClock, SimEye

    print("Simulation: no ESP32 and no camera. The simulated arm is about 40 mm off its model.")
    arm = SimArm()
    clock = SimClock()
    terminal = SimTerminal()
    session = GotoSession(arm, SimEye(arm, tag_offset), tag_offset, table=table, ask=terminal.ask, say=print,
                          log_file=None, clock=clock.clock, sleep=clock.sleep)
    if arguments.train:
        targets = train_targets()
        entries, complete = session.train(targets, not arguments.no_table)
        print("Simulated training: {} of {} targets converged. Nothing is saved in simulation.".format(
            len(entries), len(targets)))
        session.table = CorrectionTable(entries)
        print("The simulated session now uses that table. Try a target again to compare.")
    interactive(session, terminal, False)
    return 0


def run_real(arguments, tag_offset, table):
    from robot.arm import Arm, ArmError
    from robot.kinematic_correction import saved_correction_or_none

    eye = None
    arm = None
    try:
        # Step 4a: camera first, so a wrong camera stops the program before the arm is touched
        eye = CameraEye(arguments.camera, tag_offset)

        print("Support the arm and clear its path before continuing.")
        arm = Arm()
        arm.connect(arguments.port, saved_correction_or_none())
        all_on = True
        for motor in range(1, 7):
            if arm.pulses[motor] is None:
                all_on = False
        if all_on:
            print("The motors are already on. Starting from the current pose {}.".format(arm.joint_pwm()))
        else:
            arm.enable_at_park()

        terminal = Terminal(eye, arm)
        session = GotoSession(arm, eye, tag_offset, table=table, ask=terminal.ask, say=print,
                              log_file=make_log_file())
        if arguments.train:
            train(session, not arguments.no_table)
        else:
            interactive(session, terminal, True)
        return 0
    except cameras.CameraError as exc:
        print(str(exc))
        return 1
    except ArmError as exc:
        print("Stopped: " + str(exc))
        return 1
    except (KeyboardInterrupt, EOFError):
        print("\nInterrupted. The arm holds its last pose.")
        return 130
    finally:
        if arm is not None:
            try:
                arm.hold()
            except ArmError:
                pass
            # Disconnecting sends hold, so PWM stays on at the last commanded pose
            arm.disconnect()
        if eye is not None:
            eye.close()


def main(argv=None):
    arguments = parse_arguments(argv)

    # A terminate signal unwinds like Ctrl+C, so the arm holds and the cameras are released
    def terminate(signal_number, frame):
        raise KeyboardInterrupt()

    signal.signal(signal.SIGTERM, terminate)

    tag_offset = load_tag_offset(ROOT / cfg.TEACH_DATA_FOLDER)
    print(describe_offset(tag_offset))
    table = load_correction_table(arguments)

    if arguments.simulate:
        try:
            return run_simulated(arguments, tag_offset, table)
        except (KeyboardInterrupt, EOFError):
            print()
            return 130
    return run_real(arguments, tag_offset, table)


if __name__ == "__main__":
    sys.exit(main())
