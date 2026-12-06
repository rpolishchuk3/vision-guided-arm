"""Go to a point and correct the position with the overhead camera. Pure maths and planning, no
camera or serial, so the tests and the simulation run it offline. scripts/goto_point.py does the
input, the camera and the arm.

Open loop: a staged path (rise to a travel height, across, lower) through robot/pick_place.py,
with the gripper as close to straight down as reachable. The wrist roll (S5) keeps the pulse it
had at the start of the path in every waypoint. It is never commanded to anything else.

Closed loop (position-based visual servoing): measure the grip point from tag 4, take
error = target - measured, and command current + GAIN * error (the height error weighted by
Z_WEIGHT). Stop when the horizontal error is under XY_TOLERANCE_MM or after MAX_ITERATIONS moves.

The grip point is measured as the averaged tag centre plus a fixed offset in the arm frame,
fitted from the taught points. The tag's measured tilt is not used: on the taught points its
bias moved the grip point estimate by 18 mm RMS, while the fixed offset left 8.5 mm held out.

Correction table: every converged move gives the command that put the measured grip point on
the target. The table stores command minus target at each trained target and interpolates it,
so a later move starts closer and needs fewer corrections.
"""

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.interpolate import LinearNDInterpolator
from scipy.spatial import QhullError

from config import goto_config as cfg
from robot.kinematic_fit import board_point_to_arm
from robot.pick_place import PlanError, inside_calibration, plan_park_return, plan_transit, solve_pose, tilt_deg
from robot.teach_fit import load_teach_run
from vision.board import board_to_arm, cell_at_board, cell_center_arm
from vision.camera import point_below


ROLL_INDEX = 4      # S5, the wrist roll, in a tuple of S1 to S5 pulses
DATA_VERSION = 1


class GotoError(RuntimeError):
    """The target cannot be reached or the correction cannot go on."""


# Step 1: vectors

def add(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def subtract(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def length(vector):
    return math.sqrt(vector[0]**2 + vector[1]**2 + vector[2]**2)


def horizontal_length(vector):
    return math.sqrt(vector[0]**2 + vector[1]**2)


# Step 2: planning with the wrist roll left alone

def keep_roll(pwm, roll_pulse):
    """The same pulses with S5 replaced by roll_pulse."""

    pulses = list(pwm)
    pulses[ROLL_INDEX] = roll_pulse
    return tuple(pulses)


def choose_pitch(kinematics, xyz, roll_deg, current_angles):
    """Pitch for the grip point at xyz: the one closest to PREFERRED_PITCH_DEG, at most
    MAX_TILT_DEG from vertical, that keeps every joint inside its measured calibration points.
    Without one, the closest reachable pitch. Returns (pitch, IKSolution) or raises GotoError."""

    reachable = None
    step = 1.0
    count = int(round(cfg.MAX_TILT_DEG / step))
    for index in range(count + 1):
        for pitch in (cfg.PREFERRED_PITCH_DEG + index * step, cfg.PREFERRED_PITCH_DEG - index * step):
            if tilt_deg(pitch) > cfg.MAX_TILT_DEG + 1e-9:
                continue
            solution = solve_pose(kinematics, xyz[0], xyz[1], xyz[2], pitch, roll_deg, current_angles)
            if solution is None:
                continue
            if inside_calibration(kinematics, solution.pwm):
                return pitch, solution
            if reachable is None:
                reachable = (pitch, solution)
    if reachable is None:
        raise GotoError("({:.0f}, {:.0f}, {:.0f}) mm is out of reach within {:.0f} degrees of straight down.".format(
            xyz[0], xyz[1], xyz[2], cfg.MAX_TILT_DEG))
    return reachable


@dataclass
class GotoPlan:
    pitch_deg: float
    waypoints: list         # pulses S1 to S5 of every step, S5 always the starting roll pulse
    labels: list            # what each step does
    warnings: list = field(default_factory=list)

    @property
    def final_pwm(self):
        return self.waypoints[-1]


def plan_goto(kinematics, start_pwm, xyz, label="target"):
    """Staged path from start_pwm to the grip point at xyz. Returns a GotoPlan. Raises GotoError."""

    start_pwm = tuple(start_pwm)
    roll_pulse = start_pwm[ROLL_INDEX]
    start_angles = kinematics.pwm_to_angles(start_pwm)
    pitch, solution = choose_pitch(kinematics, xyz, start_angles[ROLL_INDEX], start_angles)
    try:
        waypoints = plan_transit(kinematics, start_pwm, xyz, pitch, solution, label)
    except PlanError as exc:
        raise GotoError(str(exc)) from exc

    pulses = []
    labels = []
    for waypoint in waypoints:
        pulses.append(keep_roll(waypoint.pwm, roll_pulse))
        labels.append(waypoint.label)
    warnings = []
    if not inside_calibration(kinematics, pulses[-1]):
        warnings.append("Some joints at the target are outside their measured calibration points.")
    return GotoPlan(pitch, pulses, labels, warnings)


@dataclass(frozen=True)
class ClickPoint:
    pixel: tuple            # clicked pixel (u, v)
    board_mm: tuple         # point on the paper under the click, board x and y
    arm_mm: tuple           # the same point in the arm frame, x and y
    cell: tuple             # (row, col) of the cell it is in, or None outside the grid

    def describe(self):
        if self.cell is None:
            where = "outside the grid"
        else:
            where = "cell ({}, {})".format(self.cell[0], self.cell[1])
        return "Click at pixel ({:.0f}, {:.0f}): {}, board ({:.1f}, {:.1f}) mm, arm x {:.1f} y {:.1f} mm.".format(
            self.pixel[0], self.pixel[1], where, self.board_mm[0], self.board_mm[1], self.arm_mm[0], self.arm_mm[1])


def click_on_paper(camera, u, v):
    """The point on the paper (z = 0) seen at pixel (u, v). A click always means this point: the
    target height is added above its x and y afterwards. Intersecting the ray at the target
    height instead would move the point sideways, because the camera looks at the board
    obliquely."""

    board_x, board_y = point_below(camera, u, v, 0.0)
    arm_x, arm_y = board_to_arm(board_x, board_y)
    return ClickPoint((float(u), float(v)), (board_x, board_y), (arm_x, arm_y), cell_at_board(board_x, board_y))


class LatestClick:
    """Holds only the newest click. The target prompt discards clicks made before it, for example
    during a move or a question, so an old click is never taken as the next target."""

    def __init__(self):
        self.click = None

    def put(self, click):
        self.click = click

    def discard(self):
        self.click = None

    def take(self):
        click = self.click
        self.click = None
        return click


def plan_park_pulses(kinematics, start_pwm):
    """Pulses of the staged return to the park pose, every step with S5 at its starting pulse.
    A start above the travel height, such as the arm straight up, is lowered first. Raises
    GotoError."""

    start_pwm = tuple(start_pwm)
    roll_pulse = start_pwm[ROLL_INDEX]
    try:
        plan = plan_park_return(kinematics, start_pwm)
    except PlanError as exc:
        raise GotoError(str(exc)) from exc
    pulses = []
    for step in plan.steps:
        pulses.append(keep_roll(step.pwm, roll_pulse))
    return pulses


def plan_correction(kinematics, current_pwm, xyz, pitch_deg):
    """Pulses for a short direct move of the grip point to xyz, S5 unchanged. Keeps pitch_deg
    when it can, so the gripper does not lean differently between measurements. Otherwise the
    reachable pitch closest to it, at most MAX_TILT_DEG from vertical. Returns (pulses, pitch).
    Raises GotoError."""

    current_pwm = tuple(current_pwm)
    angles = kinematics.pwm_to_angles(current_pwm)
    roll = angles[ROLL_INDEX]
    step = 1.0
    count = int(round(2 * cfg.MAX_TILT_DEG / step))
    problem = None
    for index in range(count + 1):
        for pitch in (pitch_deg + index * step, pitch_deg - index * step):
            if tilt_deg(pitch) > cfg.MAX_TILT_DEG + 1e-9:
                continue
            solution = solve_pose(kinematics, xyz[0], xyz[1], xyz[2], pitch, roll, angles)
            if solution is None:
                continue
            target = keep_roll(solution.pwm, current_pwm[ROLL_INDEX])
            try:
                kinematics.validate_path(current_pwm, target)
            except ValueError as exc:
                problem = exc
                continue
            return target, pitch
    if problem is not None:
        raise GotoError("Correction refused: " + str(problem))
    raise GotoError("No IK for the corrected point ({:.0f}, {:.0f}, {:.0f}) mm within {:.0f} degrees of "
                    "straight down.".format(xyz[0], xyz[1], xyz[2], cfg.MAX_TILT_DEG))


# Step 3: the correction loop

@dataclass(frozen=True)
class ServoSettings:
    gain: float = cfg.GAIN
    z_weight: float = cfg.Z_WEIGHT
    xy_tolerance_mm: float = cfg.XY_TOLERANCE_MM
    max_iterations: int = cfg.MAX_ITERATIONS
    max_step_mm: float = cfg.MAX_STEP_MM


@dataclass(frozen=True)
class ServoIteration:
    command: tuple          # grip point commanded when this measurement was taken
    measured: tuple         # grip point measured by the camera
    error: tuple            # target - measured
    step: tuple             # change to the command that follows, or None after the last


@dataclass
class ServoResult:
    converged: bool
    command: tuple          # last commanded grip point
    measured: tuple         # last measured grip point, or None
    iterations: list
    reason: str


def correction_step(target, measured, settings):
    """error = target - measured, and the command change: the gain times the error, with the
    height error weighted down. Returns (error, step)."""

    error = subtract(target, measured)
    step = (settings.gain * error[0], settings.gain * error[1], settings.gain * settings.z_weight * error[2])
    return error, step


def servo(target, command, measure, move, settings=ServoSettings(), confirm_step=None, report=None):
    """Correct the grip point until it is within the tolerance of target.

    measure() returns the measured grip point, or None when tag 4 cannot be seen and the person
    gave up. move(command) moves the grip point to command and raises if it cannot.
    confirm_step(step) is asked for a step longer than max_step_mm and returns True to go on.
    report(number, iteration) is told about every measurement. Returns a ServoResult."""

    iterations = []
    corrections = 0
    while True:
        measured = measure()
        if measured is None:
            return ServoResult(False, command, None, iterations, "tag 4 not visible")

        error, step = correction_step(target, measured, settings)
        done = horizontal_length(error) < settings.xy_tolerance_mm
        last = corrections >= settings.max_iterations
        if done or last:
            iterations.append(ServoIteration(command, measured, error, None))
        else:
            iterations.append(ServoIteration(command, measured, error, step))
        if report is not None:
            report(len(iterations), iterations[-1])
        if done:
            return ServoResult(True, command, measured, iterations, "converged")
        if last:
            return ServoResult(False, command, measured, iterations,
                               "still {:.1f} mm off after {} corrections".format(horizontal_length(error), corrections))

        if length(step) > settings.max_step_mm:
            if confirm_step is None or not confirm_step(step):
                return ServoResult(False, command, measured, iterations,
                                   "correction step of {:.0f} mm refused".format(length(step)))
        command = add(command, step)
        move(command)
        corrections = corrections + 1


# Step 4: the grip point from tag 4

def tag_center_arm(up_sign, center_board, board_to_arm, surface_z=cfg.BOARD_SURFACE_Z_MM):
    """Tag centre (3x1 array in board axes, from vision.camera.tag_pose_board) in the arm frame.
    board_to_arm maps a board point (x, y) to the arm frame."""

    arm_x, arm_y = board_to_arm(float(center_board[0][0]), float(center_board[1][0]))
    return (arm_x, arm_y, surface_z + up_sign * float(center_board[2][0]))


def median_point(points):
    """Median of each coordinate, and the RMS distance of the points from it."""

    array = np.array(points, dtype=float)
    middle = np.median(array, axis=0)
    spread = math.sqrt(float(np.mean(np.sum((array - middle)**2, axis=1))))
    return (float(middle[0]), float(middle[1]), float(middle[2])), spread


@dataclass(frozen=True)
class TagOffset:
    offset_mm: tuple        # grip point minus tag centre, arm frame
    points: int             # taught points it was fitted from, 0 for the default
    fit_rms_xy_mm: float    # horizontal RMS left on those points
    held_out_rms_xy_mm: float   # the same, each point predicted by a fit without it
    held_out_rms_z_mm: float


def grip_point(tag_xyz, tag_offset):
    return add(tag_xyz, tag_offset.offset_mm)


def fit_tag_offset(pairs):
    """Fixed offset from (tag centre, true grip point) pairs in the arm frame: the mean
    difference. Returns a TagOffset with fit and leave-one-out errors."""

    differences = []
    for tag, true in pairs:
        differences.append(subtract(true, tag))
    mean = np.mean(np.array(differences), axis=0)
    offset = (float(mean[0]), float(mean[1]), float(mean[2]))

    fit_squares = 0.0
    held_out_xy = 0.0
    held_out_z = 0.0
    for index, difference in enumerate(differences):
        residual = subtract(difference, offset)
        fit_squares = fit_squares + residual[0]**2 + residual[1]**2
        if len(differences) > 1:
            others = differences[:index] + differences[index + 1:]
            partial = np.mean(np.array(others), axis=0)
            held_out_xy = held_out_xy + (difference[0] - partial[0])**2 + (difference[1] - partial[1])**2
            held_out_z = held_out_z + (difference[2] - partial[2])**2
    count = len(differences)
    return TagOffset(offset, count, math.sqrt(fit_squares / count), math.sqrt(held_out_xy / count),
                     math.sqrt(held_out_z / count))


def default_tag_offset():
    return TagOffset(tuple(cfg.DEFAULT_TAG_TO_GRIP_MM), 0, float("nan"), float("nan"), float("nan"))


def teach_offset_pairs(paths):
    """(tag centre, true grip point) pairs in the arm frame from taught points files
    (scripts/teach_points.py). load_teach_run converts runs taught with another cell size, so
    the true points are today's cell centres in today's board placement."""

    pairs = []
    for path in paths:
        placement, up_sign, camera, points, data = load_teach_run(path)

        def to_arm(x, y, placement=placement):
            return board_point_to_arm(placement, x, y)

        for point in points:
            if point.tag is None:
                continue
            center = np.array(point.tag.center_mm, dtype=float).reshape(3, 1)
            true_x, true_y = to_arm(point.true_board_mm[0], point.true_board_mm[1])
            true = (true_x, true_y, cfg.BOARD_SURFACE_Z_MM + point.true_board_mm[2])
            pairs.append((tag_center_arm(up_sign, center, to_arm), true))
    return pairs


def load_tag_offset(folder):
    """TagOffset fitted from every taught points file in folder, or the default when there are
    fewer than MIN_OFFSET_POINTS points with a tag."""

    folder = Path(folder)
    paths = []
    if folder.exists():
        paths = sorted(folder.glob("*.json"))
    pairs = teach_offset_pairs(paths)
    if len(pairs) < cfg.MIN_OFFSET_POINTS:
        return default_tag_offset()
    return fit_tag_offset(pairs)


def train_targets(heights=cfg.TRAIN_HEIGHTS_MM):
    """(label, arm point) of every cell centre at each training height above the board. Rows go
    back and forth, so consecutive targets are neighbours."""

    targets = []
    for height in heights:
        for row in range(3):
            columns = [0, 1, 2]
            if row % 2 == 1:
                columns = [2, 1, 0]
            for col in columns:
                x, y = cell_center_arm(row, col)
                targets.append(("cell {} {} at {:.0f} mm".format(row, col, height),
                                (x, y, cfg.BOARD_SURFACE_Z_MM + height)))
    return targets


# Step 5: the correction table

class CorrectionTable:
    """Command minus target at trained targets, interpolated. Within a height layer the offset is
    interpolated linearly over the trained points (the nearest one outside them), and between
    layers linearly in height (the nearest layer above or below them)."""

    def __init__(self, entries):
        # entries: list of (target xyz, offset xyz)
        self.entries = []
        for target, offset in entries:
            self.entries.append((tuple(target), tuple(offset)))
        self.layers = self._build_layers()

    def _build_layers(self):
        heights = []
        for target, offset in self.entries:
            matched = False
            for height in heights:
                if abs(height - target[2]) <= cfg.TABLE_LAYER_TOLERANCE_MM:
                    matched = True
                    break
            if not matched:
                heights.append(target[2])
        heights.sort()

        layers = []
        for height in heights:
            points = []
            offsets = []
            for target, offset in self.entries:
                if abs(height - target[2]) <= cfg.TABLE_LAYER_TOLERANCE_MM:
                    points.append((target[0], target[1]))
                    offsets.append(offset)
            interpolator = None
            if len(points) >= 3:
                try:
                    interpolator = LinearNDInterpolator(np.array(points), np.array(offsets))
                except QhullError:
                    # Points on one line cannot be triangulated, so the nearest point is used
                    interpolator = None
            layers.append((height, np.array(points), np.array(offsets), interpolator))
        return layers

    def __len__(self):
        return len(self.entries)

    @staticmethod
    def _layer_offset(layer, x, y):
        height, points, offsets, interpolator = layer
        if interpolator is not None:
            value = interpolator(np.array([[x, y]]))[0]
            if not np.any(np.isnan(value)):
                return value
        distances = np.sum((points - np.array([x, y]))**2, axis=1)
        return offsets[int(np.argmin(distances))]

    def offset(self, xyz):
        """Interpolated command minus target at xyz, or (0, 0, 0) for an empty table."""

        if not self.layers:
            return (0.0, 0.0, 0.0)
        x, y, z = xyz
        below = None
        above = None
        for layer in self.layers:
            if layer[0] <= z:
                below = layer
            if layer[0] >= z and above is None:
                above = layer
        if below is None:
            value = self._layer_offset(above, x, y)
        elif above is None or above is below:
            value = self._layer_offset(below, x, y)
        else:
            fraction = (z - below[0]) / (above[0] - below[0])
            value = (1 - fraction) * self._layer_offset(below, x, y) + fraction * self._layer_offset(above, x, y)
        return (float(value[0]), float(value[1]), float(value[2]))

    def start_command(self, target):
        return add(target, self.offset(target))


def table_entry(target, command):
    """Table entry from a converged move: the target and command minus target."""
    return (tuple(target), subtract(command, target))


def save_table(path, entries, created, tag_offset, complete):
    """Write the correction table through a temporary file, so a crash cannot leave half a file."""

    path = Path(path)
    saved_entries = []
    for target, offset in entries:
        saved_entries.append({"target_mm": list(target), "offset_mm": list(offset)})
    data = {
        "version": DATA_VERSION,
        "created": created,
        "complete": complete,
        "tag_offset_mm": list(tag_offset.offset_mm),
        "entries": saved_entries,
    }
    staged = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as output:
            staged = Path(output.name)
            json.dump(data, output, indent=2)
            output.write("\n")
        staged.replace(path)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def load_table(path):
    """CorrectionTable from a file written by save_table, or None when the file does not exist."""

    path = Path(path)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, dict) or data.get("version") != DATA_VERSION:
        raise ValueError("Invalid correction table " + str(path))
    entries = []
    for entry in data["entries"]:
        entries.append((tuple(entry["target_mm"]), tuple(entry["offset_mm"])))
    return CorrectionTable(entries)


def record_line(label, target, result, final_pwm, tag_xyz, tag_offset, pitch_deg, started_from_table):
    """One JSON line for data/goto_points/: what was asked, where the arm was told to go, the
    pulses it ended at, and what the camera measured."""

    errors = []
    for iteration in result.iterations:
        errors.append([round(iteration.error[0], 2), round(iteration.error[1], 2), round(iteration.error[2], 2)])
    measured = None
    if result.measured is not None:
        measured = list(result.measured)
    tag = None
    if tag_xyz is not None:
        tag = list(tag_xyz)
    data = {
        "label": label,
        "target_mm": list(target),
        "command_mm": list(result.command),
        "pwm": list(final_pwm),
        "measured_effector_mm": measured,
        "measured_tag_mm": tag,
        "tag_offset_mm": list(tag_offset.offset_mm),
        "pitch_deg": pitch_deg,
        "corrections": len(result.iterations) - 1,
        "errors_mm": errors,
        "converged": result.converged,
        "started_from_table": started_from_table,
    }
    return json.dumps(data)
