"""Open-loop pick-and-place planning, and running a plan on the arm.

A plan is a list of steps worked out entirely before anything moves:

    ready pose above the board, open the jaws,
    hover above the piece, descend in short vertical steps, grip, lift the same way,
    hover above the target, descend, release, lift, back to the ready pose.

Every descent ends with the same straight-down motion from the hover point, so backlash in the
joints is always taken up in the same direction. The pitch and roll stay fixed within each
descent. The gripper points straight down when the arm can reach that, and tilts only as far as
needed otherwise.
"""

from dataclasses import dataclass, field
import math
from pathlib import Path
import runpy

from config import geometry_config as geom
from config import motion_config as cfg
from robot.joint_calibration import load_calibrations
from robot.kinematics import ArmKinematics
from vision import board as board_geometry


SERVO_CONFIG_PATH = Path(__file__).resolve().parents[1] / "esp32" / "servo_config.py"

# Points checked along each move for the transit height rule
TRANSIT_SAMPLES = 24


class PlanError(ValueError):
    """The requested pick or place cannot be planned safely."""


@dataclass(frozen=True)
class Waypoint:
    label: str
    xyz: tuple              # target grip point in the arm frame (mm)
    pitch_deg: float
    roll_deg: float
    pwm: tuple              # S1 to S5 pulses that reach it
    vertical: bool          # part of a descent or lift, which may go below the transit height


@dataclass(frozen=True)
class GripperStep:
    label: str
    action: str             # "grip" or "release"


@dataclass
class Plan:
    steps: list = field(default_factory=list)
    warnings: list = field(default_factory=list)


def read_servo_config(path=SERVO_CONFIG_PATH):
    """The ESP32 servo settings as a dictionary, read without importing MicroPython modules."""
    return runpy.run_path(str(path))


def offline_kinematics():
    """Kinematics with the firmware limits from esp32/servo_config.py, for planning without the arm."""

    servo_config = read_servo_config()
    limits = {}
    for motor in geom.JOINTS:
        servo = servo_config["SERVOS"][motor]
        limits[motor] = (servo["min_us"], servo["max_us"])
    return ArmKinematics(load_calibrations(), limits)


def park_pwm():
    """S1 to S5 pulses of the park pose in esp32/servo_config.py."""

    park = read_servo_config()["PARK_POSITION"]
    pulses = []
    for motor in geom.JOINTS:
        pulses.append(park[motor])
    return tuple(pulses)


def pitch_candidates():
    """Pitches to try, straight down first, then tilting further and further both ways."""

    pitches = [cfg.PREFERRED_PITCH_DEG]
    count = int(round(cfg.MAX_TILT_DEG / cfg.TILT_STEP_DEG))
    for index in range(1, count + 1):
        offset = index * cfg.TILT_STEP_DEG
        pitches.append(cfg.PREFERRED_PITCH_DEG + offset)
        pitches.append(cfg.PREFERRED_PITCH_DEG - offset)
    return pitches


def roll_candidates():
    """Wrist rolls that put the jaws across the arm plane. The jaws look the same after half a
    turn, so the roll half a turn either way is just as good and may fit the servo range better."""

    base = cfg.JAWS_ACROSS_ARM_ROLL_DEG
    return [base, base + 180.0, base - 180.0]


def column_heights(top_z, bottom_z):
    """Heights from top_z down to bottom_z, in equal steps no longer than DESCENT_STEP_MM."""

    drop = top_z - bottom_z
    if drop <= 0:
        return [top_z]

    count = int(math.ceil(drop / cfg.DESCENT_STEP_MM))
    heights = []
    for index in range(count + 1):
        heights.append(top_z - drop * index / count)
    return heights


def over_board(x, y):
    """True if arm frame point (x, y) is above the printed grid or within the keep-out margin."""

    board_x, board_y = board_geometry.arm_to_board(x, y)
    low = -cfg.BOARD_KEEPOUT_MARGIN_MM
    high = board_geometry.GRID_MM + cfg.BOARD_KEEPOUT_MARGIN_MM
    if board_x < low or board_x > high:
        return False
    if board_y < low or board_y > high:
        return False
    return True


def solve_pose(kinematics, x, y, z, pitch, roll, current_angles):
    """IK solution for one pose, or None. Uses the branch closest to the current joint angles,
    and skips solutions that hit the table or have the elbow almost straight."""

    try:
        solutions = kinematics.inverse_kinematics(x, y, z, pitch, roll, current=current_angles)
    except ValueError:
        return None

    for solution in solutions:
        # The elbow is the third joint, S3. Near zero degrees the arm is fully stretched out.
        elbow = solution.angles_deg[2]
        if abs(elbow) < cfg.MIN_ELBOW_BEND_DEG:
            continue
        try:
            kinematics.check_table(kinematics.forward_pwm(solution.pwm))
        except ValueError:
            continue
        return solution
    return None


def plan_column(kinematics, x, y, bottom_z, current_angles):
    """Hover point and vertical descent above (x, y), down to bottom_z.
    Returns (pitch, roll, list of (z, IKSolution) from the hover point down), or raises PlanError.

    Tries straight down first and tilts only when needed. For each pitch, the hover height is
    lowered toward HOVER_Z_MIN_MM before trying the next pitch."""

    hover_heights = []
    hover = cfg.HOVER_Z_MM
    while hover >= cfg.HOVER_Z_MIN_MM - 1e-9:
        hover_heights.append(hover)
        hover = hover - cfg.HOVER_Z_STEP_MM

    for pitch in pitch_candidates():
        for roll in roll_candidates():
            for hover in hover_heights:
                column = []
                angles = current_angles
                for z in column_heights(hover, bottom_z):
                    solution = solve_pose(kinematics, x, y, z, pitch, roll, angles)
                    if solution is None:
                        column = None
                        break
                    column.append((z, solution))
                    angles = solution.angles_deg
                if column is not None:
                    return pitch, roll, column

    raise PlanError("No reachable descent above ({:.0f}, {:.0f}) mm with up to {:.0f} degrees of tilt.".format(
        x, y, cfg.MAX_TILT_DEG))


def check_transit(kinematics, start_pwm, target_pwm, label):
    """Check a move between two pulse sets. The firmware moves every joint in proportion, so the
    path is a straight line in pulse space. Checks the table along it, and keeps the grip point
    above TRANSIT_MIN_Z_MM wherever it is over the board."""

    try:
        kinematics.validate_path(start_pwm, target_pwm)
    except ValueError as exc:
        raise PlanError("{}: {}".format(label, exc)) from exc

    for index in range(TRANSIT_SAMPLES + 1):
        fraction = index / TRANSIT_SAMPLES
        pulses = []
        for start, target in zip(start_pwm, target_pwm):
            pulses.append(start + (target - start) * fraction)
        x, y, z = kinematics.forward_pwm(pulses).tcp
        if over_board(x, y) and z < cfg.TRANSIT_MIN_Z_MM:
            raise PlanError("{}: the grip point dips to {:.0f} mm over the board (minimum {:.0f} mm).".format(
                label, z, cfg.TRANSIT_MIN_Z_MM))


def pose_warnings(kinematics, waypoint):
    """Things the person supporting the arm should watch for at this pose. Not errors.
    Returns a list of (key, badness, message). A larger badness is worse, so a plan can keep
    only the worst message for each key instead of repeating it for every descent step."""

    warnings = []
    pose = kinematics.forward_pwm(waypoint.pwm)

    # The path check only models the table. Flag the gripper coming close to the base.
    for name in ("S4", "TCP"):
        x, y, z = pose.joints[name]
        radius = math.sqrt(x**2 + y**2)
        if radius < cfg.BASE_WARN_RADIUS_MM and z < geom.BASE_HEIGHT_MM:
            message = "{}: {} comes within {:.0f} mm of the base axis, at height {:.0f} mm. Check it clears the base.".format(
                waypoint.label, name, radius, z)
            warnings.append(((waypoint.label, name), -radius, message))

    # Pulses past the measured calibration points use an extrapolated angle, so expect more error
    for index, pulse in enumerate(waypoint.pwm):
        calibration = kinematics.axes[index].calibration
        if calibration.is_extrapolated(pulse):
            first_measured = calibration.points[0][0]
            last_measured = calibration.points[-1][0]
            if pulse < first_measured:
                beyond = first_measured - pulse
            else:
                beyond = pulse - last_measured
            message = "{}: S{} reaches {} us, {} us beyond its measured calibration points.".format(
                waypoint.label, index + 1, pulse, beyond)
            warnings.append(((waypoint.label, "S{}".format(index + 1)), beyond, message))

    return warnings


class _Planner:
    """Builds a plan step by step, tracking the pulses the arm will have after each move."""

    def __init__(self, kinematics, start_pwm):
        self.kinematics = kinematics
        self.pwm = tuple(start_pwm)
        self.plan = Plan()
        self.worst_warnings = {}

    def finish(self):
        """The plan, with one warning per label and joint, in the order they were first raised."""

        for key in self.worst_warnings:
            self.plan.warnings.append(self.worst_warnings[key][1])
        return self.plan

    def angles(self):
        return self.kinematics.pwm_to_angles(self.pwm)

    def add_move(self, label, xyz, pitch, roll, solution, vertical):
        waypoint = Waypoint(label, tuple(xyz), pitch, roll, solution.pwm, vertical)
        if vertical:
            # Descents and lifts only need the table check. They go below the transit height on purpose.
            try:
                self.kinematics.validate_path(self.pwm, solution.pwm)
            except ValueError as exc:
                raise PlanError("{}: {}".format(label, exc)) from exc
        else:
            check_transit(self.kinematics, self.pwm, solution.pwm, label)

        self.plan.steps.append(waypoint)
        for key, badness, message in pose_warnings(self.kinematics, waypoint):
            # Keep only the worst warning for each label and joint
            previous = self.worst_warnings.get(key)
            if previous is None or badness > previous[0]:
                self.worst_warnings[key] = (badness, message)
        self.pwm = solution.pwm

    def add_gripper(self, label, action):
        self.plan.steps.append(GripperStep(label, action))

    def add_ready(self):
        x, y = board_geometry.board_to_arm(cfg.READY_BOARD_MM[0], cfg.READY_BOARD_MM[1])
        solution = None
        roll = cfg.JAWS_ACROSS_ARM_ROLL_DEG
        for candidate in roll_candidates():
            solution = solve_pose(self.kinematics, x, y, cfg.READY_Z_MM, cfg.PREFERRED_PITCH_DEG,
                                  candidate, self.angles())
            if solution is not None:
                roll = candidate
                break
        if solution is None:
            raise PlanError("The ready pose ({:.0f}, {:.0f}, {:.0f}) mm is out of reach. Lower READY_Z_MM.".format(
                x, y, cfg.READY_Z_MM))
        self.add_move("ready above the board", (x, y, cfg.READY_Z_MM), cfg.PREFERRED_PITCH_DEG, roll, solution, False)

    def add_visit(self, name, x, y, bottom_z, action):
        """Hover above (x, y), descend to bottom_z, run the gripper action, and lift back up."""

        pitch, roll, column = plan_column(self.kinematics, x, y, bottom_z, self.angles())

        hover_z, hover_solution = column[0]
        self.add_move("hover above " + name, (x, y, hover_z), pitch, roll, hover_solution, False)

        # Down in short vertical steps
        for z, solution in column[1:]:
            self.add_move("descend above " + name, (x, y, z), pitch, roll, solution, True)

        self.add_gripper(action + " at " + name, action)

        # Back up through the same poses, so the lift is as vertical as the descent
        for z, solution in reversed(column[:-1]):
            self.add_move("lift above " + name, (x, y, z), pitch, roll, solution, True)


def plan_pick_place(kinematics, start_pwm, pick_xy, place_xy):
    """Plan picking the piece whose handle is at pick_xy and placing it at place_xy.
    Both points are in the arm frame (mm). Raises PlanError if any step is unsafe or unreachable."""

    planner = _Planner(kinematics, start_pwm)
    planner.add_ready()

    # Open before going near the piece, so the open jaws never sweep into it
    planner.add_gripper("open the jaws", "release")

    planner.add_visit("the piece", pick_xy[0], pick_xy[1], cfg.GRASP_Z_MM, "grip")
    planner.add_visit("the target", place_xy[0], place_xy[1], cfg.PLACE_Z_MM, "release")
    planner.add_ready()
    return planner.finish()


def describe_waypoint(waypoint):
    """One line with everything the person confirming a move needs to see."""

    pulses = ""
    for index, pulse in enumerate(waypoint.pwm):
        pulses = pulses + " S{}={}".format(index + 1, pulse)
    x, y, z = waypoint.xyz
    return "{}: x {:.1f}  y {:.1f}  z {:.1f} mm | pitch {:.1f}  roll {:.1f} deg |{}".format(
        waypoint.label, x, y, z, waypoint.pitch_deg, waypoint.roll_deg, pulses)


def execute(arm, plan, confirm=None):
    """Run a plan on a connected robot.arm.Arm. confirm(step) is called before each step and must
    return True to continue. Any error holds the arm where it is."""

    for step in plan.steps:
        if confirm is not None and not confirm(step):
            arm.hold()
            return False

        if isinstance(step, Waypoint):
            arm.move_joints(step.pwm)
        elif step.action == "grip":
            # Let the arm stop swaying before closing, so the jaws close where the piece is
            arm.wait(cfg.ARM_SETTLE_S)
            arm.grip()
        else:
            arm.wait(cfg.ARM_SETTLE_S)
            arm.release()
    return True
