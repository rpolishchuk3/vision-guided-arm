"""Open-loop pick-and-place planning, and running a plan on the arm.

A plan is a list of steps worked out entirely before anything moves:

    ready pose above the board, open the jaws,
    hover above the piece, descend in short vertical steps, grip, lift the same way,
    hover above the target, descend, release, lift, back to the ready pose.

Every descent ends with the same straight-down motion from the hover point, so backlash in the
joints is always taken up in the same direction. The pitch and roll stay fixed within each
descent. The gripper points straight down when the arm can reach that, and tilts only as far as
needed otherwise. Straight down, the wrist roll is left where it is.

The piece turns with the gripper. When the pick and place tilts differ, the piece hangs tilted at
the target, so the release height is raised until its lowest edge clears the table.
"""

from dataclasses import dataclass, field
import math
from pathlib import Path
import runpy

import numpy as np

from config import geometry_config as geom
from config import motion_config as cfg
from config.vision_config import WRIST_TEACH_RANGE_MM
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
    grasp_z: float = None           # grip point height when gripping
    place_z: float = None           # grip point height when releasing
    piece_tilt_deg: float = None    # how far the piece is off flat when released
    safety_offset_mm: float = 0.0   # DESCENT_SAFETY_OFFSET_MM included in grasp_z and place_z


def read_servo_config(path=SERVO_CONFIG_PATH):
    """The ESP32 servo settings as a dictionary, read without importing MicroPython modules."""
    return runpy.run_path(str(path))


def offline_kinematics(correction=None):
    """Kinematics with the firmware limits from esp32/servo_config.py, for planning without the arm.
    correction is an optional robot.kinematic_correction.KinematicCorrection. Without it the
    measured model is used, which keeps the tests independent of any saved calibration."""

    servo_config = read_servo_config()
    limits = {}
    for motor in geom.JOINTS:
        servo = servo_config["SERVOS"][motor]
        limits[motor] = (servo["min_us"], servo["max_us"])
    return ArmKinematics(load_calibrations(), limits, correction)


def park_pwm():
    """S1 to S5 pulses of the park pose in esp32/servo_config.py."""

    park = read_servo_config()["PARK_POSITION"]
    pulses = []
    for motor in geom.JOINTS:
        pulses.append(park[motor])
    return tuple(pulses)


def verified_park_pose(reported):
    """Require the connected firmware and the desktop configuration to agree on park."""
    if reported is None:
        raise PlanError("The ESP32 did not report its park pose.")
    park = read_servo_config()["PARK_POSITION"]
    if reported != tuple(park[i] for i in range(1, 7)):
        raise PlanError("The ESP32 park pose differs from the desktop configuration.")
    return reported


def pitch_candidates():
    """Pitches to try, straight down first, then tilting further and further both ways."""

    pitches = [cfg.PREFERRED_PITCH_DEG]
    count = int(round(cfg.MAX_TILT_DEG / cfg.TILT_STEP_DEG))
    for index in range(1, count + 1):
        offset = index * cfg.TILT_STEP_DEG
        pitches.append(cfg.PREFERRED_PITCH_DEG + offset)
        pitches.append(cfg.PREFERRED_PITCH_DEG - offset)
    return pitches


def tilt_deg(pitch):
    """How far the gripper leans away from pointing straight down."""
    return abs(pitch - cfg.PREFERRED_PITCH_DEG)


def roll_misalignment_deg(roll):
    """Angle from 0 to 90 degrees between the jaw closing direction and across the arm plane.
    The jaws look the same after half a turn, so the difference is taken modulo 180 degrees."""

    difference = math.remainder(roll - cfg.JAWS_ACROSS_ARM_ROLL_DEG, 180.0)
    return abs(difference)


def fingertip_drop_mm(pitch, roll):
    """How much lower the lower open fingertip sits than with the gripper straight down.
    Zero when the gripper points straight down or the jaws close across the arm plane. When the
    jaws close in the tilt plane, one fingertip swings down by its sideways offset times sin(tilt)."""

    tilt = math.radians(tilt_deg(pitch))
    misalignment = math.radians(roll_misalignment_deg(roll))
    return cfg.JAW_HALF_SPAN_MM * abs(math.sin(misalignment)) * math.sin(tilt)


def roll_candidates(kinematics, pitch):
    """Wrist rolls to try at this pitch.

    Straight down, the roll does not matter, so None keeps the current roll and S5 does not move.
    Tilted, the best roll puts the jaws across the arm plane. If the S5 limits leave no such roll,
    the ends of the S5 range are the closest alternatives. Candidates are sorted by misalignment."""

    if tilt_deg(pitch) < 1e-9:
        return [None]

    low, high = kinematics.angle_limits[4]
    across = cfg.JAWS_ACROSS_ARM_ROLL_DEG
    candidates = []

    # Every half turn from the across roll that lies inside the S5 range
    first = math.ceil((low - across) / 180.0)
    last = math.floor((high - across) / 180.0)
    for turns in range(first, last + 1):
        candidates.append(across + 180.0 * turns)

    # The ends of the range, for when no across roll fits
    candidates.append(low)
    candidates.append(high)

    candidates.sort(key=roll_misalignment_deg)
    return candidates


def tool_rotation(angles_deg, pitch_deg):
    """Orientation of the gripper as a 3x3 matrix whose first column is the gripper axis.
    The base turns about z (S1), the pitch tilts the axis up from horizontal, and the roll (S5)
    turns about the gripper axis, counterclockwise seen from the front of the gripper."""

    yaw = math.radians(angles_deg[0])
    pitch = math.radians(pitch_deg)
    roll = math.radians(angles_deg[4])

    turn_base = np.array([[math.cos(yaw), -math.sin(yaw), 0.0],
                          [math.sin(yaw), math.cos(yaw), 0.0],
                          [0.0, 0.0, 1.0]])
    # Rotating by -pitch about y tilts the x axis up by pitch
    tilt_axis = np.array([[math.cos(pitch), 0.0, -math.sin(pitch)],
                          [0.0, 1.0, 0.0],
                          [math.sin(pitch), 0.0, math.cos(pitch)]])
    turn_roll = np.array([[1.0, 0.0, 0.0],
                          [0.0, math.cos(roll), -math.sin(roll)],
                          [0.0, math.sin(roll), math.cos(roll)]])
    return turn_base @ tilt_axis @ turn_roll


def piece_tilt_deg(pick_rotation, place_rotation):
    """How far a piece that lay flat when gripped is tilted when the gripper reaches the place pose.
    The piece turns with the gripper, so its up direction turns by the change in orientation."""

    up = np.array([0.0, 0.0, 1.0])
    piece_up = place_rotation @ pick_rotation.T @ up
    cosine = float(piece_up[2])
    if cosine > 1.0:
        cosine = 1.0
    if cosine < -1.0:
        cosine = -1.0
    return math.degrees(math.acos(cosine))


def place_height_mm(grasp_height, tilt):
    """Grip point height for releasing a piece gripped grasp_height above its bottom and now tilted
    by tilt degrees. The lowest edge of the piece ends PLACE_DROP_MM above the table."""

    angle = math.radians(tilt)
    return cfg.PLACE_DROP_MM + grasp_height * math.cos(angle) + cfg.PIECE_RADIUS_MM * math.sin(angle)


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


def plan_column(kinematics, x, y, current_angles, bottom_z_for):
    """Hover point and vertical descent above (x, y).
    bottom_z_for(pitch, hover_solution) gives the lowest grip point height for that orientation,
    or None to reject the orientation. Returns (pitch, list of (z, IKSolution) from the hover
    point down), or raises PlanError.

    Tries straight down first and tilts only when needed. For each pitch and roll, the hover
    height is lowered toward HOVER_Z_MIN_MM before trying the next one."""

    hover_heights = []
    hover = cfg.HOVER_Z_MM
    while hover >= cfg.HOVER_Z_MIN_MM - 1e-9:
        hover_heights.append(hover)
        hover = hover - cfg.HOVER_Z_STEP_MM

    for pitch in pitch_candidates():
        for roll in roll_candidates(kinematics, pitch):
            for hover in hover_heights:
                hover_solution = solve_pose(kinematics, x, y, hover, pitch, roll, current_angles)
                if hover_solution is None:
                    continue

                # The bottom height depends on the orientation, which is the same at every hover height
                bottom_z = bottom_z_for(pitch, hover_solution)
                if bottom_z is None:
                    break

                # Keep a real vertical descent when the bottom comes close to the hover height,
                # for example while DESCENT_SAFETY_OFFSET_MM lifts every grasp
                if hover < bottom_z + cfg.MIN_DESCENT_MM:
                    hover = bottom_z + cfg.MIN_DESCENT_MM
                    hover_solution = solve_pose(kinematics, x, y, hover, pitch, hover_solution.angles_deg[4],
                                                current_angles)
                    if hover_solution is None:
                        continue

                column = [(hover, hover_solution)]
                angles = hover_solution.angles_deg
                for z in column_heights(hover, bottom_z)[1:]:
                    # Keep the roll the hover pose has, so the jaws do not turn during the descent
                    solution = solve_pose(kinematics, x, y, z, pitch, angles[4], angles)
                    if solution is None:
                        column = None
                        break
                    column.append((z, solution))
                    angles = solution.angles_deg
                if column is not None:
                    return pitch, column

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

    def add_move(self, label, xyz, pitch, roll, pwm, vertical):
        waypoint = Waypoint(label, tuple(xyz), pitch, roll, pwm, vertical)
        if vertical:
            # Descents and lifts only need the table check. They go below the transit height on purpose.
            try:
                self.kinematics.validate_path(self.pwm, pwm)
            except ValueError as exc:
                raise PlanError("{}: {}".format(label, exc)) from exc
        else:
            check_transit(self.kinematics, self.pwm, pwm, label)

        self.plan.steps.append(waypoint)
        for key, badness, message in pose_warnings(self.kinematics, waypoint):
            # Keep only the worst warning for each label and joint
            previous = self.worst_warnings.get(key)
            if previous is None or badness > previous[0]:
                self.worst_warnings[key] = (badness, message)
        self.pwm = pwm

    def add_gripper(self, label, action):
        self.plan.steps.append(GripperStep(label, action))

    def add_ready(self):
        x, y = board_geometry.board_to_arm(cfg.READY_BOARD_MM[0], cfg.READY_BOARD_MM[1])

        # Keep the current wrist roll during the transit pose.
        solution = solve_pose(self.kinematics, x, y, cfg.READY_Z_MM, cfg.READY_PITCH_DEG, None, self.angles())
        if solution is None:
            raise PlanError("The ready pose ({:.0f}, {:.0f}, {:.0f}) mm at pitch {:.0f} degrees is out of reach. "
                            "Check READY_Z_MM and READY_PITCH_DEG.".format(x, y, cfg.READY_Z_MM, cfg.READY_PITCH_DEG))
        self.add_move("ready above the board", (x, y, cfg.READY_Z_MM), cfg.READY_PITCH_DEG,
                      solution.angles_deg[4], solution.pwm, False)

    def add_visit(self, name, x, y, bottom_z_for, action):
        """Hover above (x, y), descend, run the gripper action, and lift back up.
        Returns (pitch, hover IKSolution, bottom height) of the chosen descent."""

        pitch, column = plan_column(self.kinematics, x, y, self.angles(), bottom_z_for)

        hover_z, hover_solution = column[0]
        roll = hover_solution.angles_deg[4]
        self.add_move("hover above " + name, (x, y, hover_z), pitch, roll, hover_solution.pwm, False)

        # Down in short vertical steps
        for z, solution in column[1:]:
            self.add_move("descend above " + name, (x, y, z), pitch, roll, solution.pwm, True)

        self.add_gripper(action + " at " + name, action)

        # Back up through the same poses, so the lift is as vertical as the descent
        for z, solution in reversed(column[:-1]):
            self.add_move("lift above " + name, (x, y, z), pitch, roll, solution.pwm, True)

        bottom_z = column[-1][0]
        return pitch, hover_solution, bottom_z


def plan_taught_pickup_hover(kinematics, start_pwm, pick_xy, hover):
    """Approach a piece using the saved wrist camera height, pitch, and roll."""
    if math.dist(pick_xy, hover.tcp[:2]) > WRIST_TEACH_RANGE_MM:
        raise PlanError(f"Pick point is outside the {WRIST_TEACH_RANGE_MM:g} mm wrist Teach radius.")
    planner = _Planner(kinematics, start_pwm)
    planner.add_ready()
    ready_angles = planner.angles()
    try:
        taught_roll_pwm = kinematics.angles_to_pwm((*ready_angles[:4], hover.roll_deg))[4]
    except ValueError as exc:
        raise PlanError("The taught wrist roll is outside the current joint limits.") from exc
    if planner.pwm[4] != taught_roll_pwm:
        ready = planner.plan.steps[-1]
        planner.add_move("set the taught wrist roll above the board", ready.xyz, ready.pitch_deg,
                         hover.roll_deg, (*ready.pwm[:4], taught_roll_pwm), False)

    xyz = (*pick_xy, hover.tcp[2])
    solution = solve_pose(kinematics, *xyz, hover.pitch_deg, hover.roll_deg, planner.angles())
    if solution is None:
        raise PlanError("The pickup point is unreachable at the taught hover height and orientation.")
    planner.add_move("taught hover above the piece", xyz, hover.pitch_deg, hover.roll_deg, solution.pwm, False)
    return planner.finish()


def plan_pick_place(kinematics, start_pwm, pick_xy, place_xy):
    """Plan picking the piece whose handle is at pick_xy and placing it at place_xy.
    Both points are in the arm frame (mm). Raises PlanError if any step is unsafe or unreachable."""

    planner = _Planner(kinematics, start_pwm)
    offset = cfg.DESCENT_SAFETY_OFFSET_MM
    planner.add_ready()

    # Open before going near the piece, so the open jaws never sweep into it
    planner.add_gripper("open the jaws", "release")

    # Step 1: pick. A misaligned tilted gripper lowers one fingertip, so raise the grasp to match.
    def pick_bottom(pitch, hover_solution):
        drop = fingertip_drop_mm(pitch, hover_solution.angles_deg[4])
        if drop > cfg.MAX_GRASP_RAISE_MM:
            return None
        return cfg.GRASP_Z_MM + drop + offset

    pick_pitch, pick_hover, grasp_z = planner.add_visit("the piece", pick_xy[0], pick_xy[1], pick_bottom, "grip")
    pick_rotation = tool_rotation(pick_hover.angles_deg, pick_pitch)

    # Where the grip point would hold the piece above its bottom, without the safety offset
    grasp_height = grasp_z - offset
    if grasp_height > cfg.GRASP_Z_MM + 0.05:
        planner.plan.warnings.append(
            "grip at the piece: grasp raised {:.1f} mm to {:.1f} mm, because the tilted jaws cannot close "
            "across the arm within the S5 limits.".format(grasp_height - cfg.GRASP_Z_MM, grasp_height))

    # Step 2: place. The piece turns with the gripper, so raise the release by its tilt.
    def place_bottom(pitch, hover_solution):
        tilt = piece_tilt_deg(pick_rotation, tool_rotation(hover_solution.angles_deg, pitch))
        return place_height_mm(grasp_height, tilt) + offset

    place_pitch, place_hover, place_z = planner.add_visit("the target", place_xy[0], place_xy[1], place_bottom,
                                                          "release")
    tilt = piece_tilt_deg(pick_rotation, tool_rotation(place_hover.angles_deg, place_pitch))
    planner.plan.grasp_z = grasp_z
    planner.plan.place_z = place_z
    planner.plan.piece_tilt_deg = tilt
    planner.plan.safety_offset_mm = offset
    if offset > 0:
        planner.plan.warnings.insert(0,
            "SAFETY: grasp and release are {:.0f} mm higher than real (DESCENT_SAFETY_OFFSET_MM), so the "
            "gripper stops above the piece and will not pick it up.".format(offset))
    if tilt > cfg.PIECE_TILT_WARN_DEG:
        # The bottom centre of the tilted piece is beside the grip point, not under it
        offset = grasp_height * math.sin(math.radians(tilt))
        planner.plan.warnings.append(
            "release at the target: the piece hangs {:.0f} degrees off flat, so it is released from {:.1f} mm "
            "and may land about {:.0f} mm off the cell centre.".format(tilt, place_z, offset))

    planner.add_ready()
    return planner.finish()


def hover_only(plan):
    """The same plan without descents, lifts or gripper actions: ready, hover above the piece, hover
    above the target, ready. Each lift ends on its hover pose, so every remaining move is one the
    full plan already checked."""

    trimmed = Plan(warnings=list(plan.warnings), grasp_z=plan.grasp_z, place_z=plan.place_z,
                   piece_tilt_deg=plan.piece_tilt_deg, safety_offset_mm=plan.safety_offset_mm)
    for step in plan.steps:
        if isinstance(step, GripperStep):
            continue
        if step.vertical:
            continue
        trimmed.steps.append(step)
    return trimmed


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
