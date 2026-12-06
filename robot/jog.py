"""Cartesian jogging for scripts/teach_points.py: one small step of the grip point at a time.

The jog keeps a target (x, y, z, pitch) in the arm frame and changes one of them per key press.
Each step is solved with the same IK as pick-and-place, keeping the current wrist roll, and is
refused when it leaves the servo limits, goes below the table clearance anywhere along the move,
leans the gripper too far, bends the elbow almost straight, or turns any joint by a lot at once
(which means the IK jumped to another branch). Pure logic, no serial.
"""

from dataclasses import dataclass
import math

from config import calibration_config as cal
from config import motion_config as motion
from robot.calibration_poses import CalibrationPose, arm_target, solve_calibration_pose
from robot.pick_place import PlanError, _Planner
from vision.board import cell_center_board


# Keys that move the target: (index in the target, direction). Index 0 to 2 are x, y, z in mm,
# 3 is the pitch in degrees. x is away from the base, y to the arm's left, z up.
JOG_KEYS = {
    "w": (0, 1.0),
    "s": (0, -1.0),
    "a": (1, 1.0),
    "d": (1, -1.0),
    "r": (2, 1.0),
    "f": (2, -1.0),
    "t": (3, 1.0),
    "g": (3, -1.0),
}

# Keys that choose the step size: index into TEACH_STEPS_MM and TEACH_PITCH_STEPS_DEG
STEP_KEYS = {"1": 0, "2": 1, "3": 2}


class JogRefused(ValueError):
    """The step was not sent. The message says why."""


@dataclass(frozen=True)
class JogTarget:
    x: float
    y: float
    z: float
    pitch_deg: float

    def values(self):
        return [self.x, self.y, self.z, self.pitch_deg]


def target_from_pwm(kinematics, pwm):
    """The jog target where the model puts the arm now."""
    pose = kinematics.forward_pwm(pwm)
    return JogTarget(pose.tcp[0], pose.tcp[1], pose.tcp[2], pose.pitch_deg)


def step_target(target, key, level):
    """Target after one key press at step level 0, 1 or 2. Raises KeyError for other keys."""

    index, direction = JOG_KEYS[key]
    values = target.values()
    if index == 3:
        values[index] = values[index] + direction * cal.TEACH_PITCH_STEPS_DEG[level]
    else:
        values[index] = values[index] + direction * cal.TEACH_STEPS_MM[level]
    return JogTarget(values[0], values[1], values[2], values[3])


def largest_joint_change(kinematics, start_pwm, solution):
    """Largest change of S1 to S4 in degrees between the current pulses and an IK solution."""

    start = kinematics.pwm_to_angles(start_pwm)
    largest = 0.0
    for index in range(4):
        change = abs(solution.angles_deg[index] - start[index])
        if change > largest:
            largest = change
    return largest


def plan_jog(kinematics, start_pwm, target):
    """IK solution for a jog target that is safe to move to straight from start_pwm. Raises
    JogRefused with the reason otherwise."""

    tilt = tilt_from_vertical(target.pitch_deg)
    if tilt > cal.TEACH_MAX_TILT_DEG:
        raise JogRefused("pitch {:.0f} deg is {:.0f} deg from vertical, the jog allows {:.0f}.".format(
            target.pitch_deg, tilt, cal.TEACH_MAX_TILT_DEG))

    current = kinematics.pwm_to_angles(start_pwm)
    try:
        solutions = kinematics.inverse_kinematics(target.x, target.y, target.z, target.pitch_deg, None, current=current)
    except ValueError as exc:
        raise JogRefused(str(exc)) from exc

    reason = None
    for solution in solutions:
        # The elbow is S3. Near zero the arm is stretched out and the IK becomes jumpy.
        if abs(solution.angles_deg[2]) < motion.MIN_ELBOW_BEND_DEG:
            reason = "the elbow would be almost straight."
            continue
        change = largest_joint_change(kinematics, start_pwm, solution)
        if change > cal.TEACH_MAX_JOINT_STEP_DEG:
            reason = "a joint would turn {:.0f} deg in one step.".format(change)
            continue
        try:
            kinematics.validate_path(start_pwm, solution.pwm)
        except ValueError as exc:
            reason = str(exc)
            continue
        return solution
    raise JogRefused(reason)


def plan_ready(kinematics, start_pwm):
    """Staged transit to the ready pose above the board. Returns a Plan or raises PlanError."""

    planner = _Planner(kinematics, start_pwm)
    planner.add_ready()
    return planner.finish()


def plan_approach(kinematics, start_pwm, cell):
    """Staged transit to TEACH_APPROACH_Z_MM above a cell centre, as close to straight down as
    reachable. Returns a Plan or raises PlanError."""

    board_x, board_y = cell_center_board(cell[0], cell[1])
    pose = CalibrationPose("above cell {},{}".format(cell[0], cell[1]), (board_x, board_y, cal.TEACH_APPROACH_Z_MM),
                           False)
    planner = _Planner(kinematics, start_pwm)
    found = solve_calibration_pose(kinematics, pose, planner.angles())
    if found is None:
        raise PlanError("{} is out of reach at {:.0f} mm.".format(pose.label, cal.TEACH_APPROACH_Z_MM))
    pitch, solution = found
    planner.add_transit(pose.label, arm_target(pose), pitch, solution)
    return planner.finish()


def next_cell(taught_cells):
    """First cell of TEACH_CELLS not taught yet, or None when all are."""

    for cell in cal.TEACH_CELLS:
        if tuple(cell) not in taught_cells:
            return tuple(cell)
    return None


def target_text(target):
    return "x {:.1f}  y {:.1f}  z {:.1f} mm  pitch {:.1f} deg".format(target.x, target.y, target.z, target.pitch_deg)


def tilt_from_vertical(pitch_deg):
    """Gripper angle from vertical for a pitch (-90 is straight down)."""
    return abs(math.remainder(pitch_deg - motion.PREFERRED_PITCH_DEG, 360.0))
