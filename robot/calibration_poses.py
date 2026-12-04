"""Plans the moves of the camera calibration before anything moves.

The poses come from config/calibration_config.py in board mm. Each is solved with the same IK
checks as pick-and-place (table clearance, elbow not straight), keeping the current wrist roll so
S5 never moves. The visiting order starts at the first pose (high above the centre) and then
goes from high to low, nearest first. Every move gets the same table and transit checks as
pick-and-place. A move that fails them goes through the ready pose above the board instead.
"""

from dataclasses import dataclass
import math

from config import calibration_config as cal
from config import motion_config as motion
from robot.pick_place import PlanError, _Planner, solve_pose
from vision import board as board_geometry


@dataclass(frozen=True)
class CalibrationPose:
    label: str
    board_xyz: tuple        # board x, board y (mm), grip point height above the table (mm)
    pitch_deg: float        # preferred pitch
    validation: bool        # True for poses that only check the fit


def make_poses(specs, validation):
    """CalibrationPose list from config tuples (board x, board y, height, pitch)."""

    if validation:
        prefix = "check pose"
    else:
        prefix = "fit pose"

    poses = []
    for number, spec in enumerate(specs, 1):
        label = "{} {}/{}".format(prefix, number, len(specs))
        poses.append(CalibrationPose(label, (spec[0], spec[1], spec[2]), spec[3], validation))
    return poses


def check_heights(poses):
    """Refuse any pose lower than MIN_POSE_Z_MM, so a model error cannot reach the board."""

    for pose in poses:
        if pose.board_xyz[2] < cal.MIN_POSE_Z_MM:
            raise PlanError("{} is at {:.0f} mm, below MIN_POSE_Z_MM ({:.0f} mm).".format(
                pose.label, pose.board_xyz[2], cal.MIN_POSE_Z_MM))


def pose_pitches(preferred):
    """Pitches to try for a pose: the preferred one, then further and further away from it, up to
    POSE_PITCH_SEARCH_DEG, never leaning more than MAX_POSE_TILT_DEG from straight down."""

    pitches = []
    count = int(round(cal.POSE_PITCH_SEARCH_DEG / motion.TILT_STEP_DEG))
    for index in range(count + 1):
        offset = index * motion.TILT_STEP_DEG
        for pitch in (preferred + offset, preferred - offset):
            tilt = abs(pitch - motion.PREFERRED_PITCH_DEG)
            if tilt > cal.MAX_POSE_TILT_DEG + 1e-9:
                continue
            if pitch not in pitches:
                pitches.append(pitch)
    return pitches


def arm_target(pose):
    """Grip point target of a pose in the arm frame (x, y, z)."""

    x, y = board_geometry.board_to_arm(pose.board_xyz[0], pose.board_xyz[1])
    return x, y, pose.board_xyz[2]


def solve_calibration_pose(kinematics, pose, current_angles):
    """(pitch, IKSolution) for a pose, keeping the current roll, or None if out of reach."""

    x, y, z = arm_target(pose)
    for pitch in pose_pitches(pose.pitch_deg):
        solution = solve_pose(kinematics, x, y, z, pitch, None, current_angles)
        if solution is not None:
            return pitch, solution
    return None


def visiting_order(poses):
    """The first pose, then from high to low: always the nearest pose among those at most
    VISIT_HEIGHT_BAND_MM below the highest pose left (distance in board mm and height)."""

    if len(poses) == 0:
        return []

    remaining = list(poses[1:])
    ordered = [poses[0]]
    while remaining:
        highest = remaining[0].board_xyz[2]
        for pose in remaining:
            if pose.board_xyz[2] > highest:
                highest = pose.board_xyz[2]

        last = ordered[-1].board_xyz
        nearest = None
        nearest_distance = None
        for pose in remaining:
            if pose.board_xyz[2] < highest - cal.VISIT_HEIGHT_BAND_MM - 1e-9:
                continue
            dx = pose.board_xyz[0] - last[0]
            dy = pose.board_xyz[1] - last[1]
            dz = pose.board_xyz[2] - last[2]
            distance = math.sqrt(dx**2 + dy**2 + dz**2)
            if nearest is None or distance < nearest_distance:
                nearest = pose
                nearest_distance = distance
        ordered.append(nearest)
        remaining.remove(nearest)
    return ordered


def plan_calibration(kinematics, start_pwm, poses):
    """Plan: ready pose, every pose in visiting order, ready pose. Returns (Plan, {label: pose})
    where the dictionary names the plan steps at which to measure. Raises PlanError."""

    check_heights(poses)
    planner = _Planner(kinematics, start_pwm)
    planner.add_ready()

    measured = {}
    for pose in visiting_order(poses):
        found = solve_calibration_pose(kinematics, pose, planner.angles())
        if found is None:
            raise PlanError("{} at board ({:.0f}, {:.0f}) mm, height {:.0f} mm, is out of reach with the "
                            "allowed pitches. Change it in config/calibration_config.py.".format(
                                pose.label, pose.board_xyz[0], pose.board_xyz[1], pose.board_xyz[2]))
        pitch, solution = found
        target = arm_target(pose)
        try:
            planner.add_move(pose.label, target, pitch, solution.angles_deg[4], solution, False)
        except PlanError:
            # The direct move fails the checks, so go up to the ready pose first and solve again from there
            planner.add_ready()
            found = solve_calibration_pose(kinematics, pose, planner.angles())
            if found is None:
                raise
            pitch, solution = found
            planner.add_move(pose.label, target, pitch, solution.angles_deg[4], solution, False)
        measured[pose.label] = pose

    planner.add_ready()
    return planner.finish(), measured
