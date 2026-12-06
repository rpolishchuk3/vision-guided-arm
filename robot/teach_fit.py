"""Fits from taught points: the arm's kinematic correction and the camera's effector position.

With scripts/teach_points.py a person jogs the arm until the grip point is directly above a cell
centre and measures its height with a ruler. Each taught point is then a known true position
(the cell centre in the arm frame, at the measured height) together with the pulses the arm was
at and the wrist tag pose the camera saw. Pure maths, no camera or serial, so it runs on a saved
data file and in the tests.

Kinematics: the S1 to S4 angle offsets and the shoulder sag (optionally the elbow sag and a shift
of the board) are fitted by least squares so that forward kinematics of the pulses lands on the
true points. The measured tag tilt adds the gripper pitch at each point, which pins the S4
offset down. The solver and the priors are the ones of robot/kinematic_fit.py.

Camera: the effector is a fixed offset in the tag's own axes. For a tag pose (centre c, rotation
R, board axes) and a true point p, that offset is R^T (p - c), so the fit is the average over the
points. It is fitted twice: turning with the tag's full measured rotation, which follows a
tilted gripper, and turning with the tag's heading only, which hangs the effector straight below
the tag. The tilt of the small wrist tag is noisy, so the held-out errors show which is better.
"""

from dataclasses import dataclass
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from config import calibration_config as cal
from config import geometry_config as geom
from config import vision_config
from robot.kinematic_fit import (BOARD_NAMES, OFFSET_NAMES, SAG_NAMES, BoardPlacement, FitProblem,
                                 angle_between_deg, board_point_to_arm, camera_to_dict, camera_from_dict,
                                 current_board_placement, direction_pitch_deg, fit_statistics, solve, unit)
from robot.kinematics import forward_kinematics
from vision.board import cell_center_board
from vision.camera import (EffectorCalibration, effector_point_board, effector_rotation, rescale_camera,
                           tag_corner_pixels, tag_pose_board)


DATA_VERSION = 1


@dataclass(frozen=True)
class TagPose:
    center_mm: tuple        # tag centre in board axes (x, y, z), z into or out of the table as
                            # the camera's up_sign says
    rotation: tuple         # 3x3 rows, the tag's axes in board axes
    pixel: tuple            # tag centre in the image (u, v)
    samples: int            # frames kept after removing outliers
    total: int              # frames with the tag
    spread_mm: float        # scatter of the kept centres
    tilt_spread_deg: float  # scatter of the kept face directions


@dataclass(frozen=True)
class TeachPoint:
    cell: tuple             # (row, col)
    height_mm: float        # grip point height above the table, measured with a ruler
    pwm: tuple              # S1 to S5 pulses the arm was at
    true_board_mm: tuple    # cell centre board x, board y, and the measured height
    tag: TagPose = None     # wrist tag pose, or None when the camera did not see it
    camera_effector_mm: tuple = None    # camera's effector estimate when teaching (board x,
                                        # board y, height), or None


@dataclass(frozen=True)
class TeachFitResult:
    names: tuple            # fitted parameters
    values: tuple           # degrees for offsets, degrees per 100 mm for sag, mm for the board
    std_errors: tuple
    offsets_deg: tuple      # S1 to S5 for robot/kinematics.py
    sag_deg_per_100mm: tuple    # shoulder, elbow
    board_center_arm_mm: tuple
    errors_before: list     # per point (dx, dy, dz), model grip point minus true point, mm
    errors_after: list
    held_out: list          # per point, the error after a fit without that point
    pitch_before: list      # per point, model minus measured gripper pitch, or None
    pitch_after: list
    correlated: list
    iterations: int


@dataclass(frozen=True)
class EffectorFit:
    calibration: EffectorCalibration
    errors: list            # per point with a tag (dx, dy, dheight), camera minus true, mm
    held_out: list          # the same, each with an offset fitted without that point
    labels: list            # cell of each error


def cell_label(cell):
    return "cell {},{}".format(cell[0], cell[1])


def true_board_point(row, col, height_mm):
    """True grip point of a taught cell: board x, board y of the cell centre, and the height."""
    x, y = cell_center_board(row, col)
    return x, y, height_mm


def true_arm_point(placement, point, board_shift=(0.0, 0.0)):
    """True grip point of a taught point in the arm frame, for a board placement and shift."""
    arm_x, arm_y = board_point_to_arm(placement, point.true_board_mm[0], point.true_board_mm[1])
    return arm_x + board_shift[0], arm_y + board_shift[1], point.true_board_mm[2]


def gripper_direction(up_sign, rotation):
    """Gripper direction (board x, board y, up) from a tag rotation: away from the tag's face."""
    return (-float(rotation[0][2]), -float(rotation[1][2]), -up_sign * float(rotation[2][2]))


# Step 1: averaging the tag over frames

def average_tag_poses(samples):
    """Robust average of tag poses seen while the arm stands still. samples is a list of
    (centre 3x1 array, rotation 3x3 array, (u, v)) in board axes. Centres far from the median are
    dropped, and so are face directions far from the median direction (the mirrored tilt a small
    tag sometimes gives). The rotations are averaged and made orthogonal again. Returns a TagPose,
    or None without samples."""

    if len(samples) == 0:
        return None

    centers = []
    normals = []
    for center, rotation, pixel in samples:
        centers.append([float(center[0][0]), float(center[1][0]), float(center[2][0])])
        normals.append([float(rotation[0][2]), float(rotation[1][2]), float(rotation[2][2])])
    centers = np.array(centers)
    median_center = np.median(centers, axis=0)
    median_normal = unit(np.median(np.array(normals), axis=0))

    kept = []
    for index in range(len(samples)):
        dx = centers[index][0] - median_center[0]
        dy = centers[index][1] - median_center[1]
        across = math.sqrt(dx**2 + dy**2)
        along = abs(centers[index][2] - median_center[2])
        if across > cal.OUTLIER_MM or along > cal.HEIGHT_OUTLIER_MM:
            continue
        if angle_between_deg(unit(normals[index]), median_normal) > cal.AXIS_OUTLIER_DEG:
            continue
        kept.append(index)
    if len(kept) == 0:
        return None

    rotation_sum = np.zeros((3, 3))
    pixel_u = 0.0
    pixel_v = 0.0
    for index in kept:
        rotation_sum = rotation_sum + np.array(samples[index][1], dtype=float)
        pixel_u = pixel_u + samples[index][2][0]
        pixel_v = pixel_v + samples[index][2][1]

    # The nearest orthogonal matrix to the mean rotation, from its singular value decomposition
    left, singular, right = np.linalg.svd(rotation_sum / len(kept))
    rotation = left @ right

    kept_centers = centers[kept]
    center = kept_centers.mean(axis=0)
    total = 0.0
    for row in kept_centers:
        total = total + float(np.sum((row - center)**2))
    spread = math.sqrt(total / len(kept))

    mean_normal = unit(rotation[:, 2])
    total = 0.0
    for index in kept:
        total = total + angle_between_deg(unit(normals[index]), mean_normal)**2
    tilt_spread = math.sqrt(total / len(kept))

    rows = []
    for row in rotation:
        rows.append((float(row[0]), float(row[1]), float(row[2])))
    return TagPose((float(center[0]), float(center[1]), float(center[2])), tuple(rows),
                   (pixel_u / len(kept), pixel_v / len(kept)), len(kept), len(samples), spread, tilt_spread)


# Step 2: the kinematic fit

class TeachFitProblem(FitProblem):
    """Errors between the model grip point and the true taught points, and between the model and
    measured gripper pitch where the tag was seen. Unpacking, priors and derivatives come from
    FitProblem."""

    def __init__(self, points, raw_angles, placement, up_sign, fit_board=False, fit_elbow_sag=False, use_tilt=True):
        self.points = list(points)
        self.raw_angles = list(raw_angles)
        self.placement = placement
        self.up_sign = up_sign
        self.use_tilt = use_tilt
        names = list(OFFSET_NAMES)
        names.append(SAG_NAMES[0])
        if fit_elbow_sag:
            names.append(SAG_NAMES[1])
        if fit_board:
            names.extend(BOARD_NAMES)
        self.names = tuple(names)

    def point_errors(self, values):
        """Model grip point minus true point for every taught point, in mm."""

        model = self.unpack(values)
        errors = []
        for point, angles in zip(self.points, self.real_angles(model)):
            predicted = forward_kinematics(angles, model.links_mm).tcp
            true = true_arm_point(self.placement, point, model.board_shift_mm)
            errors.append((predicted[0] - true[0], predicted[1] - true[1], predicted[2] - true[2]))
        return errors

    def pitch_errors(self, values):
        """Model minus measured gripper pitch in degrees, None where the tag was not seen."""

        model = self.unpack(values)
        errors = []
        for point, angles in zip(self.points, self.real_angles(model)):
            if point.tag is None:
                errors.append(None)
                continue
            direction = gripper_direction(self.up_sign, point.tag.rotation)
            measured = direction_pitch_deg(self.placement, direction, angles[0])
            predicted = angles[1] + angles[2] + angles[3]
            errors.append(math.remainder(predicted - measured, 360.0))
        return errors

    def data_residuals(self, values):
        """Errors divided by the expected teaching noise: x, y, z of every point, then the pitch
        of every point whose tag was seen."""

        residuals = []
        for dx, dy, dz in self.point_errors(values):
            residuals.append(dx / cal.TEACH_POSITION_NOISE_MM)
            residuals.append(dy / cal.TEACH_POSITION_NOISE_MM)
            residuals.append(dz / cal.TEACH_HEIGHT_NOISE_MM)
        if self.use_tilt:
            for error in self.pitch_errors(values):
                if error is not None:
                    residuals.append(error / cal.PITCH_NOISE_DEG)
        return residuals


def check_point_count(points):
    if len(points) < cal.TEACH_MIN_POINTS:
        raise ValueError("{} taught points are too few, teach at least {}.".format(len(points), cal.TEACH_MIN_POINTS))


def fit_teach_points(points, raw_angles, placement, up_sign, fit_board=False, fit_elbow_sag=False, use_tilt=True,
                     held_out=True):
    """Fit the kinematic correction to the taught points. raw_angles are the kinematic angles of
    each point's pulses without any correction. held_out also refits once without each point,
    to show how well the fit predicts a point it has not seen. Returns a TeachFitResult."""

    check_point_count(points)
    problem = TeachFitProblem(points, raw_angles, placement, up_sign, fit_board, fit_elbow_sag, use_tilt)
    values, jacobian, iterations = solve(problem)
    std_errors, correlated = fit_statistics(problem, values, jacobian)
    model = problem.unpack(values)
    zeros = np.zeros(len(problem.names))

    held_out_errors = []
    if held_out and len(points) > cal.TEACH_MIN_POINTS:
        for index in range(len(points)):
            others = points[:index] + points[index + 1:]
            other_angles = raw_angles[:index] + raw_angles[index + 1:]
            partial = TeachFitProblem(others, other_angles, placement, up_sign, fit_board, fit_elbow_sag, use_tilt)
            partial_values, partial_jacobian, partial_iterations = solve(partial)
            single = TeachFitProblem([points[index]], [raw_angles[index]], placement, up_sign, fit_board,
                                     fit_elbow_sag, use_tilt)
            held_out_errors.append(single.point_errors(partial_values)[0])

    center = (placement.center_arm_mm[0] + model.board_shift_mm[0], placement.center_arm_mm[1] + model.board_shift_mm[1])
    fitted = []
    for value in values:
        fitted.append(float(value))
    return TeachFitResult(problem.names, tuple(fitted), tuple(std_errors), model.offsets_deg, model.sag_deg_per_100mm,
                          center, problem.point_errors(zeros), problem.point_errors(values), held_out_errors,
                          problem.pitch_errors(zeros), problem.pitch_errors(values), correlated, iterations)


def rms_3d(errors):
    """Root mean square length of (dx, dy, dz) errors."""
    if len(errors) == 0:
        return 0.0
    total = 0.0
    for dx, dy, dz in errors:
        total = total + dx**2 + dy**2 + dz**2
    return math.sqrt(total / len(errors))


# Step 3: the camera's effector position

def true_point_board_axes(up_sign, point):
    """True grip point as a 3x1 array in the camera's board axes (z into or out of the table)."""
    return np.array([[point.true_board_mm[0]], [point.true_board_mm[1]], [up_sign * point.true_board_mm[2]]])


def tag_arrays(point):
    """Tag centre (3x1) and rotation (3x3) of a taught point as arrays."""
    center = np.array([[point.tag.center_mm[0]], [point.tag.center_mm[1]], [point.tag.center_mm[2]]])
    return center, np.array(point.tag.rotation, dtype=float)


def effector_errors(points, up_sign, calibration):
    """Camera effector estimate minus true point (board x, board y, height) for each point with a tag."""

    errors = []
    for point in points:
        if point.tag is None:
            continue
        center, rotation = tag_arrays(point)
        estimate = effector_point_board(up_sign, center, rotation, calibration)
        true = true_point_board_axes(up_sign, point)
        difference = estimate - true
        errors.append((float(difference[0][0]), float(difference[1][0]), up_sign * float(difference[2][0])))
    return errors


def effector_offset(points, up_sign, follow_tilt):
    """Effector offset in the tag's axes (or its heading-only axes) that best fits the points:
    the average of R^T (p - c), since R is orthogonal."""

    offsets = []
    for point in points:
        if point.tag is None:
            continue
        center, rotation = tag_arrays(point)
        turn = effector_rotation(up_sign, rotation, follow_tilt)
        offset = turn.T @ (true_point_board_axes(up_sign, point) - center)
        offsets.append([float(offset[0][0]), float(offset[1][0]), float(offset[2][0])])
    if len(offsets) == 0:
        return None
    mean = np.mean(np.array(offsets), axis=0)
    return float(mean[0]), float(mean[1]), float(mean[2])


def fit_effector(points, up_sign, follow_tilt):
    """Fit the effector offset with or without following the tag's tilt. Returns an EffectorFit,
    or None with fewer than TEACH_MIN_POINTS points where the tag was seen."""

    seen = []
    labels = []
    for point in points:
        if point.tag is not None:
            seen.append(point)
            labels.append(cell_label(point.cell))
    if len(seen) < cal.TEACH_MIN_POINTS:
        return None

    calibration = EffectorCalibration(effector_offset(seen, up_sign, follow_tilt), follow_tilt)
    held_out = []
    for index in range(len(seen)):
        others = seen[:index] + seen[index + 1:]
        partial = EffectorCalibration(effector_offset(others, up_sign, follow_tilt), follow_tilt)
        held_out.append(effector_errors([seen[index]], up_sign, partial)[0])
    return EffectorFit(calibration, effector_errors(seen, up_sign, calibration), held_out, labels)


# Step 4: the raw data file

def tag_to_dict(tag):
    if tag is None:
        return None
    rotation = []
    for row in tag.rotation:
        rotation.append(list(row))
    return {
        "center_mm": list(tag.center_mm),
        "rotation": rotation,
        "pixel": list(tag.pixel),
        "samples": tag.samples,
        "total": tag.total,
        "spread_mm": tag.spread_mm,
        "tilt_spread_deg": tag.tilt_spread_deg,
    }


def tag_from_dict(data):
    if data is None:
        return None
    rows = []
    for row in data["rotation"]:
        rows.append(tuple(row))
    return TagPose(tuple(data["center_mm"]), tuple(rows), tuple(data["pixel"]), data["samples"], data["total"],
                   data["spread_mm"], data["tilt_spread_deg"])


def save_teach_run(path, created, placement, up_sign, camera, effector_used, points):
    """Write the raw taught points of one run, for the report and to fit again offline. Written
    through a temporary file, so a crash cannot leave half a file."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    saved = []
    for point in points:
        effector = None
        if point.camera_effector_mm is not None:
            effector = list(point.camera_effector_mm)
        saved.append({
            "cell": list(point.cell),
            "height_mm": point.height_mm,
            "pwm": list(point.pwm),
            "true_board_mm": list(point.true_board_mm),
            "true_arm_mm": list(true_arm_point(placement, point)),
            "tag": tag_to_dict(point.tag),
            "camera_effector_mm": effector,
        })

    references = {}
    for joint in geom.JOINTS:
        references[str(joint)] = geom.REFERENCE_PWM[joint]
    effector = None
    if effector_used is not None:
        effector = {"offset_mm": list(effector_used.offset_mm), "follow_tilt": effector_used.follow_tilt}

    data = {
        "version": DATA_VERSION,
        "created": created,
        "reference_pwm": references,
        "links_mm": [geom.UPPER_ARM_MM, geom.FOREARM_MM, geom.TOOL_MM],
        "board_placement": {
            "center_arm_mm": list(placement.center_arm_mm),
            "x_in_arm": list(placement.x_in_arm),
            "y_in_arm": list(placement.y_in_arm),
        },
        "up_sign": up_sign,
        "camera": camera_to_dict(camera),
        "effector_used": effector,
        "points": saved,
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


def taught_cell_mm(points):
    """Cell size the run was taught with, from the saved cell centres, or None without points.
    The first runs were taught with a 60 mm layout before the cells were measured at 58 mm."""

    for point in points:
        # The cell centre's board x is CELL_MM * (col + 0.5)
        return point.true_board_mm[0] / (point.cell[1] + 0.5)
    return None


def rescale_tag(old_camera, new_camera, tag, factor):
    """A tag pose measured with old_camera, again with new_camera: the tag's corner pixels are
    projected with the old camera and the pose is solved again. Without cameras only the board x
    and y are scaled by factor."""

    if tag is None:
        return None
    center = np.array(tag.center_mm, dtype=float).reshape(3, 1)
    rotation = np.array(tag.rotation, dtype=float)
    pose = None
    if old_camera is not None and new_camera is not None:
        pose = tag_pose_board(new_camera, tag_corner_pixels(old_camera, center, rotation))
    if pose is None:
        scaled = (tag.center_mm[0] * factor, tag.center_mm[1] * factor, tag.center_mm[2])
        return TagPose(scaled, tag.rotation, tag.pixel, tag.samples, tag.total, tag.spread_mm, tag.tilt_spread_deg)
    new_center = pose[0]
    rows = []
    for row in pose[1]:
        rows.append(tuple(float(value) for value in row))
    return TagPose((float(new_center[0][0]), float(new_center[1][0]), float(new_center[2][0])), tuple(rows),
                   tag.pixel, tag.samples, tag.total, tag.spread_mm, tag.tilt_spread_deg)


def rescale_teach_run(camera, points, taught_cell):
    """Points taught with a layout of taught_cell mm cells, in today's board: the true points are
    the cell centres with CELL_MM, the camera is the one the layout with CELL_MM gives, and every
    tag pose is solved again with it. Returns (camera, points)."""

    factor = vision_config.CELL_MM / taught_cell
    new_camera = None
    if camera is not None:
        new_camera = rescale_camera(camera, factor)
    converted = []
    for point in points:
        effector = None
        if point.camera_effector_mm is not None:
            effector = (point.camera_effector_mm[0] * factor, point.camera_effector_mm[1] * factor,
                        point.camera_effector_mm[2])
        converted.append(TeachPoint(point.cell, point.height_mm, point.pwm,
                                    true_board_point(point.cell[0], point.cell[1], point.height_mm),
                                    rescale_tag(camera, new_camera, point.tag, factor), effector))
    return new_camera, converted


def load_teach_run(path):
    """Read a run saved by save_teach_run. Returns (placement, up_sign, camera, points, data).
    A run taught with another cell size is converted to CELL_MM (rescale_teach_run) and gets the
    configured board placement, because its saved placement was measured with the old board.
    data["taught_cell_mm"] then says the cell size it was taught with."""

    with open(path, encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, dict) or data.get("version") != DATA_VERSION or "points" not in data:
        raise ValueError("Invalid taught points file " + str(path))

    board = data["board_placement"]
    placement = BoardPlacement(tuple(board["center_arm_mm"]), tuple(board["x_in_arm"]), tuple(board["y_in_arm"]))
    points = []
    for saved in data["points"]:
        effector = None
        if saved.get("camera_effector_mm") is not None:
            effector = tuple(saved["camera_effector_mm"])
        points.append(TeachPoint(tuple(saved["cell"]), saved["height_mm"], tuple(saved["pwm"]),
                                 tuple(saved["true_board_mm"]), tag_from_dict(saved.get("tag")), effector))
    camera = camera_from_dict(data.get("camera"))

    taught = taught_cell_mm(points)
    if taught is not None and abs(taught - vision_config.CELL_MM) > cal.TEACH_CELL_SIZE_TOLERANCE_MM:
        camera, points = rescale_teach_run(camera, points, taught)
        placement = current_board_placement()
        data["taught_cell_mm"] = taught
    return placement, data["up_sign"], camera, points, data
