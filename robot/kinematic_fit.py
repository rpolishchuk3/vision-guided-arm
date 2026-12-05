"""Fit the kinematic correction from wrist tag measurements. Pure maths, no camera or serial, so it
runs on a saved data file and in the tests.

At each calibration pose the arm reports its pulses and the camera measures tag 4 on the wrist:
its position, and its tilt, which is the direction of the gripper. The model predicts both from
the pulses: forward kinematics gives the wrist pitch axis (S4), the tag centre sits
TAG_ABOVE_WRIST_MM behind it along the gripper axis (above it when the gripper points down), and
the gripper pitch is the sum of the S2, S3 and S4 angles. The fit finds the joint angle offsets,
the upper arm and forearm lengths, optionally how much the shoulder and elbow sag under the
arm's weight, and a shift of the board, that make the predictions match the measurements.

Position across the table comes from where the tag appears in the image, followed along the
camera ray down to the predicted tag height. That keeps it independent of the tag's apparent
size, which only gives the height, much less precisely, so height errors count less.

What the tag position alone cannot tell apart: an S4 offset turns the gripper, which moves the
tag only 46 mm times the angle, almost the same way at every pose, much like a shift of the
board. The measured tilt pins the gripper pitch down directly. The priors in
config/calibration_config.py keep values the data cannot separate near the measured model, and
the fit reports pairs it cannot separate.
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
from robot.joint_calibration import load_calibrations
from robot.kinematics import LINKS, ArmKinematics, forward_kinematics, real_from_commanded
from vision.board import GRID_MM
from vision.camera import CameraModel, point_below


OFFSET_NAMES = ("S1 offset", "S2 offset", "S3 offset", "S4 offset")
LINK_NAMES = ("upper arm", "forearm")
SAG_NAMES = ("shoulder sag", "elbow sag")
BOARD_NAMES = ("board centre x", "board centre y")

DATA_VERSION = 1


@dataclass(frozen=True)
class BoardPlacement:
    center_arm_mm: tuple    # centre of the middle cell in the arm frame
    x_in_arm: tuple         # board x direction in the arm frame
    y_in_arm: tuple         # board y direction in the arm frame


@dataclass(frozen=True)
class PoseMeasurement:
    label: str
    pwm: tuple              # S1 to S5 pulses the arm was at
    tag_board_mm: tuple     # averaged tag centre from its pose: board x, board y, height above the paper
    pixel: tuple            # averaged tag centre in the image (u, v), or None
    spread_mm: tuple        # standard deviation of the kept samples: x, y, height
    samples: int            # samples kept after removing outliers
    validation: bool = False
    tag_axis: tuple = None  # gripper direction from the tag's tilt, wrist toward fingertips, as
                            # (board x, board y, up) unit vector, or None when not measured
    axis_spread_deg: float = None   # scatter of the per-frame directions


@dataclass(frozen=True)
class AveragedTag:
    board_mm: tuple         # board x, board y, height
    pixel: tuple            # u, v
    spread_mm: tuple        # standard deviation of x, y, height
    kept: int
    total: int
    axis: tuple = None      # averaged gripper direction, or None without tilt samples
    axis_spread_deg: float = None


@dataclass(frozen=True)
class Model:
    offsets_deg: tuple      # S1 to S5
    links_mm: tuple         # upper arm, forearm, tool
    board_shift_mm: tuple   # added to BOARD_CENTER_ARM_MM
    sag_deg_per_100mm: tuple    # shoulder, elbow


@dataclass(frozen=True)
class FitResult:
    names: tuple            # fitted parameters
    values: tuple           # fitted changes: degrees for offsets, mm for links and the board,
                            # degrees per 100 mm of reach for sag
    std_errors: tuple       # one standard deviation of each value
    offsets_deg: tuple      # S1 to S5 offsets for robot/kinematics.py
    links_mm: tuple         # upper arm, forearm, tool
    board_center_arm_mm: tuple
    errors_before: list     # per pose (dx, dy, dz), predicted minus measured, with the measured model
    errors_after: list      # the same with the fitted values
    correlated: list        # (name, name, correlation) of pairs the data barely separates
    iterations: int
    sag_deg_per_100mm: tuple = (0.0, 0.0)
    pitch_errors_before: list = None    # per pose, predicted minus measured gripper pitch, or None
    pitch_errors_after: list = None


def current_board_placement():
    """The board placement configured in config/vision_config.py."""
    return BoardPlacement(tuple(vision_config.BOARD_CENTER_ARM_MM), tuple(vision_config.BOARD_X_IN_ARM),
                          tuple(vision_config.BOARD_Y_IN_ARM))


def board_point_to_arm(placement, x, y):
    """Board point (mm) to the arm frame, like vision.board.board_to_arm but for any placement."""

    # Offset from the board centre, turned into the arm's axes
    dx = x - GRID_MM / 2
    dy = y - GRID_MM / 2
    arm_x = placement.center_arm_mm[0] + dx * placement.x_in_arm[0] + dy * placement.y_in_arm[0]
    arm_y = placement.center_arm_mm[1] + dx * placement.x_in_arm[1] + dy * placement.y_in_arm[1]
    return arm_x, arm_y


def board_direction_to_arm(placement, direction):
    """A (board x, board y, up) direction in the arm frame (x, y, z). Only turns, no shift."""

    arm_x = direction[0] * placement.x_in_arm[0] + direction[1] * placement.y_in_arm[0]
    arm_y = direction[0] * placement.x_in_arm[1] + direction[1] * placement.y_in_arm[1]
    return arm_x, arm_y, direction[2]


# Step 1: what the camera sees

def tag_center_pixel(corners):
    """Image position of the tag centre: where its diagonals cross. Unlike the mean of the
    corners, this is exact for a square seen in perspective."""

    p0 = corners[0]
    p1 = corners[1]
    p2 = corners[2]
    p3 = corners[3]

    # Solve p0 + s (p2 - p0) = p1 + t (p3 - p1) for s
    d1x = float(p2[0] - p0[0])
    d1y = float(p2[1] - p0[1])
    d2x = float(p3[0] - p1[0])
    d2y = float(p3[1] - p1[1])
    denominator = d1x * d2y - d1y * d2x
    if abs(denominator) < 1e-9:
        # Degenerate corners, so fall back to their mean
        u = float(p0[0] + p1[0] + p2[0] + p3[0]) / 4.0
        v = float(p0[1] + p1[1] + p2[1] + p3[1]) / 4.0
        return u, v
    ex = float(p1[0] - p0[0])
    ey = float(p1[1] - p0[1])
    s = (ex * d2y - ey * d2x) / denominator
    return float(p0[0]) + s * d1x, float(p0[1]) + s * d1y


def angle_between_deg(first, second):
    """Angle between two unit vectors, in degrees."""

    cosine = first[0] * second[0] + first[1] * second[1] + first[2] * second[2]
    if cosine > 1.0:
        cosine = 1.0
    if cosine < -1.0:
        cosine = -1.0
    return math.degrees(math.acos(cosine))


def unit(vector):
    length = math.sqrt(vector[0]**2 + vector[1]**2 + vector[2]**2)
    return (vector[0] / length, vector[1] / length, vector[2] / length)


def average_samples(samples):
    """Robust average of one pose's tag samples. Each sample is (board x, board y, height, u, v),
    optionally followed by the gripper direction (dx, dy, dz) from the tag's tilt. Samples far
    from the median are dropped, and so are directions far from the median direction, because
    a small tag seen almost face on sometimes gives the mirrored tilt. Returns an AveragedTag, or
    None without samples."""

    if len(samples) == 0:
        return None

    array = np.array(samples, dtype=float)
    median = np.median(array, axis=0)
    with_axis = array.shape[1] >= 8
    median_axis = None
    if with_axis:
        median_axis = unit((median[5], median[6], median[7]))

    kept = []
    for sample in array:
        dx = sample[0] - median[0]
        dy = sample[1] - median[1]
        distance = math.sqrt(dx**2 + dy**2)
        height_difference = abs(sample[2] - median[2])
        if distance > cal.OUTLIER_MM or height_difference > cal.HEIGHT_OUTLIER_MM:
            continue
        if with_axis and angle_between_deg(unit((sample[5], sample[6], sample[7])), median_axis) > cal.AXIS_OUTLIER_DEG:
            continue
        kept.append(sample)
    if len(kept) == 0:
        return None

    kept = np.array(kept)
    mean = kept.mean(axis=0)
    spread = kept.std(axis=0)
    axis = None
    axis_spread = None
    if with_axis:
        axis = unit((mean[5], mean[6], mean[7]))
        total = 0.0
        for sample in kept:
            total = total + angle_between_deg(unit((sample[5], sample[6], sample[7])), axis)**2
        axis_spread = math.sqrt(total / len(kept))
    return AveragedTag((float(mean[0]), float(mean[1]), float(mean[2])), (float(mean[3]), float(mean[4])),
                       (float(spread[0]), float(spread[1]), float(spread[2])), len(kept), len(samples),
                       axis, axis_spread)


# Step 2: what the model predicts

def predict_tag(angles_deg, links=LINKS):
    """Tag centre in the arm frame for the given (real) kinematic angles S1 to S5 and links."""

    pose = forward_kinematics(angles_deg, links)
    yaw = math.radians(angles_deg[0])
    pitch = math.radians(pose.pitch_deg)

    # Unit vector along the gripper, from the wrist toward the fingertips
    axis_x = math.cos(pitch) * math.cos(yaw)
    axis_y = math.cos(pitch) * math.sin(yaw)
    axis_z = math.sin(pitch)

    wrist = pose.joints["S4"]
    return (wrist[0] - cal.TAG_ABOVE_WRIST_MM * axis_x,
            wrist[1] - cal.TAG_ABOVE_WRIST_MM * axis_y,
            wrist[2] - cal.TAG_ABOVE_WRIST_MM * axis_z)


def measured_tag_arm(measurement, camera, placement, board_shift, height_mm):
    """Measured tag centre in the arm frame. Across the table it is where the camera ray through
    the tag's pixel reaches height_mm, when the pixel and camera are known. The height is the
    one measured from the tag's apparent size."""

    if camera is not None and measurement.pixel is not None:
        board_x, board_y = point_below(camera, measurement.pixel[0], measurement.pixel[1], height_mm)
    else:
        board_x = measurement.tag_board_mm[0]
        board_y = measurement.tag_board_mm[1]

    arm_x, arm_y = board_point_to_arm(placement, board_x, board_y)
    return arm_x + board_shift[0], arm_y + board_shift[1], measurement.tag_board_mm[2]


def measured_pitch_deg(measurement, placement, yaw_deg):
    """Gripper pitch from the tag's tilt, in the arm's vertical plane at base angle yaw_deg, or
    None when the tilt was not measured. -90 is straight down, above -90 the tip points away
    from the base."""

    if measurement.tag_axis is None:
        return None
    return direction_pitch_deg(placement, measurement.tag_axis, yaw_deg)


def direction_pitch_deg(placement, direction, yaw_deg):
    """Pitch of a gripper direction (board x, board y, up) in the arm's vertical plane at base
    angle yaw_deg. -90 is straight down, above -90 the tip points away from the base."""

    axis_x, axis_y, axis_z = board_direction_to_arm(placement, direction)
    yaw = math.radians(yaw_deg)
    outward = axis_x * math.cos(yaw) + axis_y * math.sin(yaw)
    return math.degrees(math.atan2(axis_z, outward))


# Step 3: the least-squares problem

class FitProblem:
    """Errors between predicted and measured tag positions and tilts for a set of fitted values.
    raw_angles are the kinematic angles of each measurement's pulses without any correction."""

    def __init__(self, measurements, raw_angles, camera, placement, fit_links, fit_board, fit_sag=False,
                 use_tilt=True):
        self.measurements = list(measurements)
        self.raw_angles = list(raw_angles)
        self.camera = camera
        self.placement = placement
        self.use_tilt = use_tilt
        names = list(OFFSET_NAMES)
        if fit_links:
            names.extend(LINK_NAMES)
        if fit_sag:
            names.extend(SAG_NAMES)
        if fit_board:
            names.extend(BOARD_NAMES)
        self.names = tuple(names)

    def unpack(self, values):
        """Fitted values as a Model."""

        found = {}
        for name, value in zip(self.names, values):
            found[name] = float(value)

        offsets = []
        for name in OFFSET_NAMES:
            offsets.append(found.get(name, 0.0))
        # The roll does not move the tag centre, so its offset stays zero
        offsets.append(0.0)

        upper = LINKS[0] + found.get(LINK_NAMES[0], 0.0)
        forearm = LINKS[1] + found.get(LINK_NAMES[1], 0.0)
        links = (upper, forearm, LINKS[2])

        shift = (found.get(BOARD_NAMES[0], 0.0), found.get(BOARD_NAMES[1], 0.0))
        sag = (found.get(SAG_NAMES[0], 0.0), found.get(SAG_NAMES[1], 0.0))
        return Model(tuple(offsets), links, shift, sag)

    def real_angles(self, model):
        """The angles each pose really had under this model: offsets added, then the sag."""

        angles = []
        for raw in self.raw_angles:
            commanded = []
            for angle, offset in zip(raw, model.offsets_deg):
                commanded.append(angle + offset)
            angles.append(real_from_commanded(commanded, model.sag_deg_per_100mm, model.links_mm))
        return angles

    def pose_errors(self, values):
        """Predicted minus measured tag position for every pose, in mm, unweighted."""

        model = self.unpack(values)
        errors = []
        for measurement, angles in zip(self.measurements, self.real_angles(model)):
            predicted = predict_tag(angles, model.links_mm)
            measured = measured_tag_arm(measurement, self.camera, self.placement, model.board_shift_mm, predicted[2])
            errors.append((predicted[0] - measured[0], predicted[1] - measured[1], predicted[2] - measured[2]))
        return errors

    def pitch_errors(self, values):
        """Predicted minus measured gripper pitch for every pose in degrees, None where the tilt
        was not measured."""

        model = self.unpack(values)
        errors = []
        for measurement, angles in zip(self.measurements, self.real_angles(model)):
            measured = measured_pitch_deg(measurement, self.placement, angles[0])
            if measured is None:
                errors.append(None)
                continue
            predicted = angles[1] + angles[2] + angles[3]
            errors.append(math.remainder(predicted - measured, 360.0))
        return errors

    def prior_scale(self, name):
        """One standard deviation of the prior for a fitted value."""
        if name in OFFSET_NAMES:
            return cal.OFFSET_PRIOR_DEG
        if name in LINK_NAMES:
            return cal.LINK_PRIOR_MM
        if name in SAG_NAMES:
            return cal.SAG_PRIOR_DEG_PER_100MM
        return cal.BOARD_PRIOR_MM

    def data_residuals(self, values):
        """Weighted errors divided by the measurement noise: x, y, height for every pose, then
        the pitch of every pose whose tilt was measured."""

        residuals = []
        for dx, dy, dz in self.pose_errors(values):
            residuals.append(dx / cal.MEASUREMENT_NOISE_MM)
            residuals.append(dy / cal.MEASUREMENT_NOISE_MM)
            residuals.append(cal.HEIGHT_WEIGHT * dz / cal.MEASUREMENT_NOISE_MM)
        if self.use_tilt:
            for error in self.pitch_errors(values):
                if error is not None:
                    residuals.append(error / cal.PITCH_NOISE_DEG)
        return residuals

    def residuals(self, values):
        """The data residuals followed by the priors."""

        residuals = self.data_residuals(values)
        for name, value in zip(self.names, values):
            residuals.append(value / self.prior_scale(name))
        return np.array(residuals)

    def jacobian(self, values):
        """Numerical derivatives of the residuals, by central differences."""

        columns = []
        for index in range(len(values)):
            forward = np.array(values, dtype=float)
            backward = np.array(values, dtype=float)
            forward[index] = forward[index] + cal.FIT_STEP
            backward[index] = backward[index] - cal.FIT_STEP
            difference = self.residuals(forward) - self.residuals(backward)
            columns.append(difference / (2.0 * cal.FIT_STEP))
        return np.column_stack(columns)


def rms_xy(errors):
    """Root mean square of the position error across the table."""
    if len(errors) == 0:
        return 0.0
    total = 0.0
    for dx, dy, dz in errors:
        total = total + dx**2 + dy**2
    return math.sqrt(total / len(errors))


def rms_height(errors):
    """Root mean square of the height error."""
    if len(errors) == 0:
        return 0.0
    total = 0.0
    for dx, dy, dz in errors:
        total = total + dz**2
    return math.sqrt(total / len(errors))


def rms_pitch(errors):
    """Root mean square of the measured pitch errors, or None if no tilt was measured."""
    total = 0.0
    count = 0
    for error in errors:
        if error is not None:
            total = total + error**2
            count = count + 1
    if count == 0:
        return None
    return math.sqrt(total / count)


def solve(problem):
    """Levenberg-Marquardt from the measured model. Returns (values, J at the solution, iterations)."""

    values = np.zeros(len(problem.names))
    residuals = problem.residuals(values)
    cost = float(residuals @ residuals)
    damping = cal.FIT_DAMPING
    iterations = 0

    for iteration in range(cal.FIT_ITERATIONS):
        iterations = iteration + 1
        jacobian = problem.jacobian(values)
        normal = jacobian.T @ jacobian
        gradient = jacobian.T @ residuals

        # Damping scaled by the diagonal keeps the step sensible for degrees and mm alike
        damped = normal + damping * np.diag(np.diag(normal))
        step = np.linalg.solve(damped, -gradient)

        trial = values + step
        trial_residuals = problem.residuals(trial)
        trial_cost = float(trial_residuals @ trial_residuals)
        if trial_cost < cost:
            values = trial
            residuals = trial_residuals
            cost = trial_cost
            damping = damping / 10.0
            if float(np.linalg.norm(step)) < cal.FIT_TOLERANCE:
                break
        else:
            damping = damping * 10.0
            if damping > 1e12:
                break

    return values, problem.jacobian(values), iterations


def fit_statistics(problem, values, jacobian):
    """(one standard deviation of each fitted value, [(name, name, correlation)] of pairs the
    data barely separates). The residuals are already divided by the expected noise, so the
    covariance is the inverse of JᵀJ, scaled up when the errors left are larger than expected."""

    covariance = np.linalg.inv(jacobian.T @ jacobian)
    data_residuals = np.array(problem.data_residuals(values))
    freedom = len(data_residuals) - len(problem.names)
    if freedom > 0:
        scale = float(data_residuals @ data_residuals) / freedom
        if scale > 1.0:
            covariance = covariance * scale

    std_errors = []
    for index in range(len(problem.names)):
        std_errors.append(math.sqrt(max(float(covariance[index][index]), 0.0)))

    correlated = []
    for first in range(len(problem.names)):
        for second in range(first + 1, len(problem.names)):
            product = std_errors[first] * std_errors[second]
            if product <= 0.0:
                continue
            correlation = float(covariance[first][second]) / product
            if abs(correlation) > cal.CORRELATION_WARN:
                correlated.append((problem.names[first], problem.names[second], correlation))
    return std_errors, correlated


def uncorrected_angles(pwm_list):
    """Kinematic angles of each set of S1 to S5 pulses from the calibration curves alone, without
    any correction. The firmware limits do not matter here, so they are left open."""

    limits = {}
    for joint in geom.JOINTS:
        limits[joint] = (float("-inf"), float("inf"))
    kinematics = ArmKinematics(load_calibrations(), limits)

    angles = []
    for pwm in pwm_list:
        angles.append(kinematics.pwm_to_angles(pwm))
    return angles


def fit_correction(measurements, raw_angles, camera, placement, fit_links=True, fit_board=True, fit_sag=False,
                   use_tilt=True):
    """Fit the correction to the measurements (validation poses are left out). Returns a FitResult."""

    used = []
    used_angles = []
    for measurement, angles in zip(measurements, raw_angles):
        if not measurement.validation:
            used.append(measurement)
            used_angles.append(angles)

    problem = FitProblem(used, used_angles, camera, placement, fit_links, fit_board, fit_sag, use_tilt)
    zeros = np.zeros(len(problem.names))
    data_count = len(problem.data_residuals(zeros))
    if data_count <= len(problem.names):
        raise ValueError("{} poses cannot determine {} values. Measure more poses.".format(
            len(used), len(problem.names)))

    values, jacobian, iterations = solve(problem)
    std_errors, correlated = fit_statistics(problem, values, jacobian)

    model = problem.unpack(values)
    center = (placement.center_arm_mm[0] + model.board_shift_mm[0], placement.center_arm_mm[1] + model.board_shift_mm[1])

    rounded = []
    for value in values:
        rounded.append(float(value))
    return FitResult(problem.names, tuple(rounded), tuple(std_errors), model.offsets_deg, model.links_mm, center,
                     problem.pose_errors(zeros), problem.pose_errors(values), correlated, iterations,
                     model.sag_deg_per_100mm, problem.pitch_errors(zeros), problem.pitch_errors(values))


def errors_with_correction(measurements, raw_angles, camera, placement, correction):
    """Predicted minus measured tag positions (mm) and gripper pitches (degrees, None where not
    measured) using a KinematicCorrection, for example on the validation poses. placement is the
    board placement the measurements were converted with."""

    problem = FitProblem(measurements, raw_angles, camera, placement, True, True, True)
    values = []
    for index in range(4):
        values.append(correction.joint_offsets_deg[index])
    values.append(correction.links_mm[0] - LINKS[0])
    values.append(correction.links_mm[1] - LINKS[1])
    values.append(correction.sag_deg_per_100mm[0])
    values.append(correction.sag_deg_per_100mm[1])
    values.append(correction.board_center_arm_mm[0] - placement.center_arm_mm[0])
    values.append(correction.board_center_arm_mm[1] - placement.center_arm_mm[1])
    return problem.pose_errors(values), problem.pitch_errors(values)


# Step 4: the raw data file

def camera_to_dict(camera):
    if camera is None:
        return None
    return {
        "matrix": camera.matrix.tolist(),
        "rotation": camera.rotation.tolist(),
        "translation": camera.translation.tolist(),
        "position": camera.position.tolist(),
    }


def camera_from_dict(data):
    if data is None:
        return None
    return CameraModel(np.array(data["matrix"], dtype=float), np.array(data["rotation"], dtype=float),
                       np.array(data["translation"], dtype=float), np.array(data["position"], dtype=float))


def save_run(path, camera, placement, measurements, created):
    """Write the raw measurements of one run, so the fit can be repeated offline with --fit-only.
    Written through a temporary file, so a crash cannot leave half a file."""

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    poses = []
    for measurement in measurements:
        pixel = None
        if measurement.pixel is not None:
            pixel = list(measurement.pixel)
        tag_axis = None
        if measurement.tag_axis is not None:
            tag_axis = list(measurement.tag_axis)
        poses.append({
            "label": measurement.label,
            "pwm": list(measurement.pwm),
            "tag_board_mm": list(measurement.tag_board_mm),
            "pixel": pixel,
            "spread_mm": list(measurement.spread_mm),
            "samples": measurement.samples,
            "validation": measurement.validation,
            "tag_axis": tag_axis,
            "axis_spread_deg": measurement.axis_spread_deg,
        })
    # The references the pulses were interpreted with, for the record
    references = {}
    for joint in geom.JOINTS:
        references[str(joint)] = geom.REFERENCE_PWM[joint]

    data = {
        "version": DATA_VERSION,
        "created": created,
        "tag_above_wrist_mm": cal.TAG_ABOVE_WRIST_MM,
        "reference_pwm": references,
        "board_placement": {
            "center_arm_mm": list(placement.center_arm_mm),
            "x_in_arm": list(placement.x_in_arm),
            "y_in_arm": list(placement.y_in_arm),
        },
        "camera": camera_to_dict(camera),
        "poses": poses,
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


def load_run(path):
    """Read a run saved by save_run. Returns (camera, placement, measurements, data)."""

    with open(path, encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, dict) or data.get("version") != DATA_VERSION:
        raise ValueError("Invalid calibration data file " + str(path))

    board = data["board_placement"]
    placement = BoardPlacement(tuple(board["center_arm_mm"]), tuple(board["x_in_arm"]), tuple(board["y_in_arm"]))
    measurements = []
    for pose in data["poses"]:
        pixel = None
        if pose.get("pixel") is not None:
            pixel = tuple(pose["pixel"])
        tag_axis = None
        if pose.get("tag_axis") is not None:
            tag_axis = tuple(pose["tag_axis"])
        measurements.append(PoseMeasurement(pose["label"], tuple(pose["pwm"]), tuple(pose["tag_board_mm"]), pixel,
                                            tuple(pose["spread_mm"]), pose["samples"], pose.get("validation", False),
                                            tag_axis, pose.get("axis_spread_deg")))
    return camera_from_dict(data.get("camera")), placement, measurements, data
