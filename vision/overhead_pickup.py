"""Track an overhead piece and the gripper in the same fresh board frame."""

from dataclasses import dataclass
import math
from math import dist, isfinite

import numpy as np

from config import geometry_config as geom
from config import vision_config as cfg
from config.motion_config import HANDLE_TOP_MM, TRANSIT_MIN_Z_MM
from vision import board
from vision.camera import locate_effector_from_tag_pose, point_below, project_gripper_tag_to_height
from vision.pickup import colored_pieces


class GripperTagUnavailable(ValueError):
    """The current frame contains no decoded gripper tag."""


@dataclass(frozen=True)
class ApproachObservation:
    piece_xy: tuple[float, float] | None
    grip_xy: tuple[float, float]
    grip_height_mm: float
    grip_tilt_deg: float = 0.0


@dataclass(frozen=True)
class OverheadPiece:
    kind: str
    xy: tuple[float, float]
    cell: tuple[int, int] | None
    area_px: float


def observe_overhead_pieces(frame, tracker):
    tracker.update(frame)
    if not tracker.current_board:
        raise ValueError("Show the overhead board tags for a fresh board pose.")
    camera = tracker.camera()
    if camera is None:
        raise ValueError("Show the board tags in the overhead camera.")
    pieces = []
    for piece in colored_pieces(frame):
        xy = point_below(camera, *piece.pixel, HANDLE_TOP_MM)
        if all(isfinite(v) for v in xy):
            pieces.append(OverheadPiece(piece.kind, board.board_to_arm(*xy), board.cell_at_board(*xy), piece.area_px))
    return camera, pieces


def select_overhead_piece(pieces, kind, cell):
    matches = [piece for piece in pieces if piece.kind == kind and (cell is None or piece.cell == cell)]
    if len(matches) > 1:
        raise ValueError(f"Found {len(matches)} matching {kind} pieces. Select a cell or isolate one piece.")
    return matches[0] if matches else None


def observe_overhead_piece(frame, tracker, kind, cell):
    camera, pieces = observe_overhead_pieces(frame, tracker)
    target = select_overhead_piece(pieces, kind, cell)
    return camera, target.xy if target is not None else None


def visible_locked_piece_xy(locked, pieces, same_kind_count):
    """Ignore shifted centroids of occluded handles when checking whether the piece moved."""
    candidates = [piece for piece in pieces if piece.kind == locked.kind
                  and (same_kind_count == 1 or piece.cell == locked.cell)
                  and piece.area_px >= locked.area_px * cfg.APPROACH_VISIBLE_HANDLE_FRACTION]
    return candidates[0].xy if len(candidates) == 1 else None


def grip_point_from_arm_plane(x, y, offset_mm=geom.LATERAL_TCP_OFFSET_MM, *, yaw_deg=None):
    """The jaw centre from a point in the arm plane, in the arm frame (mm).

    Tag 4 sits on the arm centre line, so TAG_GRIP_OFFSET_MM gives a point in the arm plane. The
    jaws are offset_mm to the right of that plane, looking outward from the base. The arm plane
    passes through the base axis, so its heading is the direction of the point itself. This
    holds while the gripper is in front of the base. Inspect can supply the FK yaw directly."""

    heading = math.atan2(y, x) if yaw_deg is None else math.radians(yaw_deg)
    # The right-hand direction of the heading (cos h, sin h) is (sin h, -cos h)
    grip_x = x + offset_mm * math.sin(heading)
    grip_y = y - offset_mm * math.cos(heading)
    return grip_x, grip_y


def tag_to_tcp_distance_mm(gripper_pwm):
    """Interpolate the measured axial distance between the open and closed S6 pulses."""
    open_pwm, open_mm = cfg.TAG_TO_TCP_OPEN
    closed_pwm, closed_mm = cfg.TAG_TO_TCP_CLOSED
    fraction = max(0.0, min(1.0, (gripper_pwm - open_pwm) / (closed_pwm - open_pwm)))
    return open_mm + fraction * (closed_mm - open_mm)


def empirical_hover_tag_height_mm(tcp, pitch_deg, roll_deg, gripper_pwm):
    """Return the measured Tag 4 plane for a matching open Hover, allowing PWM rounding."""
    x, _, z = tcp
    if gripper_pwm != cfg.EMPIRICAL_OVERHEAD_OPEN[0] or not all(map(isfinite, tcp)):
        return None
    pose = (z, pitch_deg, roll_deg)
    if any(not isfinite(actual) or abs(actual - target) > 1.0
           for actual, target in zip(pose, cfg.EMPIRICAL_OVERHEAD_HOVER)):
        return None
    row_x, row_heights = zip(*sorted(cfg.EMPIRICAL_OVERHEAD_TAG_HEIGHT_BY_X_MM.items()))
    return float(np.interp(x, row_x, row_heights))


def estimate_tcp_from_tag_ray(camera, gripper_tag, *, closed_tcp_z_mm, yaw_deg, pitch_deg,
                              tag_to_tcp_mm, lateral_mm=geom.LATERAL_TCP_OFFSET_MM,
                              tag_height_mm=None, actual_pitch_deg=None):
    """Return TCP, tag height, and the tag center XY in the arm frame."""
    # The tag is fixed to the wrist. Opening the jaws moves TCP along the axis, not the tag.
    # A pitch-only override leaves the ray's height plane from the original FK estimate.
    if tag_height_mm is None:
        tag_height_mm = closed_tcp_z_mm - cfg.TAG_TO_TCP_CLOSED[1] * math.sin(math.radians(pitch_deg))
    if not isfinite(tag_height_mm) or tag_height_mm < 0:
        raise ValueError("Tag height above the board must be a finite, nonnegative number.")
    used_pitch = pitch_deg if actual_pitch_deg is None else actual_pitch_deg
    if not isfinite(used_pitch):
        raise ValueError("Gripper pitch must be finite.")
    yaw, pitch = map(math.radians, (yaw_deg, used_pitch))
    tag_xy = project_gripper_tag_to_height(camera, gripper_tag, tag_height_mm)
    if tag_xy is None or not all(isfinite(value) for value in tag_xy):
        raise ValueError("Tag 4 ray cannot intersect the estimated tag-height plane.")
    tag_x, tag_y = board.board_to_arm(*tag_xy)
    axial_xy = tag_to_tcp_mm * math.cos(pitch)
    x, y = grip_point_from_arm_plane(tag_x + axial_xy * math.cos(yaw), tag_y + axial_xy * math.sin(yaw),
                                    lateral_mm, yaw_deg=yaw_deg)
    return (x, y, tag_height_mm + tag_to_tcp_mm * math.sin(pitch)), tag_height_mm, (tag_x, tag_y)


def observe_approach(camera, piece_xy, gripper_tag, *, expected_z=None, commanded_yaw_pitch=None):
    if gripper_tag is None:
        raise GripperTagUnavailable("Gripper tag 4 could not be decoded in the overhead frame.")
    if expected_z is None:
        grip = locate_effector_from_tag_pose(camera, gripper_tag)
    else:
        tolerance = cfg.APPROACH_HEIGHT_TOLERANCE_MM
        min_height = max(TRANSIT_MIN_Z_MM, expected_z - tolerance)
        limits = (min_height, expected_z + tolerance, cfg.APPROACH_MAX_TAG_TILT_DEG)
        expected_normal = None
        if commanded_yaw_pitch is not None:
            yaw, pitch = map(math.radians, commanded_yaw_pitch)
            # The flat tag faces away from the jaws along the grip axis.
            nx = -math.cos(pitch) * math.cos(yaw)
            ny = -math.cos(pitch) * math.sin(yaw)
            board_x = nx * cfg.BOARD_X_IN_ARM[0] + ny * cfg.BOARD_X_IN_ARM[1]
            board_y = nx * cfg.BOARD_Y_IN_ARM[0] + ny * cfg.BOARD_Y_IN_ARM[1]
            expected_normal = (board_x, board_y, -camera.up_sign * math.sin(pitch))
        grip = locate_effector_from_tag_pose(camera, gripper_tag, hover_limits=limits,
                                             expected_normal=expected_normal)
    # The tag pose and TAG_GRIP_OFFSET_MM give the in-plane point. The sideways jaw offset is
    # added in the arm frame, so the tag's own axes do not need to be known.
    plane_x, plane_y = board.board_to_arm(grip.board_x, grip.board_y)
    grip_xy = grip_point_from_arm_plane(plane_x, plane_y)
    return ApproachObservation(piece_xy, grip_xy, grip.height_mm, grip.tilt_deg)


def approach_correction(observation, commanded_z, initial_target=None, *, expected_z=None,
                        stop_error_mm=cfg.APPROACH_MIN_ERROR_MM):
    """Move toward the saved target using the current overhead estimate of the jaws."""
    if observation.grip_tilt_deg > cfg.APPROACH_MAX_TAG_TILT_DEG:
        raise ValueError(
            f"Tag 4 shows {observation.grip_tilt_deg:.1f}° from vertical. "
            f"Overhead approach allows up to {cfg.APPROACH_MAX_TAG_TILT_DEG:g}°."
        )
    if expected_z is None:
        expected_z = commanded_z
    if (min(observation.grip_height_mm, commanded_z) < TRANSIT_MIN_Z_MM
            or abs(observation.grip_height_mm - expected_z) > cfg.APPROACH_HEIGHT_TOLERANCE_MM):
        raise ValueError(
            f"Overhead grip height {observation.grip_height_mm:.1f} mm disagrees with a safe hover "
            f"at expected physical height {expected_z:.1f} mm. Check the physical pose."
        )
    visible_piece = observation.piece_xy
    target_xy = initial_target if initial_target is not None else visible_piece
    if target_xy is None:
        raise ValueError("The overhead camera cannot see the selected piece. If it is already under the jaws, use Align XY.")
    if visible_piece is not None and dist(visible_piece, target_xy) > cfg.APPROACH_TARGET_DRIFT_MM:
        raise ValueError("The overhead target moved during the approach.")
    error = dist(target_xy, observation.grip_xy)
    if error <= stop_error_mm:
        return None
    gain = min(cfg.APPROACH_GAIN, cfg.APPROACH_STEP_MM / error)
    return tuple((target - current) * gain for target, current in zip(target_xy, observation.grip_xy))
