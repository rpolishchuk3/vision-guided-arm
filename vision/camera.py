"""Camera position from the board tags, and the 3D position of the effector from the gripper tag.

The pose functions expect distortion-free image points. With no calibrated matrix, the
principal point is assumed to be at image center and the focal length is estimated using
CAMERA_HEIGHT_MM.
"""

from dataclasses import dataclass
import logging
import math

import cv2
import numpy as np

from config import vision_config as cfg
from vision.board import board_tag_points


logger = logging.getLogger(__name__)


def undistort_overhead_frame(frame, calibration):
    """Keep the calibrated pixel coordinate system while correcting lens distortion."""
    height, width = frame.shape[:2]
    if (width, height) != calibration.frame_size:
        expected_width, expected_height = calibration.frame_size
        raise ValueError(f'Overhead frame is {width}x{height}, but lens calibration is '
                         f'{expected_width}x{expected_height}.')
    return cv2.undistort(frame, calibration.matrix, calibration.distortion)


@dataclass(frozen=True)
class CameraModel:
    matrix: np.ndarray          # 3x3 camera matrix (pixels)
    rotation: np.ndarray        # board axes -> camera axes
    translation: np.ndarray     # board origin in camera axes (mm)
    position: np.ndarray        # camera position in board mm

    @property
    def up_sign(self):
        """+1 or -1: the board z direction that points up toward the camera."""
        if self.position[2][0] < 0:
            return -1.0
        return 1.0


@dataclass(frozen=True)
class Effector:
    board_x: float              # board point under the middle of the effector (mm)
    board_y: float
    height_mm: float            # middle of the effector above the paper
    pixel: tuple                # where the middle of the effector appears in the image
    tilt_deg: float | None = None


def estimate_camera(board_tags, layout, frame_width, frame_height, *, calibrated_matrix=None):
    """Where the camera is relative to the board, from the visible board tags, or None."""

    board_points, image_points, used_ids = board_tag_points(board_tags, layout)
    if len(used_ids) < cfg.MIN_BOARD_TAGS:
        return None

    # Board tag corners lie on the paper, at height 0
    object_array = []
    for point in board_points:
        object_array.append([point[0], point[1], 0.0])
    object_array = np.array(object_array, dtype=np.float64)
    image_array = np.array(image_points, dtype=np.float64)

    center_u = frame_width / 2.0
    center_v = frame_height / 2.0

    # Starting guess for the focal length in pixels
    focal = float(frame_width)

    for attempt in range(1 if calibrated_matrix is not None else 6):
        matrix = calibrated_matrix
        if matrix is None:
            matrix = np.array([[focal, 0.0, center_u],
                               [0.0, focal, center_v],
                               [0.0, 0.0, 1.0]])

        ok, rotation_vector, translation = cv2.solvePnP(object_array, image_array, matrix, None)
        if not ok:
            return None

        # Camera position in board coordinates: -R^T * t
        rotation, jacobian = cv2.Rodrigues(rotation_vector)
        position = -rotation.T @ translation
        height = abs(float(position[2][0]))

        # The estimated height grows with the focal length, so scale it to the measured height
        if calibrated_matrix is not None or abs(height - cfg.CAMERA_HEIGHT_MM) < 1.0:
            break
        focal = focal * cfg.CAMERA_HEIGHT_MM / height

    return CameraModel(matrix, rotation, translation, position)


def project_board_point(camera, x, y, height_mm):
    """Pixel where a point height_mm above board point (x, y) appears."""

    point_board = np.array([[x], [y], [camera.up_sign * height_mm]])
    point_camera = camera.rotation @ point_board + camera.translation
    pixel = camera.matrix @ point_camera
    return float(pixel[0][0] / pixel[2][0]), float(pixel[1][0] / pixel[2][0])


def point_below(camera, u, v, height_mm):
    """A point seen at pixel (u, v) that is height_mm above the paper: the board point (mm)
    directly below it. Use this when the height is already known, for example from the arm."""

    # Camera ray through the pixel, first in camera axes, then in board axes
    ray_camera = np.linalg.inv(camera.matrix) @ np.array([[u], [v], [1.0]])
    ray_board = camera.rotation.T @ ray_camera

    # Follow the ray from the camera until it reaches that height
    plane_z = camera.up_sign * height_mm
    distance = (plane_z - camera.position[2][0]) / ray_board[2][0]
    x = camera.position[0][0] + distance * ray_board[0][0]
    y = camera.position[1][0] + distance * ray_board[1][0]
    return float(x), float(y)


def gripper_tag_points():
    # Tag corners in the tag's own frame, in the order ArUco reports them
    half = cfg.GRIPPER_TAG_MM / 2.0
    return np.array([[-half, half, 0.0], [half, half, 0.0], [half, -half, 0.0], [-half, -half, 0.0]])


def gripper_tag_position(camera, tag_corners):
    """3D centre of the gripper tag in board mm, from its known size (GRIPPER_TAG_MM)."""
    ok, rotation_vector, tag_center_camera = cv2.solvePnP(
        gripper_tag_points(), tag_corners.astype(np.float64), camera.matrix, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not ok:
        return None

    # Camera axes -> board axes: R^T * (p - t)
    return camera.rotation.T @ (tag_center_camera - camera.translation)


def locate_effector_from_tag_pose(camera, tag_corners):
    """Rotate the measured tag-to-grip offset by the observed tag orientation."""
    count, rotations, translations, errors = cv2.solvePnPGeneric(
        gripper_tag_points(), np.asarray(tag_corners, dtype=np.float64), camera.matrix, None,
        flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if not count:
        raise ValueError("Could not resolve tag 4's pose.")

    candidates = []
    offset = np.asarray(cfg.TAG_GRIP_OFFSET_MM, dtype=np.float64)
    for index, (rotation_vector, translation, error) in enumerate(zip(rotations, translations, errors.ravel()), 1):
        tag_rotation = cv2.Rodrigues(rotation_vector)[0]
        tag_center = translation.ravel()
        normal = tag_rotation[:, 2]
        logger.debug('Tag 4 pose %d reprojection error %.3f px (limit %.3f px).',
                     index, error, cfg.GRIPPER_TAG_MAX_REPROJECTION_PX)
        if not math.isfinite(error) or error > cfg.GRIPPER_TAG_MAX_REPROJECTION_PX:
            continue
        if tag_center[2] <= 0 or np.dot(normal, tag_center) >= 0:
            logger.debug('Tag 4 pose %d has invalid depth or faces away from the camera.', index)
            continue
        board_normal = camera.rotation.T @ normal
        tilt = math.degrees(math.acos(float(np.clip(camera.up_sign * board_normal[2], -1, 1))))
        grip_camera = tag_center + tag_rotation @ offset
        grip_board = camera.rotation.T @ (grip_camera - camera.translation.ravel())
        if grip_camera[2] <= 0 or not np.isfinite(grip_board).all() or not math.isfinite(tilt):
            logger.debug('Tag 4 pose %d has invalid grip-point depth, position, or tilt.', index)
            continue
        logger.debug('Tag 4 pose %d grip (board X, board Y, height above board) %s mm, tilt %.2f°.',
                     index, np.round([*grip_board[:2], camera.up_sign * grip_board[2]], 2), tilt)
        candidates.append((float(error), grip_board, tilt))
    if not candidates:
        raise ValueError("Tag 4 pose is unreliable. Keep the whole tag sharp and visible.")

    candidates.sort(key=lambda candidate: candidate[0])
    best_error, grip_board, tilt = candidates[0]
    for error, alternate, _ in candidates[1:]:
        error_gap = error - best_error
        separation = math.dist(grip_board, alternate)
        if error_gap <= cfg.GRIPPER_TAG_AMBIGUITY_PX and separation > cfg.GRIPPER_TAG_AMBIGUITY_MM:
            raise ValueError(f'Tag 4 orientation is ambiguous. Candidate errors differ by {error_gap:.3f} px '
                             f'(ambiguity threshold {cfg.GRIPPER_TAG_AMBIGUITY_PX:.3f} px) and grip points differ '
                             f'by {separation:.1f} mm (limit {cfg.GRIPPER_TAG_AMBIGUITY_MM:.1f} mm).')

    x, y, z = map(float, grip_board)
    height = camera.up_sign * z
    return Effector(x, y, height, project_board_point(camera, x, y, height), tilt)


def locate_effector(camera, tag_corners):
    """Middle of the effector, assuming the gripper points straight down: TAG_TO_EFFECTOR_MM
    below the gripper tag. Returns an Effector, or None if the tag pose cannot be found."""

    tag = gripper_tag_position(camera, tag_corners)
    if tag is None:
        return None

    board_x = float(tag[0][0])
    board_y = float(tag[1][0])
    tag_height = camera.up_sign * float(tag[2][0])

    # Straight down from the tag to the middle of the effector
    height = tag_height - cfg.TAG_TO_EFFECTOR_MM
    pixel = project_board_point(camera, board_x, board_y, height)

    return Effector(board_x, board_y, height, pixel)


def locate_effector_at_height(camera, tag_corners, height_mm):
    """Use wrist height to intersect the overhead gripper-tag ray."""
    # The diagonals intersect at the projected centre even under perspective.
    corners = np.column_stack((tag_corners, np.ones(4)))
    center = np.cross(np.cross(corners[0], corners[2]), np.cross(corners[1], corners[3]))
    if abs(center[2]) < 1e-9:
        return None

    tag_height = height_mm + cfg.TAG_TO_EFFECTOR_MM
    if tag_height >= abs(camera.position[2, 0]):
        return None
    u, v = center[:2] / center[2]
    ray = camera.rotation.T @ np.linalg.solve(camera.matrix, [u, v, 1.0])
    if camera.up_sign * ray[2] >= -1e-9:
        return None

    x, y = point_below(camera, u, v, tag_height)
    pixel = project_board_point(camera, x, y, height_mm)
    return Effector(x, y, height_mm, pixel)
