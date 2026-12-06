"""Camera position from the board tags, and the 3D position of the effector from the gripper tag.

The lens is treated as distortion-free with its centre in the middle of the image. The focal
length is scaled until the camera height matches CAMERA_HEIGHT_MM, so no checkerboard is needed.
"""

from dataclasses import dataclass
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np

from config import vision_config as cfg
from vision.board import GRID_MM, board_tag_points


EFFECTOR_CALIBRATION_PATH = Path(__file__).resolve().parents[1] / "config" / cfg.EFFECTOR_CALIBRATION_FILE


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


def estimate_camera(board_tags, layout, frame_width, frame_height):
    """Where the camera is relative to the board, from the visible board tags, or None."""

    board_points, image_points, used_ids = board_tag_points(board_tags, layout)
    if len(used_ids) < cfg.MIN_BOARD_TAGS:
        return None
    return camera_from_paper_points(board_points, image_points, frame_width, frame_height)


def camera_from_paper_points(board_points, image_points, frame_width, frame_height):
    """Camera from points on the paper (board mm, height 0) and their pixels, with the focal
    length scaled until the camera height is CAMERA_HEIGHT_MM. Returns a CameraModel or None."""

    # The points lie on the paper, at height 0
    object_array = []
    for point in board_points:
        object_array.append([point[0], point[1], 0.0])
    object_array = np.array(object_array, dtype=np.float64)
    image_array = np.array(image_points, dtype=np.float64)

    center_u = frame_width / 2.0
    center_v = frame_height / 2.0

    # Starting guess for the focal length in pixels
    focal = float(frame_width)

    for attempt in range(6):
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
        if abs(height - cfg.CAMERA_HEIGHT_MM) < 1.0:
            break
        focal = focal * cfg.CAMERA_HEIGHT_MM / height

    return CameraModel(matrix, rotation, translation, position)


def rescale_camera(camera, factor):
    """The camera estimate_camera would have found with every board mm of the layout multiplied by
    factor, for example after a layout made with the wrong cell size. Points on the paper keep
    their pixels, and the height is again CAMERA_HEIGHT_MM."""

    frame_width = 2.0 * float(camera.matrix[0][2])
    frame_height = 2.0 * float(camera.matrix[1][2])

    # Step 1: a 4 x 4 grid of paper points over the old grid, and where the old camera saw them
    old_grid_mm = GRID_MM / factor
    board_points = []
    image_points = []
    for i in range(4):
        for j in range(4):
            x = old_grid_mm * i / 3.0
            y = old_grid_mm * j / 3.0
            image_points.append(project_board_point(camera, x, y, 0.0))
            board_points.append((x * factor, y * factor))

    # Step 2: the same pixels with the scaled board points
    return camera_from_paper_points(board_points, image_points, frame_width, frame_height)


def tag_corner_points():
    """The gripper tag's corners in its own frame (mm), in the order ArUco reports them."""

    half = cfg.GRIPPER_TAG_MM / 2.0
    return np.array([[-half, half, 0.0],
                     [half, half, 0.0],
                     [half, -half, 0.0],
                     [-half, -half, 0.0]])


def tag_corner_pixels(camera, center, rotation):
    """Pixels of the gripper tag's corners for a tag pose (centre 3x1 and rotation in board axes,
    as tag_pose_board returns them). A 4x2 array."""

    pixels = []
    for corner in tag_corner_points():
        point_board = center + rotation @ corner.reshape(3, 1)
        point_camera = camera.rotation @ point_board + camera.translation
        pixel = camera.matrix @ point_camera
        pixels.append([pixel[0][0] / pixel[2][0], pixel[1][0] / pixel[2][0]])
    return np.array(pixels)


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


def tag_pose_board(camera, tag_corners):
    """Full pose of the gripper tag from its known size (GRIPPER_TAG_MM): (centre as a 3x1 array
    in board axes, 3x3 rotation from the tag's own axes to board axes), or None. The tag's x axis
    points to its right edge, y to its top edge, and z out of its face, toward the camera."""

    # Tag corners in the tag's own frame, in the order ArUco reports them
    tag_points = tag_corner_points()

    # A small square seen almost face on fits two tilts nearly equally well, mirrored about the
    # line of sight. IPPE returns both, best fit first.
    count, rotation_vectors, translations, errors = cv2.solvePnPGeneric(
        tag_points, tag_corners.astype(np.float64), camera.matrix, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
    if count == 0:
        return None

    candidates = []
    for index in range(count):
        # Camera axes -> board axes: R^T * (p - t), and the tag's axes turned the same way
        center = camera.rotation.T @ (translations[index] - camera.translation)
        tag_rotation, jacobian = cv2.Rodrigues(rotation_vectors[index])
        candidates.append((center, camera.rotation.T @ tag_rotation))

    # The best fit wins unless it tilts the gripper further than it can really be, in which case
    # the mirrored solution is the true one
    for center, rotation in candidates:
        if gripper_tilt_deg(camera, rotation) <= cfg.MAX_GRIPPER_TILT_DEG:
            return center, rotation
    return candidates[0]


def gripper_tilt_deg(camera, rotation):
    """Angle between the gripper axis and straight down, for a tag rotation in board axes. The
    gripper points away from the tag's face, so straight down means the face looks straight up."""

    # Up component of the tag's z axis: the board z axis points into or out of the table
    # depending on the camera, and up_sign turns it so that positive is up
    cosine = camera.up_sign * float(rotation[2][2])
    if cosine > 1.0:
        cosine = 1.0
    if cosine < -1.0:
        cosine = -1.0
    return math.degrees(math.acos(cosine))


def gripper_tag_pose(camera, tag_corners):
    """3D centre of the gripper tag in board mm and the direction the gripper points. Returns
    (centre as a 3x1 array in board axes, direction) or None. The direction is a unit vector
    (board x, board y, up) from the wrist toward the fingertips, assuming the tag lies flat on
    the wrist, square to the gripper axis."""

    pose = tag_pose_board(camera, tag_corners)
    if pose is None:
        return None
    center, rotation = pose

    # The tag's z axis points out of its face, toward the camera. With the board z turned so
    # that positive is up, then reversed to point along the gripper.
    normal = rotation[:, 2]
    direction = (-float(normal[0]), -float(normal[1]), -camera.up_sign * float(normal[2]))
    return center, direction


def gripper_tag_position(camera, tag_corners):
    """3D centre of the gripper tag in board mm, from its known size (GRIPPER_TAG_MM)."""

    pose = gripper_tag_pose(camera, tag_corners)
    if pose is None:
        return None
    return pose[0]


@dataclass(frozen=True)
class EffectorCalibration:
    offset_mm: tuple        # effector position in the tag's axes (x, y, z), mm. The tag's z axis
                            # points out of its face, so the effector is at negative z.
    follow_tilt: bool       # True: the offset turns with the tag's full measured rotation, so a
                            # tilted gripper moves the effector sideways. False: only with the
                            # tag's heading, so the effector hangs straight below the tag.


def default_effector_calibration():
    """The effector before any fit: TAG_TO_EFFECTOR_MM behind the tag's face, along the gripper."""
    return EffectorCalibration((0.0, 0.0, -cfg.TAG_TO_EFFECTOR_MM), cfg.EFFECTOR_FOLLOWS_TAG_TILT)


def level_rotation(up_sign, rotation):
    """The tag rotation (board axes) with its tilt taken out: the face looks straight up and the
    tag keeps only its heading, the direction of its x axis across the table."""

    heading_x = float(rotation[0][0])
    heading_y = float(rotation[1][0])
    length = math.sqrt(heading_x**2 + heading_y**2)
    x_axis = np.array([heading_x / length, heading_y / length, 0.0])
    # Straight up in board axes, whose z points into or out of the table depending on the camera
    z_axis = np.array([0.0, 0.0, float(up_sign)])
    y_axis = np.cross(z_axis, x_axis)
    return np.column_stack([x_axis, y_axis, z_axis])


def effector_rotation(up_sign, rotation, follow_tilt):
    """The rotation the effector offset turns with: the tag's full rotation, or only its heading."""
    if follow_tilt:
        return rotation
    return level_rotation(up_sign, rotation)


def effector_point_board(up_sign, center, rotation, calibration):
    """Effector in board axes (3x1) from the tag pose (centre 3x1 and rotation, board axes)."""

    offset = np.array([[calibration.offset_mm[0]], [calibration.offset_mm[1]], [calibration.offset_mm[2]]])
    return center + effector_rotation(up_sign, rotation, calibration.follow_tilt) @ offset


def locate_effector(camera, tag_corners, calibration=None):
    """Middle of the effector from the tag's pose. calibration is an EffectorCalibration from
    scripts/teach_points.py, or None for TAG_TO_EFFECTOR_MM along the gripper axis the tag's tilt
    shows. Returns an Effector, or None if the tag pose cannot be found."""

    if calibration is None:
        calibration = default_effector_calibration()
    pose = tag_pose_board(camera, tag_corners)
    if pose is None:
        return None

    return effector_from_point(camera, effector_point_board(camera.up_sign, pose[0], pose[1], calibration))


def effector_from_point(camera, point):
    """Effector (board x, board y, height above the paper, pixel) from a 3x1 point in board axes."""

    board_x = float(point[0][0])
    board_y = float(point[1][0])
    height = camera.up_sign * float(point[2][0])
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


def load_effector_calibration(path=EFFECTOR_CALIBRATION_PATH):
    """The EffectorCalibration fitted by scripts/teach_points.py, or None."""

    path = Path(path)
    if not path.exists():
        return None
    with open(path, encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, dict) or data.get("version") != 1:
        raise ValueError("Invalid effector calibration file " + str(path))
    return EffectorCalibration(tuple(data["offset_mm"]), bool(data["follow_tilt"]))


def save_effector_calibration(calibration, rms_before_mm, rms_after_mm, data_file, path=EFFECTOR_CALIBRATION_PATH):
    """Write the fitted effector calibration through a temporary file, so a crash cannot leave half a file."""

    path = Path(path)
    data = {
        "version": 1,
        "offset_mm": list(calibration.offset_mm),
        "follow_tilt": calibration.follow_tilt,
        "rms_before_mm": rms_before_mm,
        "rms_after_mm": rms_after_mm,
        "data_file": str(data_file),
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
