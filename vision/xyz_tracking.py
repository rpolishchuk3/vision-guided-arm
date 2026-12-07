"""Measure settled grip XYZ from the calibrated overhead camera and tag 4."""

import cv2
import numpy as np

from config import vision_config as vision_cfg
from config import xyz_servo_config as cfg
from vision.board import board_tag_points, board_to_arm, load_layout
from vision.camera import estimate_camera, locate_effector_from_tag_pose, project_board_point
from vision.markers import BOARD_TAG_IDS, board_tags_only, create_detector, detect_tags


def grip_xyz(effector):
    """Convert board-relative millimeters to arm-frame millimeters."""
    x, y = board_to_arm(effector.board_x, effector.board_y)
    return np.array((x, y, effector.height_mm + cfg.BOARD_SURFACE_Z_MM))


class OverheadXYZ:
    def __init__(self, source, calibration, *, compensate=cfg.COMPENSATE_WRIST):
        self.source = source
        self.calibration = calibration
        self.compensate = compensate
        self.detector = create_detector()
        self.layout = load_layout()
        self.board_reference = None

    def measure(self):
        try:
            return self._measure()
        except SystemExit as exc:
            raise ValueError(str(exc)) from exc

    def _measure(self):
        for _ in range(cfg.DISCARD_FRAMES):
            self.source.read()
        positions = []
        for _ in range(cfg.MEASUREMENT_FRAMES):
            frame = self.source.read()
            height, width = frame.shape[:2]
            lens = self.calibration
            if (width, height) != lens.frame_size:
                raise ValueError('Overhead frame size does not match the lens calibration.')
            image = cv2.undistort(frame, lens.matrix, lens.distortion)
            tags = detect_tags(self.detector, image)
            if not all(tag in tags for tag in BOARD_TAG_IDS) or vision_cfg.GRIPPER_TAG_ID not in tags:
                continue
            board_corners = np.concatenate([tags[tag] for tag in BOARD_TAG_IDS])
            if self.board_reference is None:
                self.board_reference = board_corners
            elif np.max(np.linalg.norm(board_corners - self.board_reference, axis=1)) > vision_cfg.BOARD_MOVED_PX:
                raise ValueError('The board or overhead camera moved during the XYZ run.')
            board_tags = board_tags_only(tags)
            camera = estimate_camera(board_tags, self.layout, width, height, calibrated_matrix=lens.matrix)
            if camera is None:
                continue
            board_points, pixels, used_ids = board_tag_points(board_tags, self.layout)
            if len(used_ids) != len(BOARD_TAG_IDS):
                continue
            projected = np.asarray([project_board_point(camera, x, y, 0.0) for x, y in board_points])
            if np.max(np.linalg.norm(projected - pixels, axis=1)) > vision_cfg.MAX_REPROJECTION_PX:
                continue
            try:
                effector = locate_effector_from_tag_pose(camera, tags[vision_cfg.GRIPPER_TAG_ID])
            except ValueError:
                continue
            if self.compensate and effector.tilt_deg > cfg.MAX_OBSERVED_TILT_DEG:
                raise ValueError(f'Tag 4 shows excessive tilt ({effector.tilt_deg:.1f}° from vertical).')
            positions.append(grip_xyz(effector))
        if len(positions) < cfg.MIN_VALID_FRAMES:
            raise ValueError('Too few reliable XYZ readings. Show all four board tags and gripper tag 4.')
        center = np.median(positions, axis=0)
        if np.max(np.linalg.norm(np.asarray(positions) - center, axis=1)) > cfg.MAX_SAMPLE_SPREAD_MM:
            raise ValueError('Overhead XYZ readings did not settle.')
        return center
