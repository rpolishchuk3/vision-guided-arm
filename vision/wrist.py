"""Measure the effector's height above the board with a calibrated wrist camera."""

from dataclasses import dataclass

import cv2
import numpy as np

from config import vision_config as cfg
from vision.markers import board_tags_only, create_detector, detect_tags


@dataclass(frozen=True)
class WristCalibration:
    matrix: np.ndarray
    distortion: np.ndarray
    frame_size: tuple

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as data:
            matrix = np.asarray(data["matrix"], dtype=np.float64)
            distortion = np.asarray(data["distortion"], dtype=np.float64).reshape(-1)
            frame_size = tuple(data["frame_size"])
        if (matrix.shape != (3, 3) or not np.isfinite(matrix).all()
                or min(matrix[0, 0], matrix[1, 1]) <= 0
                or distortion.size not in (4, 5, 8, 12, 14)
                or not np.isfinite(distortion).all()
                or len(frame_size) != 2 or not all(np.isfinite(size) and size > 0 for size in frame_size)):
            raise ValueError("Invalid wrist camera calibration")
        return cls(matrix, distortion, frame_size)


class WristTracker:
    def __init__(self, calibration, camera_above_tcp_mm):
        self.calibration = calibration
        self.camera_above_tcp_mm = camera_above_tcp_mm
        self.detector = create_detector()

    def update(self, frame):
        """Return current board tags and TCP height in mm, or None for missing height."""
        if (frame.shape[1], frame.shape[0]) != self.calibration.frame_size:
            raise ValueError("Wrist frame is {}x{} but calibration is {}x{}".format(
                frame.shape[1], frame.shape[0], *self.calibration.frame_size))

        detected = detect_tags(self.detector, frame)
        tags = board_tags_only(detected)
        if cfg.WRIST_TAG_ID in detected:
            tags[cfg.WRIST_TAG_ID] = detected[cfg.WRIST_TAG_ID]
        heights = []
        for tag_id, corners in tags.items():
            size = cfg.WRIST_TAG_MM if tag_id == cfg.WRIST_TAG_ID else cfg.BOARD_TAG_MM
            height = self.camera_height(corners, size)
            if height is not None:
                heights.append(height)
        if not heights:
            return tags, None
        return tags, float(np.median(heights)) - self.camera_above_tcp_mm

    def camera_height(self, corners, size_mm):
        half = size_mm / 2.0
        tag_points = np.array([[-half, half, 0.0], [half, half, 0.0],
                               [half, -half, 0.0], [-half, -half, 0.0]])
        matrix = self.calibration.matrix
        distortion = self.calibration.distortion
        ok, rotation_vector, translation = cv2.solvePnP(
            tag_points, corners.astype(np.float64), matrix, distortion)
        if not ok:
            return None

        rotation, _ = cv2.Rodrigues(rotation_vector)
        # The tag normal points out of the printed face. Distance along it
        # gives height above the paper even when the camera looks at it obliquely.
        height = float(rotation[:, 2] @ -translation.ravel())
        if not np.isfinite(height) or height <= 0 or translation[2, 0] <= 0:
            return None

        projected, _ = cv2.projectPoints(tag_points, rotation_vector, translation, matrix, distortion)
        residual = projected.reshape(-1, 2) - corners
        error = np.sqrt(np.mean(np.sum(residual**2, axis=1)))
        if not np.isfinite(error) or error > cfg.MAX_REPROJECTION_PX:
            return None
        return height
