"""Estimate a straight-down wrist camera's TCP height from the pickup rim."""

from dataclasses import dataclass
import math

import cv2

from config.motion_config import HANDLE_DIAMETER_MM
from vision.pickup import orange_rims
from vision.wrist import WristCalibration


@dataclass(frozen=True)
class RimDepthCheck:
    calibration: WristCalibration
    camera_above_tcp_mm: float
    piece_top_mm: float
    target_z_mm: float

    def __post_init__(self):
        if self.target_z_mm + self.camera_above_tcp_mm <= self.piece_top_mm:
            raise ValueError("The camera lens must be above the cylinder top at the target Z.")

    @property
    def scale(self):
        """Focal length times physical rim radius, in pixel-mm."""
        matrix = self.calibration.matrix
        return (matrix[0, 0] + matrix[1, 1]) * HANDLE_DIAMETER_MM / 4.0

    @property
    def target_radius(self):
        depth = self.target_z_mm + self.camera_above_tcp_mm - self.piece_top_mm
        return self.scale / depth

    def correction(self, frame, hover_radius=None):
        """Return measured TCP Z and signed change to the requested height."""
        height, width = frame.shape[:2]
        if (width, height) != self.calibration.frame_size:
            raise ValueError("Wrist frame resolution differs from the lens calibration.")
        corrected = cv2.undistort(frame, self.calibration.matrix, self.calibration.distortion)
        rims = orange_rims(corrected, self.target_radius, hover_radius)
        if len(rims) != 1:
            raise ValueError(f"Found {len(rims)} rims. Keep one full orange cylinder top in focus.")
        _, _, radius = rims[0]
        measured_z = self.scale / radius + self.piece_top_mm - self.camera_above_tcp_mm
        if not math.isfinite(measured_z):
            raise ValueError("Could not estimate wrist Z.")
        return measured_z, self.target_z_mm - measured_z
