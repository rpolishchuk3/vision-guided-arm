"""Estimate a straight-down wrist camera's TCP height from the pickup rim."""

from dataclasses import dataclass
import math

import cv2

from config.motion_config import HANDLE_DIAMETER_MM
from vision.pickup import orange_rims
from vision.wrist import WristCalibration
from vision.wrist_profile import WristColor


@dataclass(frozen=True)
class RimDepthCheck:
    calibration: WristCalibration
    camera_above_tcp_mm: float
    piece_top_mm: float
    target_z_mm: float
    taught_radius_px: float | None = None
    color: WristColor | None = None

    def __post_init__(self):
        if self.taught_radius_px is None and self.target_z_mm + self.camera_above_tcp_mm <= self.piece_top_mm:
            raise ValueError("The camera lens must be above the cylinder top at the target Z.")

    @property
    def scale(self):
        """Focal length times physical rim radius, in pixel-mm."""
        matrix = self.calibration.matrix
        return (matrix[0, 0] + matrix[1, 1]) * HANDLE_DIAMETER_MM / 4.0

    @property
    def target_radius(self):
        if self.taught_radius_px is not None:
            return self.taught_radius_px
        depth = self.target_z_mm + self.camera_above_tcp_mm - self.piece_top_mm
        return self.scale / depth

    def measure_radius(self, frame, hover_radius=None):
        """Measure the one fully visible rim in the undistorted image."""
        height, width = frame.shape[:2]
        if (width, height) != self.calibration.frame_size:
            raise ValueError("Wrist frame resolution differs from the lens calibration.")
        corrected = cv2.undistort(frame, self.calibration.matrix, self.calibration.distortion)
        rims = orange_rims(corrected, self.target_radius, hover_radius, color=self.color)
        if len(rims) != 1:
            raise ValueError(f"Found {len(rims)} rims. Keep one full orange cylinder top in focus.")
        return rims[0][2]

    def correction(self, frame, hover_radius=None):
        """Return measured TCP Z and signed change to the requested height."""
        radius = self.measure_radius(frame, hover_radius)
        measured_z = self.scale / radius + self.piece_top_mm - self.camera_above_tcp_mm
        if not math.isfinite(measured_z):
            raise ValueError("Could not estimate wrist Z.")
        if self.taught_radius_px is not None:
            return measured_z, self.scale * (1 / self.taught_radius_px - 1 / radius)
        return measured_z, self.target_z_mm - measured_z
