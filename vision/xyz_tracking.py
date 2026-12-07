"""Measure settled grip XYZ from the calibrated overhead camera and tag 4."""

import logging

import cv2
import numpy as np

from config import vision_config as vision_cfg
from config import xyz_servo_config as cfg
from vision.board import board_tag_points, board_to_arm, load_layout
from vision.camera import (estimate_camera, locate_effector_from_tag_pose, project_board_point,
                           undistort_overhead_frame)
from vision.markers import BOARD_TAG_IDS, board_tags_only, create_detector, detect_tags


logger = logging.getLogger(__name__)
REQUIRED_TAG_IDS = frozenset((*BOARD_TAG_IDS, vision_cfg.GRIPPER_TAG_ID))


class UnsettledXYZ(ValueError):
    """A valid set of frames whose grip positions spread beyond the limit."""


def grip_xyz(effector):
    """Convert board-relative millimeters to arm-frame millimeters."""
    x, y = board_to_arm(effector.board_x, effector.board_y)
    return np.array((x, y, effector.height_mm + cfg.BOARD_SURFACE_Z_MM))


class OverheadXYZ:
    def __init__(self, source, calibration, *, compensate=cfg.COMPENSATE_WRIST):
        self.source = source
        self.calibration = calibration
        self.compensate = compensate
        self.detector = create_detector(corner_refinement_window=vision_cfg.OVERHEAD_CORNER_REFINEMENT_PX)
        self.board_contrast = cv2.createCLAHE(clipLimit=2.0)
        # Tag 4 depth depends on its apparent size. Fit its full outer edges to
        # avoid the size bias seen with corner-local refinement on the rig.
        self.gripper_detector = create_detector(corner_refinement_method=cv2.aruco.CORNER_REFINE_CONTOUR)
        self.layout = load_layout()
        self.board_reference = None

    def measure(self):
        try:
            return self._measure()
        except SystemExit as exc:
            raise ValueError(str(exc)) from exc

    def measure_settled(self, wait):
        try:
            return self.measure()
        except UnsettledXYZ as exc:
            logger.warning('%s Waiting %.1f s for one more stationary measurement.', exc, cfg.SETTLE_S)
            wait(cfg.SETTLE_S)
            return self.measure()

    def _measure(self):
        lens = self.calibration
        logger.debug('Overhead lens calibration %dx%d, camera matrix %s, distortion %s',
                     *lens.frame_size, lens.matrix.tolist(), lens.distortion.ravel().tolist())
        logger.debug('Board layout corners in mm by marker ID %s', self.layout['markers'])
        logger.debug('Black-square sizes in mm are board %.1f and gripper %.1f. '
                     'Tag-to-grip offset %s mm, board surface %.1f mm above the table.',
                     vision_cfg.BOARD_TAG_MM, vision_cfg.GRIPPER_TAG_MM,
                     vision_cfg.TAG_GRIP_OFFSET_MM, cfg.BOARD_SURFACE_Z_MM)
        logger.debug('Discarding %d warm-up frames, then sampling %d frames with at least %d valid required.',
                     cfg.DISCARD_FRAMES, cfg.MEASUREMENT_FRAMES, cfg.MIN_VALID_FRAMES)
        for _ in range(cfg.DISCARD_FRAMES):
            self.source.read()
        positions = []
        sampled = 0
        try:
            for index in range(1, cfg.MEASUREMENT_FRAMES + 1):
                frame = self.source.read()
                sampled += 1
                position = self._sample(frame, index)
                if position is not None:
                    positions.append(position)
        finally:
            logger.debug('XYZ frames accepted %d, rejected %d, sampled %d of %d, minimum valid %d.',
                         len(positions), sampled - len(positions), sampled,
                         cfg.MEASUREMENT_FRAMES, cfg.MIN_VALID_FRAMES)
        if len(positions) < cfg.MIN_VALID_FRAMES:
            raise ValueError(f'Too few reliable XYZ readings ({len(positions)}/{sampled}, need '
                             f'{cfg.MIN_VALID_FRAMES}). Each valid frame needs all four board tags and gripper tag 4.')
        center = np.median(positions, axis=0)
        spread = np.max(np.linalg.norm(np.asarray(positions) - center, axis=1))
        logger.debug('Median grip XYZ %s mm, axis ranges %s mm, maximum distance from median %.2f mm '
                     '(limit %.2f mm).', np.round(center, 2), np.round(np.ptp(positions, axis=0), 2),
                     spread, cfg.MAX_SAMPLE_SPREAD_MM)
        if spread > cfg.MAX_SAMPLE_SPREAD_MM:
            raise UnsettledXYZ(f'Overhead XYZ readings did not settle. Maximum spread {spread:.2f} mm '
                               f'(limit {cfg.MAX_SAMPLE_SPREAD_MM:.2f} mm).')
        return center

    def _sample(self, frame, index):
        height, width = frame.shape[:2]
        lens = self.calibration
        image = undistort_overhead_frame(frame, lens)
        tags = detect_tags(self.detector, image)
        missing_board = set(BOARD_TAG_IDS).difference(tags)
        if missing_board:
            # Local contrast can recover a board tag in the arm's shadow.
            # Keep the original corners for tags already found in this frame.
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
            retry = detect_tags(self.detector, self.board_contrast.apply(gray))
            recovered = missing_board.intersection(retry)
            tags.update((marker, retry[marker]) for marker in recovered)
            if recovered:
                logger.debug('Frame %d recovered board tag IDs %s after local contrast correction.',
                             index, sorted(recovered))
        tag_id = vision_cfg.GRIPPER_TAG_ID
        gripper_corners = detect_tags(self.gripper_detector, image).get(tag_id)
        tags.pop(tag_id, None)
        if gripper_corners is not None:
            tags[tag_id] = gripper_corners
        missing = REQUIRED_TAG_IDS.difference(tags)
        logger.debug('Frame %d at %dx%d, detected configured IDs %s, missing required IDs %s.',
                     index, width, height, sorted(tags), sorted(missing))
        board_tags = board_tags_only(tags)
        if logger.isEnabledFor(logging.DEBUG):
            centers = {tag: corners.mean(axis=0).astype(float).round(2).tolist()
                       for tag, corners in sorted(board_tags.items())}
            logger.debug('Frame %d board tag centers (undistorted px) %s.', index, centers)
        if missing:
            logger.debug('Frame %d rejected because required tags are missing.', index)
            return None

        board_corners = np.concatenate([tags[tag] for tag in BOARD_TAG_IDS])
        if self.board_reference is None:
            self.board_reference = board_corners
        else:
            shift = np.max(np.linalg.norm(board_corners - self.board_reference, axis=1))
            if shift > vision_cfg.BOARD_MOVED_PX:
                raise ValueError(f'The board or overhead camera moved during the XYZ run '
                                 f'(frame {index}, {shift:.2f} px, limit {vision_cfg.BOARD_MOVED_PX:.2f} px).')

        board_points, pixels, used_ids = board_tag_points(board_tags, self.layout)
        if len(used_ids) != len(BOARD_TAG_IDS):
            logger.debug('Frame %d rejected because the board layout only has usable positions for IDs %s.',
                         index, sorted(used_ids))
            return None
        try:
            camera = estimate_camera(board_tags, self.layout, width, height, calibrated_matrix=lens.matrix)
        except cv2.error as exc:
            logger.debug('Frame %d camera pose estimation failed with %s', index, exc)
            raise
        if camera is None:
            logger.debug('Frame %d rejected because camera pose estimation returned no solution.', index)
            return None
        projected = np.asarray([project_board_point(camera, x, y, 0.0) for x, y in board_points])
        errors = np.linalg.norm(projected - pixels, axis=1)
        error = np.max(errors)
        per_tag = dict(zip(used_ids, errors.reshape(-1, 4).max(axis=1).round(2).tolist()))
        logger.debug('Frame %d camera (board X, board Y, height above board) %s mm. '
                     'Board reprojection max %.2f px (limit %.2f px), per-tag maxima %s px.',
                     index, np.round([*camera.position[:2, 0], abs(camera.position[2, 0])], 2),
                     error, vision_cfg.MAX_REPROJECTION_PX, per_tag)
        if not np.isfinite(error) or error > vision_cfg.MAX_REPROJECTION_PX:
            logger.debug('Frame %d rejected because board reprojection error failed the limit.', index)
            return None

        try:
            effector = locate_effector_from_tag_pose(camera, gripper_corners)
        except ValueError as exc:
            logger.debug('Frame %d rejected by gripper pose estimation. %s', index, exc)
            return None
        if self.compensate and effector.tilt_deg > cfg.MAX_OBSERVED_TILT_DEG:
            raise ValueError(f'Tag 4 shows excessive tilt ({effector.tilt_deg:.1f}° from vertical) '
                             f'in frame {index} (limit {cfg.MAX_OBSERVED_TILT_DEG:.1f}°).')
        position = grip_xyz(effector)
        logger.debug('Frame %d accepted grip XYZ %s mm, grip height above board %.2f mm, tilt %.2f°.',
                     index, position.round(2), effector.height_mm, effector.tilt_deg)
        return position
