"""Live board tracking: keeps the latest good board position and finds the effector."""

import math
import time

import numpy as np

from config import vision_config as cfg
from vision import board as board_geometry
from vision.camera import (default_effector_calibration, effector_from_point, effector_point_board, estimate_camera,
                           locate_effector_at_height, tag_pose_board)
from vision.markers import board_tags_only, create_detector, detect_tags


class BoardTracker:
    """Call update() with every camera frame. When the arm hides the board tags, the last good
    position is kept, since the board does not move while the arm works."""

    def __init__(self, layout, effector_calibration=None):
        self.layout = layout
        # Where the effector is relative to the gripper tag, the default along the gripper when
        # scripts/teach_points.py has not fitted it
        if effector_calibration is None:
            effector_calibration = default_effector_calibration()
        self.effector_calibration = effector_calibration
        self.camera_model = None        # camera pose from the last good board frame
        self.effector_points = []       # recent effector estimates in board axes, for averaging
        self.last_tag_center = None     # gripper tag centre in the previous frame, board axes
        self.detector = create_detector()
        self.homography = None          # pixels -> board mm
        self.board_tags = None          # board tags of the last good frame
        self.frame_size = None
        self.gripper_tag = None         # gripper tag corners in the latest frame, or None
        self.last_update_time = None
        self.status = "Board not found yet"

    def update(self, frame):
        """Process one frame. Returns all tags found in it."""

        tags = detect_tags(self.detector, frame)
        self.frame_size = (frame.shape[1], frame.shape[0])

        # The gripper tag is only trusted in the frame it was seen in
        self.gripper_tag = tags.get(cfg.GRIPPER_TAG_ID)

        board_tags = board_tags_only(tags)
        if self.layout is None:
            # Without the saved tag layout the board cannot be fitted, but the tags still show
            self.status = "No board layout yet: run python -m vision.viewer --setup"
            return tags
        result = board_geometry.compute_homography(board_tags, self.layout)

        if result is None:
            self.status = self.holding_message(len(board_tags))
            self.update_effector()
            return tags

        homography, error, used_ids = result
        if error > cfg.MAX_REPROJECTION_PX:
            self.status = "Rejected fit (error {:.1f} px), {}".format(error, self.holding_message(len(board_tags)))
            self.update_effector()
            return tags

        self.report_board_move(homography)

        self.homography = homography
        self.board_tags = board_tags
        self.camera_model = estimate_camera(board_tags, self.layout, self.frame_size[0], self.frame_size[1])
        self.last_update_time = time.time()
        self.update_effector()

        used_ids.sort()
        id_text = ""
        for tag_id in used_ids:
            id_text = id_text + str(tag_id) + " "
        self.status = "Tracking with tags {}| error {:.1f} px".format(id_text, error)

        return tags

    def report_board_move(self, homography):
        # Compare where the board centre appears now with the last good frame
        if self.homography is None:
            return

        center = board_geometry.GRID_MM / 2
        old_u, old_v = board_geometry.board_to_pixel(self.homography, center, center)
        new_u, new_v = board_geometry.board_to_pixel(homography, center, center)
        shift = math.sqrt((new_u - old_u)**2 + (new_v - old_v)**2)

        if shift > cfg.BOARD_MOVED_PX:
            print("Board moved by {:.0f} px, position updated".format(shift))

    def holding_message(self, visible_count):
        if self.homography is None:
            return "Board not found ({} tag(s) visible, need {})".format(visible_count, cfg.MIN_BOARD_TAGS)

        age = time.time() - self.last_update_time
        return "Holding last position from {:.0f} s ago ({} tag(s) visible)".format(age, visible_count)

    def camera(self):
        """Camera position from the last good board frame, or None."""
        return self.camera_model

    def update_effector(self):
        """Add this frame's effector estimate to the running average. The average starts again
        when the tag is lost or jumps, so it only smooths the noise of a still or slow tag."""

        camera = self.camera_model
        pose = None
        if self.gripper_tag is not None and camera is not None:
            pose = tag_pose_board(camera, self.gripper_tag)
        if pose is None:
            self.effector_points = []
            self.last_tag_center = None
            return

        center, rotation = pose
        if self.last_tag_center is not None:
            difference = center - self.last_tag_center
            moved = math.sqrt(float(difference[0][0])**2 + float(difference[1][0])**2 + float(difference[2][0])**2)
            if moved > cfg.EFFECTOR_RESET_MM:
                self.effector_points = []
        self.last_tag_center = center

        self.effector_points.append(effector_point_board(camera.up_sign, center, rotation, self.effector_calibration))
        if len(self.effector_points) > cfg.EFFECTOR_SMOOTHING_FRAMES:
            self.effector_points.pop(0)

    def effector(self, *, height_mm=None):
        """Effector seen in the latest frame (vision.camera.Effector), or None when the tag is not
        in this frame. Without height_mm it is averaged over the last few frames. With height_mm,
        the wrist camera's height, the tag ray is intersected at that height instead."""

        if height_mm is not None:
            # The wrist camera gives the height, so only the tag centre ray is needed
            if self.gripper_tag is None or self.camera_model is None:
                return None
            return locate_effector_at_height(self.camera_model, self.gripper_tag, height_mm)
        if len(self.effector_points) == 0:
            return None
        average = np.mean(np.array(self.effector_points), axis=0)
        return effector_from_point(self.camera_model, average)
