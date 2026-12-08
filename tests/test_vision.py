"""Vision tests on a rendered scene: a tilted camera above the board and the gripper tag."""

import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import vision_config as cfg
from vision import board as board_geometry
from vision.camera import CameraModel, locate_effector, locate_effector_from_tag_pose, point_below
from vision.markers import board_tags_only, create_detector, detect_tags
from vision.overhead_pickup import (ApproachObservation, approach_correction, empirical_hover_tag_height_mm,
                                    estimate_tcp_from_tag_ray, grip_point_from_arm_plane, observe_approach, observe_overhead_piece,
                                    tag_to_tcp_distance_mm)
from vision.pickup import (OrangeTargetOccluded, OrangeTargetUnavailable, WristCentroidWindow, coarse_orange_centers, coarse_orange_patches,
                           colored_pieces, largest_orange_component, orange_centers, orange_mask, orange_rims,
                           sample_wrist_color, stable_orange_center, wrist_orange_mask, wrist_xy_mask)
from vision.rim_depth import RimDepthCheck
from vision.tracker import BoardTracker
from vision.wrist import WristCalibration, WristTracker
from vision.wrist_profile import WristColor


WIDTH = 1280
HEIGHT = 960
FOCAL = 900.0

# Board tag centres on the sheet (mm), outside the grid like the printed board
TAG_CENTERS = {0: (-30.0, -30.0), 1: (210.0, -30.0), 2: (-30.0, 210.0), 3: (210.0, 210.0)}


class Scene:
    """Pinhole camera CAMERA_HEIGHT_MM above the paper, looking at the board at an angle.
    Board z points into the table, so heights above the paper are negative z."""

    def __init__(self, camera_position=(110.0, 330.0, -cfg.CAMERA_HEIGHT_MM)):
        self.matrix = np.array([[FOCAL, 0.0, WIDTH / 2], [0.0, FOCAL, HEIGHT / 2], [0.0, 0.0, 1.0]])
        position = np.array(camera_position)
        look_at = np.array([90.0, 90.0, 0.0])

        forward = look_at - position
        forward = forward / np.linalg.norm(forward)
        right = np.cross(np.array([0.0, -1.0, 0.0]), forward)
        right = right / np.linalg.norm(right)
        down = np.cross(forward, right)

        rotation = np.vstack([right, down, forward])
        self.translation = -rotation @ position
        self.rotation_vector, jacobian = cv2.Rodrigues(rotation)
        self.dictionary = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, cfg.ARUCO_DICTIONARY))

    def project(self, points):
        array = np.array(points, dtype=np.float64).reshape(-1, 1, 3)
        pixels, jacobian = cv2.projectPoints(array, self.rotation_vector, self.translation, self.matrix, None)
        return pixels.reshape(-1, 2).astype(np.float32)

    def paste(self, image, pattern, corners_3d):
        height, width = pattern.shape
        source = np.float32([[0, 0], [width, 0], [width, height], [0, height]])
        warp = cv2.getPerspectiveTransform(source, self.project(corners_3d))
        warped = cv2.warpPerspective(pattern, warp, (WIDTH, HEIGHT))
        mask = cv2.warpPerspective(np.full(pattern.shape, 255, np.uint8), warp, (WIDTH, HEIGHT))
        image[mask > 0] = warped[mask > 0]

    def tag_image(self, tag_id):
        # 300 px black square inside a white margin, 380 px in total
        # OpenCV 4.7 renamed drawMarker to generateImageMarker. The lab PC has 4.6, so support both.
        if hasattr(cv2.aruco, "generateImageMarker"):
            tag = cv2.aruco.generateImageMarker(self.dictionary, tag_id, 300)
        else:
            tag = cv2.aruco.drawMarker(self.dictionary, tag_id, 300)
        return cv2.copyMakeBorder(tag, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)

    def square(self, center_x, center_y, z, black_mm):
        # Corners of a tag image whose black square is black_mm wide
        half = black_mm / 2 * 380 / 300
        return [[center_x - half, center_y - half, z], [center_x + half, center_y - half, z],
                [center_x + half, center_y + half, z], [center_x - half, center_y + half, z]]

    def render(self, gripper=None, hidden_tags=(), gripper_tilt_deg=0):
        """gripper: (x, y, tag height above the paper) in mm, or None."""

        image = np.full((HEIGHT, WIDTH), 110, np.uint8)
        self.paste(image, np.full((300, 300), 255, np.uint8),
                   [[-60, -60, 0], [240, -60, 0], [240, 240, 0], [-60, 240, 0]])

        for tag_id in TAG_CENTERS:
            if tag_id in hidden_tags:
                continue
            center_x, center_y = TAG_CENTERS[tag_id]
            self.paste(image, self.tag_image(tag_id), self.square(center_x, center_y, 0.0, cfg.BOARD_TAG_MM))

        if gripper is not None:
            x, y, tag_height = gripper
            corners = self.square(x, y, -tag_height, cfg.GRIPPER_TAG_MM)
            angle = math.radians(gripper_tilt_deg)
            tilted = [[x + (px - x) * math.cos(angle), py, pz - (px - x) * math.sin(angle)]
                      for px, py, pz in corners]
            self.paste(image, self.tag_image(cfg.GRIPPER_TAG_ID), tilted)

        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    def grid_corner_clicks(self):
        clicks = {}
        for tag_id in board_geometry.GRID_CORNER_NEAR_TAG:
            corner_x, corner_y = board_geometry.GRID_CORNER_NEAR_TAG[tag_id]
            clicks[tag_id] = tuple(self.project([[corner_x, corner_y, 0.0]])[0])
        return clicks


def distance(a, b):
    return math.sqrt((a[0] - b[0])**2 + (a[1] - b[1])**2)


class VisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.scene = Scene()
        frame = cls.scene.render()
        cls.board_tags = board_tags_only(detect_tags(create_detector(), frame))
        cls.layout = board_geometry.compute_layout(cls.board_tags, cls.scene.grid_corner_clicks())

    def tracker_for(self, frame):
        tracker = BoardTracker(self.layout)
        tracker.update(frame)
        return tracker

    def test_all_board_tags_found_and_measured_50_mm(self):
        self.assertEqual(sorted(self.board_tags), [0, 1, 2, 3])
        self.assertTrue(board_geometry.check_tag_sizes(self.layout))

    def test_game_board_reads_fresh_x_and_o_in_their_cells(self):
        from config.motion_config import HANDLE_TOP_MM
        from vision.feeding import read_board

        frame = self.scene.render()
        for cell, kind in (((0, 0), 'X'), ((2, 2), 'O')):
            x, y = board_geometry.cell_center_board(*cell)
            u, v = map(round, self.scene.project([[x, y, -HANDLE_TOP_MM]])[0])
            if kind == 'X':
                cv2.line(frame, (u-16, v-16), (u+16, v+16), (0, 0, 255), 10)
                cv2.line(frame, (u-16, v+16), (u+16, v-16), (0, 0, 255), 10)
                cv2.circle(frame, (u, v), 8, (0, 140, 255), -1)
            else:
                cv2.circle(frame, (u, v), 20, (255, 0, 0), 8)
        tracker = self.tracker_for(frame)
        self.assertEqual(read_board(frame, tracker), ('X', '', '', '', '', '', '', '', 'O'))
        cv2.circle(frame, (u, v), 20, (255, 0, 0), -1)
        tracker.update(frame)
        self.assertIsNone(read_board(frame, tracker))
        incomplete = self.scene.render(hidden_tags=(2,))
        tracker.update(incomplete)
        self.assertIsNone(read_board(incomplete, tracker))

    def test_muted_red_body_requires_four_arms_around_the_handle(self):
        from config.motion_config import HANDLE_TOP_MM
        from vision.feeding import read_board
        from vision.pickup import colored_pieces

        x, y = board_geometry.cell_center_board(1, 1)
        u, v = map(round, self.scene.project([[x, y, -HANDLE_TOP_MM]])[0])
        muted_red = (54, 59, 97)
        for body in ('four arms', 'three arms', 'disk', 'bare handle'):
            with self.subTest(body=body):
                frame = self.scene.render()
                if body in ('four arms', 'three arms'):
                    endpoints = [(-22, -12), (12, -22), (22, 12), (-12, 22)]
                    for dx, dy in endpoints[:4 if body == 'four arms' else 3]:
                        cv2.line(frame, (u, v), (u+dx, v+dy), muted_red, 9)
                elif body == 'disk':
                    cv2.circle(frame, (u, v), 27, muted_red, -1)
                cv2.circle(frame, (u, v), 9, (70, 130, 177), -1)
                self.assertEqual(colored_pieces(frame), [])
                expected = ('', '', '', '', 'X', '', '', '', '') if body == 'four arms' else None
                self.assertEqual(read_board(frame, self.tracker_for(frame)), expected)

    def test_game_ring_with_small_mask_holes_still_has_one_true_opening(self):
        from vision.feeding import read_board

        x, y = board_geometry.cell_center_board(0, 2)
        u, v = map(round, self.scene.project([[x, y, 0]])[0])
        for shape in ('ring with small gaps', 'disk with small gaps', 'two large holes'):
            with self.subTest(shape=shape):
                frame = self.scene.render()
                paper = tuple(int(channel) for channel in frame[v, u])
                cv2.circle(frame, (u, v), 25, (255, 0, 0), -1)
                cv2.circle(frame, (u, v+20), 2, paper, -1)
                if shape == 'ring with small gaps':
                    cv2.circle(frame, (u, v), 13, paper, -1)
                elif shape == 'two large holes':
                    for offset in (-11, 11):
                        cv2.circle(frame, (u+offset, v), 9, paper, -1)
                expected = ('', '', 'O', '', '', '', '', '', '') if shape == 'ring with small gaps' else None
                self.assertEqual(read_board(frame, self.tracker_for(frame)), expected)

    def test_cell_centres_land_on_the_true_pixels(self):
        tracker = self.tracker_for(self.scene.render())
        for row in range(3):
            for col in range(3):
                x, y = board_geometry.cell_center_board(row, col)
                found = board_geometry.board_to_pixel(tracker.homography, x, y)
                true = self.scene.project([[x, y, 0.0]])[0]
                self.assertLess(distance(found, true), 1.5)

    def test_game_marks_match_every_teach_replay_cell(self):
        from config.motion_config import HANDLE_TOP_MM
        from robot.teach_replay import CELLS
        from vision.feeding import read_board

        for index, cell in enumerate(CELLS):
            x, y = board_geometry.cell_center_board(*cell)
            for mark in ('X', 'O'):
                with self.subTest(cell=cell, mark=mark):
                    frame = self.scene.render()
                    z = -HANDLE_TOP_MM if mark == 'X' else 0
                    u, v = map(round, self.scene.project([[x, y, z]])[0])
                    if mark == 'X':
                        cv2.line(frame, (u-16, v-16), (u+16, v+16), (0, 0, 255), 10)
                        cv2.line(frame, (u-16, v+16), (u+16, v-16), (0, 0, 255), 10)
                        cv2.circle(frame, (u, v), 8, (0, 140, 255), -1)
                    else:
                        cv2.circle(frame, (u, v), 18, (255, 0, 0), 7)
                    self.assertEqual(read_board(frame, self.tracker_for(frame)),
                                     tuple(mark if i == index else '' for i in range(9)))

    def test_camera_position_matches_the_scene(self):
        tracker = self.tracker_for(self.scene.render())
        position = tracker.camera().position.ravel()
        self.assertLess(abs(position[0] - 110.0), 5.0)
        self.assertLess(abs(position[1] - 330.0), 5.0)
        self.assertLess(abs(position[2] + cfg.CAMERA_HEIGHT_MM), 2.0)

    def test_effector_position_and_cross_on_the_effector(self):
        # Effector 30 mm above cell 2,0; the tag is TAG_TO_EFFECTOR_MM above it
        effector_x, effector_y, effector_height = 30.0, 150.0, 30.0
        tag_height = effector_height + cfg.TAG_TO_EFFECTOR_MM
        tracker = self.tracker_for(self.scene.render(gripper=(effector_x, effector_y, tag_height)))

        effector = tracker.effector()
        self.assertIsNotNone(effector)
        self.assertLess(distance((effector.board_x, effector.board_y), (effector_x, effector_y)), 3.0)
        self.assertLess(abs(effector.height_mm - effector_height), 8.0)
        self.assertEqual(board_geometry.cell_at_board(effector.board_x, effector.board_y), (2, 0))

        # The purple cross must sit on the middle of the effector, not on the tag
        true_pixel = self.scene.project([[effector_x, effector_y, -effector_height]])[0]
        tag_pixel = self.scene.project([[effector_x, effector_y, -tag_height]])[0]
        self.assertLess(distance(effector.pixel, true_pixel), 3.0)
        self.assertGreater(distance(tag_pixel, true_pixel), 20.0)

    def test_tag_ray_uses_closed_fk_height_for_both_jaw_positions(self):
        rotation = cv2.Rodrigues(self.scene.rotation_vector)[0]
        translation = self.scene.translation.reshape(3, 1)
        camera = CameraModel(self.scene.matrix, rotation, translation, -rotation.T @ translation)
        tag_arm_xy = (108.0, -27.0)
        tag_board_xy = board_geometry.arm_to_board(*tag_arm_xy)
        closed_z, pitch_deg, yaw_deg = 55.0, -75.0, 30.0
        yaw, pitch = map(math.radians, (yaw_deg, pitch_deg))
        axis = (math.cos(yaw) * math.cos(pitch), math.sin(yaw) * math.cos(pitch), math.sin(pitch))
        tag_height = closed_z - 162.0 * axis[2]
        corners = self.scene.project([
            (tag_board_xy[0] + u, tag_board_xy[1] + v, -tag_height + u / 3)
            for u, v in ((-9, -9), (9, -9), (9, 9), (-9, 9))
        ])
        lateral = (5.15, -10.3 * math.cos(yaw), 0)

        with patch('vision.camera.cv2.solvePnPGeneric', side_effect=AssertionError('Tag ray must not use PnP')):
            for pulse, expected_distance in ((1100, 150.0), (1332, 156.0), (1564, 162.0), (1600, 162.0)):
                with self.subTest(pulse=pulse):
                    distance_mm = tag_to_tcp_distance_mm(pulse)
                    self.assertEqual(distance_mm, expected_distance)
                    tcp, height, center_xy = estimate_tcp_from_tag_ray(
                        camera, corners, closed_tcp_z_mm=closed_z, yaw_deg=yaw_deg,
                        pitch_deg=pitch_deg, tag_to_tcp_mm=distance_mm)
                    expected = tuple(origin + distance_mm * step + offset
                                     for origin, step, offset in zip((*tag_arm_xy, tag_height), axis, lateral))
                    self.assertAlmostEqual(height, tag_height)
                    np.testing.assert_allclose(tcp, expected, atol=0.001)
                    np.testing.assert_allclose(center_xy, tag_arm_xy, atol=0.001)

        measured_height, measured_pitch = 205.0, -70.0
        measured_corners = self.scene.project([
            (tag_board_xy[0] + u, tag_board_xy[1] + v, -measured_height + u / 3)
            for u, v in ((-9, -9), (9, -9), (9, 9), (-9, 9))
        ])
        tcp, height, center_xy = estimate_tcp_from_tag_ray(
            camera, measured_corners, closed_tcp_z_mm=closed_z, yaw_deg=yaw_deg,
            pitch_deg=pitch_deg, tag_to_tcp_mm=162.0, tag_height_mm=measured_height, actual_pitch_deg=measured_pitch)
        measured_pitch_rad = math.radians(measured_pitch)
        axial_xy = 162.0 * math.cos(measured_pitch_rad)
        self.assertEqual(height, measured_height)
        np.testing.assert_allclose(center_xy, tag_arm_xy, atol=0.001)
        np.testing.assert_allclose(tcp, (tag_arm_xy[0] + axial_xy * math.cos(yaw) + lateral[0],
                                         tag_arm_xy[1] + axial_xy * math.sin(yaw) + lateral[1],
                                         measured_height + 162.0 * math.sin(measured_pitch_rad)), atol=0.001)
        _, height, center_xy = estimate_tcp_from_tag_ray(
            camera, corners, closed_tcp_z_mm=closed_z, yaw_deg=yaw_deg,
            pitch_deg=pitch_deg, tag_to_tcp_mm=162.0, actual_pitch_deg=measured_pitch)
        self.assertAlmostEqual(height, tag_height)
        np.testing.assert_allclose(center_xy, tag_arm_xy, atol=0.001)

    def test_empirical_hover_tag_height_interpolates_only_at_the_open_hover(self):
        for x, height in ((50, 215.0), (81, 215.0), (110, 212.5), (139, 210.0),
                          (168, 209.5), (197, 209.0), (220, 209.0)):
            with self.subTest(x=x):
                self.assertEqual(empirical_hover_tag_height_mm((x, 0, 60), -75, -88.4, 1100), height)
        self.assertEqual(empirical_hover_tag_height_mm((139, -0.1, 60.2), -75.1, -88.2, 1100), 210.0)
        self.assertEqual(empirical_hover_tag_height_mm((139, -58, 60), -75, -88.4, 1100), 210.0)
        self.assertEqual(empirical_hover_tag_height_mm((139, 58, 60), -75, -88.4, 1100), 210.0)
        for y, z, pitch, roll, pulse in ((0, 58, -75, -88.4, 1100),
                                        (0, 60, -85.3, -88.4, 1100), (0, 60, -75, -90, 1100),
                                        (0, 60, -75, -88.4, 1564)):
            with self.subTest(y=y, z=z, pitch=pitch, roll=roll, pulse=pulse):
                self.assertIsNone(empirical_hover_tag_height_mm((139, y, z), pitch, roll, pulse))

    def test_point_below_with_a_known_height(self):
        tracker = self.tracker_for(self.scene.render())
        pixel = self.scene.project([[60.0, 140.0, -160.0]])[0]
        x, y = point_below(tracker.camera(), pixel[0], pixel[1], 160.0)
        self.assertLess(distance((x, y), (60.0, 140.0)), 1.0)

    def test_orange_pickup_center_ignores_other_colors_and_clipped_blobs(self):
        frame = np.zeros((120, 180, 3), np.uint8)
        cv2.circle(frame, (90, 60), 12, (0, 140, 255), -1)
        cv2.circle(frame, (30, 90), 12, (255, 0, 0), -1)
        cv2.circle(frame, (179, 30), 12, (0, 140, 255), -1)
        self.assertEqual(orange_centers(frame), [(90.0, 60.0)])
        self.assertEqual(orange_centers(np.zeros_like(frame)), [])

    def test_wrist_orange_mask_covers_shadow_and_fading_while_rejecting_red_and_gray(self):
        hsv = np.array([[
            [10, 185, 255],  # Cylinder in even lighting.
            [10, 185, 60],   # Vivid orange in shadow.
            [10, 70, 230],   # Washed-out orange.
            [176, 234, 253],  # Red X.
            [3, 75, 230],    # Low-saturation red.
            [10, 30, 230],   # Nearly neutral.
            [25, 70, 230],   # Weak color outside the faded orange range.
        ]], dtype=np.uint8)
        np.testing.assert_array_equal(orange_mask(hsv), [[255, 255, 255, 0, 0, 0, 0]])

    def test_sampled_wrist_mask_rejects_other_orange_and_cleans_single_pixels(self):
        frames = []
        for hue in (12, 13, 14):
            hsv = np.zeros((80, 120, 3), np.uint8)
            cv2.circle(hsv, (30, 40), 15, (hue, 190, 225), -1)
            cv2.circle(hsv, (90, 40), 15, (24, 190, 225), -1)
            hsv[40, 30] = (0, 0, 0)
            hsv[10, 10] = (13, 190, 225)
            frames.append(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))

        color = sample_wrist_color(frames, (30, 40))
        mask = orange_mask(cv2.cvtColor(frames[-1], cv2.COLOR_BGR2HSV), color)
        self.assertEqual(mask[40, 30], 255)
        self.assertEqual(mask[40, 90], 0)
        self.assertEqual(mask[10, 10], 0)
        self.assertEqual(orange_centers(frames[-1], color=color), [(30.0, 40.0)])

    def test_wrist_sample_can_cross_zero_hue_and_rejects_gray_samples(self):
        frames = []
        for hue in (179, 0, 1):
            hsv = np.full((11, 11, 3), (hue, 190, 225), np.uint8)
            frames.append(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))

        color = sample_wrist_color(frames, (5, 5))
        hsv = np.array([[[hue, 190, 225] for hue in (179, 0, 1, 90)]], np.uint8)
        # Solid blocks are wide enough for the mask's speckle filter.
        hsv = np.repeat(hsv, 5, axis=1)
        np.testing.assert_array_equal(orange_mask(hsv, color)[0, 2::5], [255, 255, 255, 0])
        with self.assertRaisesRegex(ValueError, "colored part"):
            sample_wrist_color([np.zeros_like(frames[0])], (5, 5))

    def test_stable_wrist_center_rejects_ambiguity_or_movement(self):
        quiet = [(90.0, 60.0)]
        with self.assertRaisesRegex(ValueError, "2 orange candidates"):
            stable_orange_center([quiet, quiet + [(100.0, 80.0)], quiet, quiet])
        with self.assertRaisesRegex(ValueError, "shifting"):
            stable_orange_center([quiet, quiet, [(100.0, 60.0)]])
        with self.assertRaisesRegex(ValueError, "2/7 frames"):
            stable_orange_center([quiet, [], quiet, [], [], [], []])

    def test_overhead_piece_identity_uses_body_color_around_orange(self):
        frame = np.zeros((180, 360, 3), np.uint8)
        cv2.line(frame, (42, 62), (98, 118), (0, 0, 255), 16)
        cv2.line(frame, (98, 62), (42, 118), (0, 0, 255), 16)
        cv2.circle(frame, (180, 90), 32, (255, 0, 0), 12)
        for x in (70, 180, 290):
            cv2.circle(frame, (x, 90), 11, (0, 140, 255), -1)
        self.assertEqual({piece.kind: piece.pixel for piece in colored_pieces(frame)},
                         {"X": (70.0, 90.0), "O": (180.0, 90.0)})

    def test_wrist_uses_cylinder_rim_instead_of_orange_support_bar(self):
        frame = np.zeros((180, 240, 3), np.uint8)
        cv2.rectangle(frame, (63, 68), (193, 111), (0, 87, 165), -1)
        cv2.circle(frame, (95, 90), 24, (0, 170, 255), -1, cv2.LINE_AA)
        centers = orange_centers(frame, radius_px=24)
        self.assertEqual(len(centers), 1)
        self.assertLess(distance(centers[0], (95.0, 90.0)), 3.0)
        self.assertGreater(distance(orange_centers(frame)[0], (95.0, 90.0)), 10.0)

    def test_wrist_rejects_false_circles_and_keeps_separate_rims(self):
        frame = np.zeros((180, 400, 3), np.uint8)
        cv2.rectangle(frame, (62, 52), (338, 128), (0, 87, 165), -1)
        cv2.circle(frame, (90, 90), 24, (0, 170, 255), -1, cv2.LINE_AA)
        candidates = [[91, 90, 24], [90, 90, 24], [200, 90, 24], [310, 90, 24]]

        with patch("vision.pickup.cv2.HoughCircles", return_value=np.array([candidates], dtype=np.float32)):
            first = orange_centers(frame, radius_px=24)
            self.assertEqual(len(first), 1)
            self.assertLess(distance(first[0], (90.0, 90.0)), 2.0)

            cv2.circle(frame, (310, 90), 24, (0, 170, 255), -1, cv2.LINE_AA)
            both = sorted(orange_centers(frame, radius_px=24))
            self.assertEqual(len(both), 2)
            self.assertLess(distance(both[0], (90.0, 90.0)), 2.0)
            self.assertEqual(both[1], (310.0, 90.0))

    def test_wrist_xy_accepts_tangent_rim_but_z_requires_full_rim(self):
        for x, expected in ((25, [(25.0, 90.0)]), (19, [])):
            with self.subTest(x=x):
                frame = np.zeros((180, 240, 3), np.uint8)
                cv2.circle(frame, (x, 90), 26, (105, 145, 225), -1, cv2.LINE_AA)
                candidate = np.array([[[x, 90, 26]]], dtype=np.float32)
                with patch("vision.pickup.cv2.HoughCircles", return_value=candidate):
                    self.assertEqual(orange_centers(frame, radius_px=26), expected)
                    self.assertEqual(orange_rims(frame, radius_px=26), [])

    def test_wrist_centroid_detects_a_clipped_handle_without_a_rim(self):
        frame = np.zeros((180, 240, 3), np.uint8)
        cv2.circle(frame, (4, 90), 25, (105, 145, 225), -1, cv2.LINE_AA)
        component, count = largest_orange_component(wrist_xy_mask(frame), 200)
        self.assertEqual(count, 1)
        self.assertTrue(component.clipped)
        self.assertLess(component.center[0], 25)
        self.assertEqual(orange_rims(frame, 25), [])
        history = WristCentroidWindow()
        for _ in range(3):
            history.add(component, count)
        self.assertEqual(history.stable_center(), component.center)

    def test_wrist_xy_counts_only_pixels_in_the_largest_component(self):
        mask = np.zeros((40, 60), np.uint8)
        mask[10:20, 4:14] = 255
        mask[10:15, 14:24] = 255
        mask[22:30, 35:47] = 255
        component, count = largest_orange_component(mask, 100)
        self.assertEqual(count, 1)
        self.assertEqual(component.area, 150)
        self.assertAlmostEqual(component.center[0], (100 * 8.5 + 50 * 18.5) / 150)
        self.assertAlmostEqual(component.center[1], (100 * 14.5 + 50 * 12.0) / 150)
        self.assertEqual(largest_orange_component(mask, 160)[1], 0)

    def test_wrist_recovers_an_internal_cut_without_bias_from_the_remaining_centroid(self):
        center = (190, 150)
        for axes, rotation in (((63, 63), 0), ((66, 58), 12), ((77, 58), -28)):
            with self.subTest(axes=axes, rotation=rotation):
                mask = np.zeros((300, 400), np.uint8)
                cv2.ellipse(mask, center, axes, rotation, 0, 360, 255, -1)
                clear, _ = largest_orange_component(mask, 200, verify_center=True)
                self.assertFalse(clear.occluded)
                mask[:, 213:] = 0
                raw, _ = largest_orange_component(mask, 200)
                self.assertAlmostEqual(raw.area / clear.area, 0.71, delta=0.03)
                self.assertGreater(distance(raw.center, center), 12)
                fitted, count = largest_orange_component(mask, 200, verify_center=True, clear_area=clear.area)
                self.assertFalse(fitted.clipped)
                self.assertTrue(fitted.occluded)
                self.assertEqual(fitted.center_quality, 'rim fit')
                self.assertLess(distance(fitted.center, center), 1.5)
                window = WristCentroidWindow()
                for _ in range(cfg.PICKUP_MIN_STABLE_FRAMES):
                    window.add(fitted, count)
                self.assertEqual(window.stable_center(), fitted.center)

    def test_wrist_rejects_a_stable_fragment_with_too_little_arc(self):
        mask = np.zeros((300, 400), np.uint8)
        cv2.ellipse(mask, (190, 150), (66, 58), 12, 0, 360, 255, -1)
        clear_area = cv2.countNonZero(mask)
        mask[:, 175:] = 0
        patch, count = largest_orange_component(mask, 200, verify_center=True, clear_area=clear_area)
        self.assertTrue(patch.occluded)
        self.assertFalse(patch.reliable_center)
        history = WristCentroidWindow()
        for _ in range(cfg.PICKUP_SAMPLE_FRAMES):
            history.add(patch, count)
        with self.assertRaises(OrangeTargetOccluded):
            history.stable_center()

    def test_taught_occlusion_matches_the_visible_silhouette_instead_of_the_clear_area(self):
        full = np.zeros((300, 400), np.uint8)
        cv2.ellipse(full, (190, 150), (63, 61), 0, 0, 360, 255, -1)
        taught_mask = full.copy()
        taught_mask[:, 229:] = 0
        history = WristCentroidWindow()
        for _ in range(cfg.PICKUP_MIN_STABLE_FRAMES):
            history.add(*largest_orange_component(taught_mask, 200, collect_teach_view=True))
        pickup = history.stable_center()
        view = history.stable_teach_view()
        self.assertAlmostEqual(view.area, 10583, delta=30)
        self.assertAlmostEqual(view.centroid_minus_rim[0], -8, delta=1)
        live_mask = full.copy()
        live_mask[:, 228:] = 0
        raw, _ = largest_orange_component(live_mask, 200)
        self.assertAlmostEqual(raw.area, 10400, delta=60)
        legacy, _ = largest_orange_component(live_mask, 200, verify_center=True, clear_area=12252, pickup=pickup)
        self.assertFalse(legacy.reliable_center)

        matched, _ = largest_orange_component(live_mask, 200, verify_center=True, clear_area=12252,
                                              pickup=pickup, teach_view=view)
        self.assertEqual(matched.center_quality, 'Teach-view centroid')
        self.assertEqual(matched.center, raw.center)
        self.assertLess(distance(matched.center, pickup), 1)

        visible_elsewhere = np.roll(full, 42, axis=1)
        corrected, _ = largest_orange_component(visible_elsewhere, 200, verify_center=True,
                                                pickup=pickup, teach_view=view)
        self.assertEqual(corrected.center_quality, 'calibrated rim')
        self.assertAlmostEqual(corrected.center[0] - pickup[0], 42, delta=1)

        too_much = full.copy()
        too_much[:, 177:] = 0
        rejected, _ = largest_orange_component(too_much, 200, verify_center=True, clear_area=12252,
                                               pickup=pickup, teach_view=view)
        self.assertFalse(rejected.reliable_center)

    def test_wrist_centroid_tracks_rotated_x_and_o_bodies_without_rim_detection(self):
        center = (120, 90)
        for piece in ('X', 'O'):
            with self.subTest(piece=piece):
                body = np.zeros((180, 240, 3), np.uint8)
                if piece == 'X':
                    cv2.line(body, (78, 48), (162, 132), (0, 0, 255), 16)
                    cv2.line(body, (78, 132), (162, 48), (0, 0, 255), 16)
                else:
                    cv2.circle(body, center, 45, (255, 0, 0), 16)
                cv2.circle(body, center, 25, (0, 140, 255), -1)
                history = WristCentroidWindow()
                for angle in (0, 30, 90, 150):
                    rotation = cv2.getRotationMatrix2D(center, angle, 1)
                    frame = cv2.warpAffine(body, rotation, (240, 180))
                    history.add(*largest_orange_component(wrist_xy_mask(frame), 200))
                self.assertLess(distance(history.stable_center(), center), 0.5)

    def test_wrist_centroid_history_resets_after_loss_or_target_change(self):
        def at(x):
            mask = np.zeros((120, 240), np.uint8)
            cv2.circle(mask, (x, 60), 20, 255, -1)
            return largest_orange_component(mask, 200)

        history = WristCentroidWindow()
        for x in (78, 80, 82):
            history.add(*at(x))
        self.assertEqual(history.stable_center(), (80, 60))
        self.assertEqual(history.estimate()[1], 2)
        history.add(*at(87))
        with self.assertRaisesRegex(OrangeTargetUnavailable, 'unstable'):
            history.stable_center()
        history.add(None, 0)
        with self.assertRaisesRegex(OrangeTargetUnavailable, 'not detected'):
            history.stable_center()
        history.add(*at(80))
        history.add(*at(80))
        history.add(*at(180))
        self.assertEqual(list(history.samples), [(180, 60)])
        history.add(at(180)[0], 2)
        self.assertFalse(history.samples)
        with self.assertRaisesRegex(ValueError, '2 orange candidates'):
            history.stable_center()

    def test_wrist_coarse_rejects_long_thin_edges_but_accepts_clipped_fragments(self):
        frame = np.zeros((160, 240, 3), np.uint8)
        hue = (0, 120, 255)
        color = WristColor((10, 100, 85), (18, 255, 255))
        radius = 25
        cv2.rectangle(frame, (30, 18), (190, 22), hue, -1)
        cv2.rectangle(frame, (30, 0), (190, 4), hue, -1)
        cv2.line(frame, (105, 45), (209, 105), hue, 3)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        self.assertGreater(cv2.countNonZero(orange_mask(hsv, color)[18:23]), 700)
        self.assertEqual(cv2.countNonZero(wrist_orange_mask(hsv, radius, color=color)), 0)
        self.assertEqual(coarse_orange_centers(frame, radius, color=color), [])

        for x in (0, -16):
            with self.subTest(center_x=x):
                clipped = frame.copy()
                cv2.circle(clipped, (x, 110), radius, hue, -1)
                centers = coarse_orange_centers(clipped, radius, color=color)
                self.assertEqual(len(centers), 1)
                u, v = centers[0]
                self.assertLess(u, x + radius)
                self.assertAlmostEqual(v, 110.0)

    def test_wrist_coarse_counts_fragment_pixels_after_cleanup(self):
        frame = np.zeros((160, 240, 3), np.uint8)
        color = WristColor((10, 100, 85), (18, 255, 255))
        radius = 25
        cv2.circle(frame, (-17, 110), radius, (0, 120, 255), -1)
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        self.assertGreater(cv2.countNonZero(orange_mask(hsv, color)), cfg.PICKUP_COARSE_MIN_PIXELS)
        cleaned_pixels = cv2.countNonZero(wrist_orange_mask(hsv, radius, color=color))
        self.assertGreater(cleaned_pixels, 0)
        self.assertEqual(coarse_orange_centers(frame, radius, color=color), [])
        self.assertEqual(len(coarse_orange_centers(frame, radius, min_pixels=cleaned_pixels, color=color)), 1)
        self.assertEqual(coarse_orange_centers(frame, radius, min_pixels=cleaned_pixels + 1, color=color), [])

    def test_wrist_reports_largest_patch_even_when_all_patches_are_below_minimum(self):
        mask = np.zeros((40, 60), np.uint8)
        mask[5:15, 10:28] = 255
        mask[20:30, 33:47] = 255
        self.assertEqual(coarse_orange_patches(mask, 200), ([], 180))
        self.assertEqual(coarse_orange_patches(mask, 180), ([(18.5, 9.5)], 180))
        self.assertEqual(coarse_orange_patches(np.zeros_like(mask), 200), ([], 0))

    def test_wrist_rim_depth_reports_downward_correction_from_orange_top(self):
        frame = np.zeros((180, 240, 3), np.uint8)
        cv2.circle(frame, (120, 90), 26, (0, 165, 255), -1, cv2.LINE_AA)
        matrix = np.array([[400., 0., 120.], [0., 400., 90.], [0., 0., 1.]])
        calibration = WristCalibration(matrix, np.zeros(5), (240, 180))
        # A 26 px rim gives 100 mm of lens-to-top distance and a 40 mm grip Z.
        check = RimDepthCheck(calibration, camera_above_tcp_mm=80.0, piece_top_mm=20.0, target_z_mm=30.0)
        measured, delta = check.correction(frame, hover_radius=25.0)
        self.assertAlmostEqual(measured, 40.0, delta=5.0)
        self.assertAlmostEqual(delta, -10.0, delta=5.0)
        with self.assertRaisesRegex(ValueError, "resolution"):
            check.correction(frame[:, :220])

    def test_grasp_rim_refinement_uses_the_taught_radius(self):
        matrix = np.array([[400., 0., 120.], [0., 400., 90.], [0., 0., 1.]])
        lens = WristCalibration(matrix, np.zeros(5), (240, 180))
        depth = RimDepthCheck(lens, 95.0, 20.0, 13.0, taught_radius_px=30.0)
        frame = np.zeros((180, 240, 3), np.uint8)
        with patch.object(RimDepthCheck, "measure_radius", return_value=26.0):
            measured, delta = depth.correction(frame)
        self.assertAlmostEqual(measured, 25.0)
        self.assertAlmostEqual(delta, 2600 * (1 / 30 - 1 / 26))

    def test_overhead_selects_requested_piece_and_rejects_a_missing_board(self):
        frame = self.scene.render(gripper=(45.0, 95.0, 60.0 + cfg.TAG_TO_EFFECTOR_MM))
        for x, y, color in ((85.0, 85.0, (0, 0, 255)), (155.0, 115.0, (255, 0, 0))):
            u, v = map(round, self.scene.project([[x, y, -20.0]])[0])
            cv2.circle(frame, (u, v), 22, color, -1)
            cv2.circle(frame, (u, v), 9, (0, 140, 255), -1)
        tracker = BoardTracker(self.layout)
        camera, xy = observe_overhead_piece(frame, tracker, "X", (1, 1))
        seen = observe_approach(camera, xy, tracker.gripper_tag, expected_z=60.0)
        self.assertLess(distance(seen.piece_xy, board_geometry.board_to_arm(85, 85)), 3)
        expected_jaws = grip_point_from_arm_plane(*board_geometry.board_to_arm(45, 95))
        self.assertLess(distance(seen.grip_xy, expected_jaws), 4)
        self.assertAlmostEqual(math.hypot(*approach_correction(seen, 60.0)), cfg.APPROACH_STEP_MM)
        with self.assertRaisesRegex(ValueError, "fresh board pose"):
            observe_overhead_piece(np.full_like(frame, 255), tracker, "X", (1, 1))

    def test_overhead_corrections_require_clearance_and_a_stationary_target(self):
        close = ApproachObservation((150, 5), (150, 4.5), 55)
        self.assertIsNone(approach_correction(close, 55))
        with self.assertRaisesRegex(ValueError, "safe hover"):
            approach_correction(ApproachObservation((150, 5), (150, 2), 20), 80)
        with self.assertRaisesRegex(ValueError, "target moved"):
            approach_correction(close, 55, (180, 5))

    def test_overhead_measures_tilted_grip_point_from_the_tag_pose(self):
        tag_x, tag_y, tag_height, tilt = 55.0, 85.0, 215.0, 18.0
        frame = self.scene.render(gripper=(tag_x, tag_y, tag_height), gripper_tilt_deg=tilt)
        tracker = self.tracker_for(frame)
        rotated = tracker.effector(use_tag_pose=True)
        legacy = tracker.effector()
        expected_x = tag_x + cfg.TAG_TO_EFFECTOR_MM * math.sin(math.radians(tilt))
        expected_z = tag_height - cfg.TAG_TO_EFFECTOR_MM * math.cos(math.radians(tilt))
        self.assertAlmostEqual(rotated.board_x, expected_x, delta=6)
        self.assertAlmostEqual(rotated.board_y, tag_y, delta=6)
        self.assertAlmostEqual(rotated.height_mm, expected_z, delta=8)
        self.assertAlmostEqual(rotated.tilt_deg, tilt, delta=3)
        self.assertGreater(abs(legacy.board_x - expected_x), 0.8 * abs(expected_x - tag_x))

    def test_overhead_rejects_excessive_measured_tilt(self):
        with self.assertRaisesRegex(ValueError, "Tag 4 shows 30.0"):
            approach_correction(ApproachObservation((150, 5), (150, 2), 55, 30), 55)

    def test_two_equally_plausible_tag_poses_are_rejected_when_grip_points_differ(self):
        camera = CameraModel(self.scene.matrix, np.eye(3), np.array([[0.], [0.], [400.]]),
                             np.array([[0.], [0.], [-400.]]))
        rotations = (np.array([[0.], [math.pi - 0.12], [0.]]), np.array([[0.], [math.pi + 0.12], [0.]]))
        tag_depth = 400.0 - 60.0 - cfg.TAG_TO_EFFECTOR_MM * math.cos(0.12)
        translations = (np.array([[0.], [0.], [tag_depth]]),) * 2
        errors = np.array([[0.05], [0.06]])
        with patch("vision.camera.cv2.solvePnPGeneric", return_value=(2, rotations, translations, errors)):
            with self.assertRaisesRegex(ValueError, "orientation is ambiguous"):
                locate_effector_from_tag_pose(camera, np.zeros((4, 2)))
            with self.assertRaisesRegex(ValueError, "orientation is ambiguous"):
                locate_effector_from_tag_pose(camera, np.zeros((4, 2)), hover_limits=(45, 75, 25))

    def test_hover_limits_remove_the_incompatible_tag_pose_before_comparing_candidates(self):
        camera = CameraModel(self.scene.matrix, np.eye(3), np.array([[0.], [0.], [400.]]),
                             np.array([[0.], [0.], [-400.]]))
        rotations = (np.array([[0.], [math.pi - 0.9], [0.]]), np.array([[0.], [math.pi - 0.3], [0.]]))
        errors = np.array([[0.05], [0.06]])
        tag = np.zeros((4, 2))
        tag_depth = 400.0 - 60.0 - cfg.TAG_TO_EFFECTOR_MM * math.cos(0.3)
        translations = (np.array([[0.], [0.], [tag_depth]]),) * 2
        with patch("vision.camera.cv2.solvePnPGeneric", return_value=(2, rotations, translations, errors)):
            result = observe_approach(camera, (100, 100), tag, expected_z=60.0)
        self.assertAlmostEqual(result.grip_tilt_deg, math.degrees(0.3))
        self.assertAlmostEqual(result.grip_height_mm, 60.0)

        lower_translations = (np.array([[0.], [0.], [tag_depth + 31.0]]),) * 2
        with patch("vision.camera.cv2.solvePnPGeneric", return_value=(2, rotations, lower_translations, errors)):
            with self.assertRaisesRegex(ValueError, "Tag 4 estimates jaw height and tilt.*Hover requires"):
                observe_approach(camera, (100, 100), tag, expected_z=60.0)

    def test_fixed_wrist_direction_distinguishes_two_tag_poses_with_the_same_tilt(self):
        camera = CameraModel(self.scene.matrix, np.eye(3), np.array([[0.], [0.], [400.]]),
                             np.array([[0.], [0.], [-400.]]))
        angle = math.radians(15.0)
        rotations = (np.array([[0.], [math.pi + angle], [0.]]), np.array([[0.], [math.pi - angle], [0.]]))
        tag_depth = 400.0 - 60.0 - cfg.TAG_TO_EFFECTOR_MM * math.cos(angle)
        translations = (np.array([[0.], [0.], [tag_depth]]),) * 2
        errors = np.array([[0.05], [0.06]])
        tag = np.zeros((4, 2))
        with patch("vision.camera.cv2.solvePnPGeneric", return_value=(2, rotations, translations, errors)):
            result = observe_approach(camera, (100, 100), tag, expected_z=60.0, commanded_yaw_pitch=(90.0, -75.0))

        expected = grip_point_from_arm_plane(*board_geometry.board_to_arm(-cfg.TAG_TO_EFFECTOR_MM * math.sin(angle), 0))
        np.testing.assert_allclose(result.grip_xy, expected)
        self.assertAlmostEqual(result.grip_tilt_deg, 15.0)

    def test_overhead_moves_toward_saved_position_when_piece_is_occluded(self):
        occluded = ApproachObservation(None, (150, 2), 55)
        with self.assertRaisesRegex(ValueError, "use Align XY"):
            approach_correction(occluded, 55)
        self.assertEqual(approach_correction(occluded, 55, (150, 25)), (0, cfg.APPROACH_STEP_MM))
        with self.assertRaisesRegex(ValueError, "safe hover"):
            approach_correction(ApproachObservation(None, (150, 2), 20), 55, (150, 12))

    def test_overhead_does_not_chase_small_changes_in_observed_piece_position(self):
        observation = ApproachObservation((152, 25), (150, 2), 55)
        self.assertEqual(approach_correction(observation, 55, (150, 25)), (0, cfg.APPROACH_STEP_MM))

    def test_wrist_height_fuses_with_overhead_xy_and_clears_on_occlusion(self):
        wrist_scene = Scene((110.0, 120.0, -100.0))
        calibration = WristCalibration(wrist_scene.matrix, np.zeros(5), (WIDTH, HEIGHT))
        wrist = WristTracker(calibration, camera_above_tcp_mm=70.0)
        frame = np.full((HEIGHT, WIDTH), 255, np.uint8)
        wrist_scene.paste(frame, wrist_scene.tag_image(cfg.WRIST_TAG_ID),
                          wrist_scene.square(90.0, 90.0, 0.0, cfg.WRIST_TAG_MM))
        tags, height = wrist.update(frame)
        self.assertEqual(set(tags), {cfg.WRIST_TAG_ID})
        self.assertAlmostEqual(height, 30.0, delta=2.0)

        x, y = 100.0, 120.0
        tag_height = 30.0 + cfg.TAG_TO_EFFECTOR_MM
        tracker = self.tracker_for(self.scene.render(gripper=(x, y, tag_height)))
        effector = tracker.effector(height_mm=height)
        self.assertEqual(effector.height_mm, height)
        self.assertLess(distance((effector.board_x, effector.board_y), (x, y)), 3.0)
        self.assertEqual(wrist.update(np.full_like(frame, 255)), ({}, None))

    def test_board_kept_when_the_arm_hides_tags(self):
        tracker = self.tracker_for(self.scene.render())
        good = tracker.homography.copy()

        tracker.update(self.scene.render(hidden_tags=(1, 2, 3)))
        self.assertTrue(tracker.status.startswith("Holding last position"))
        self.assertTrue(np.allclose(tracker.homography, good))

        # Two tags are still enough to track
        tracker.update(self.scene.render(hidden_tags=(1, 3)))
        self.assertTrue(tracker.status.startswith("Tracking with tags 0 2"))

    def test_setup_clicks_in_any_order(self):
        clicks = self.scene.grid_corner_clicks()
        shuffled = [clicks[3], clicks[0], clicks[2], clicks[1]]
        assigned = board_geometry.assign_clicks_to_tags(shuffled, self.board_tags)
        for tag_id in clicks:
            self.assertEqual(assigned[tag_id], clicks[tag_id])
        self.assertIsNone(board_geometry.assign_clicks_to_tags([clicks[0], clicks[0]], self.board_tags))

    def test_layout_save_and_load(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "layout.json"
            board_geometry.save_layout(self.layout, path)
            self.assertEqual(board_geometry.load_layout(path), self.layout)

    def test_board_to_arm_frame(self):
        # Middle cell at BOARD_CENTER_ARM_MM; cell 0,0 is far-left from the base, cell 2,2 near-right
        center = board_geometry.cell_center_arm(1, 1)
        far_left = board_geometry.cell_center_arm(0, 0)
        near_right = board_geometry.cell_center_arm(2, 2)
        self.assertEqual(center, cfg.BOARD_CENTER_ARM_MM)
        self.assertEqual(far_left, (center[0] + cfg.CELL_MM, center[1] + cfg.CELL_MM))
        self.assertEqual(near_right, (center[0] - cfg.CELL_MM, center[1] - cfg.CELL_MM))

        arm_x, arm_y = board_geometry.board_to_arm(37.0, 121.0)
        self.assertEqual(board_geometry.arm_to_board(arm_x, arm_y), (37.0, 121.0))


if __name__ == "__main__":
    unittest.main()
