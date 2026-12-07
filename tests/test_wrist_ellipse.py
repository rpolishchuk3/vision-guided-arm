import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from gui.wrist_ellipse_preview import WristEllipsePreview
from gui.wrist_preview import WristPreview
from vision.wrist_ellipse import (GripperExclusion, fit_wrist_circle, fit_wrist_cylinder, load_gripper_exclusion,
                                  save_gripper_exclusion, save_wrist_capture)


class WristEllipseTests(unittest.TestCase):
    def test_ellipse_center_is_consistent_with_clear_jaw_occluded_and_frame_clipped_views(self):
        for x, jaw in ((190, None), (190, (210, 260)), (190, (157, 223)), (34, None)):
            with self.subTest(center=x, jaw=jaw):
                mask = np.zeros((300, 400), np.uint8)
                cv2.ellipse(mask, (x, 150), (63, 56), 27, 0, 360, 255, -1)
                exclusion = np.zeros_like(mask)
                if jaw is not None:
                    exclusion[:, jaw[0]:jaw[1]] = 255
                    mask[exclusion != 0] = 0
                fit, message = fit_wrist_cylinder(mask, exclusion)
                self.assertIsNotNone(fit, message)
                self.assertAlmostEqual(fit.center[0], x, delta=1)
                self.assertAlmostEqual(fit.center[1], 150, delta=1)
                self.assertGreater(fit.visible_iou, 0.96)
                self.assertLess(fit.median_residual_px, 0.5)

    def test_masked_interior_is_not_counted_as_missing_orange(self):
        mask = np.zeros((300, 400), np.uint8)
        exclusion = np.zeros_like(mask)
        cv2.circle(mask, (190, 150), 65, 255, -1)
        cv2.circle(exclusion, (190, 150), 53, 255, -1)
        area = cv2.countNonZero(mask)
        mask[exclusion != 0] = 0
        self.assertLess(cv2.countNonZero(mask) / area, 0.35)
        fit, message = fit_wrist_cylinder(mask, exclusion)
        self.assertIsNotNone(fit, message)
        self.assertGreater(fit.visible_iou, 0.96)
        self.assertAlmostEqual(fit.center[0], 190, delta=1)

    def test_keeps_ellipse_despite_outliers_and_rejects_unaccounted_missing_region(self):
        mask = np.zeros((300, 400), np.uint8)
        exclusion = np.zeros_like(mask)
        cv2.ellipse(mask, (190, 150), (63, 56), 27, 0, 360, 255, -1)
        cv2.circle(mask, (244, 106), 13, 255, -1)
        fit, message = fit_wrist_cylinder(mask, exclusion)
        self.assertIsNotNone(fit, message)
        self.assertAlmostEqual(fit.center[0], 190, delta=1)
        cv2.rectangle(mask, (150, 109), (226, 185), 0, -1)
        fit, message = fit_wrist_cylinder(mask, exclusion)
        self.assertIsNone(fit)
        self.assertIn('visible IoU', message)

    def test_rejects_an_unsupported_arc_and_ambiguous_handles(self):
        mask = np.zeros((300, 400), np.uint8)
        exclusion = np.zeros_like(mask)
        cv2.circle(mask, (190, 150), 60, 255, -1)
        exclusion[:, 211:] = 255
        exclusion[:, :179] = 255
        fit, _ = fit_wrist_cylinder(mask, exclusion)
        self.assertIsNone(fit)
        fit, message = fit_wrist_cylinder(mask, np.full_like(mask, 255))
        self.assertIsNone(fit)
        self.assertIn('No orange rim points', message)
        mask.fill(0)
        exclusion.fill(0)
        cv2.circle(mask, (100, 150), 42, 255, -1)
        cv2.circle(mask, (280, 150), 42, 255, -1)
        fit, message = fit_wrist_cylinder(mask, exclusion)
        self.assertIsNone(fit)
        self.assertIn('Multiple plausible', message)

    def test_mask_round_trip_and_lossless_capture(self):
        jaws = (((3, 2), (9, 2), (9, 8), (3, 8)), ((12, 2), (17, 2), (17, 8), (12, 8)))
        exclusion = GripperExclusion(1, (20, 12), jaws)
        frame = np.arange(20 * 12 * 3, dtype=np.uint8).reshape((12, 20, 3))
        with TemporaryDirectory() as directory:
            root = Path(directory)
            settings = root / 'mask.json'
            save_gripper_exclusion(exclusion, settings)
            self.assertEqual(load_gripper_exclusion(1, (20, 12), settings), exclusion)
            self.assertIsNone(load_gripper_exclusion(1, (30, 12), settings))
            other = GripperExclusion(0, (20, 12), jaws[:1])
            save_gripper_exclusion(other, settings)
            self.assertEqual(load_gripper_exclusion(1, (20, 12), settings), exclusion)
            capture = save_wrist_capture([frame], exclusion, None, root=root, model='circle')
            np.testing.assert_array_equal(cv2.imread(str(capture / 'frame-01.png')), frame)
            self.assertEqual(json.loads((capture / 'capture.json').read_text())['model'], 'circle')
        mask = exclusion.image()
        self.assertEqual((mask[4, 5], mask[4, 10], mask[4, 14]), (255, 0, 255))
        with self.assertRaises(ValueError):
            GripperExclusion(1, (20, 12), jaws, s6_us=1600)

    def test_radius_constraint_resolves_ellipse_ambiguity_for_a_noisy_occluded_circle(self):
        y, x = np.indices((360, 480))
        dx, dy = x - 220, y - 180
        angle = np.arctan2(dy, dx)
        boundary = 62.5 + 1.5 * np.sin(2 * angle + 3) + 0.4 * np.cos(3 * angle + 4.25) + 1.2 * np.sin(5 * angle + 0.25)
        hidden = dx * math.cos(0.32) + dy * math.sin(0.32) > 5.7
        exclusion = hidden.astype(np.uint8) * 255
        mask = ((np.hypot(dx, dy) <= boundary) & ~hidden).astype(np.uint8) * 255
        ellipse, message = fit_wrist_cylinder(mask, exclusion)
        self.assertIsNone(ellipse)
        self.assertIn('Multiple plausible ellipse centers', message)

        circle, message = fit_wrist_circle(mask, exclusion)
        self.assertIsNotNone(circle, message)
        self.assertLess(math.dist(circle.center, (220, 180)), 1.5)
        self.assertAlmostEqual(circle.radius, 62.5, delta=1)
        self.assertGreater(circle.visible_iou, 0.95)
        self.assertLess(circle.median_residual_px, 1)

    def test_circle_radius_stays_in_range_for_the_visible_rim(self):
        for radius, accepted in ((54, False), (57, True), (62, True), (68, True), (72, False)):
            with self.subTest(radius=radius):
                mask = np.zeros((300, 400), np.uint8)
                cv2.circle(mask, (190, 150), radius, 255, -1)
                circle, message = fit_wrist_circle(mask, np.zeros_like(mask))
                if accepted:
                    self.assertIsNotNone(circle, message)
                    self.assertLessEqual(57, circle.radius)
                    self.assertLessEqual(circle.radius, 68)
                    self.assertLess(math.dist(circle.center, (190, 150)), 0.5)
                else:
                    self.assertIsNone(circle)

    def test_circle_competition_reports_distinct_centers_and_fit_quality(self):
        mask = np.zeros((360, 480), np.uint8)
        cv2.circle(mask, (125, 160), 62, 255, -1)
        cv2.circle(mask, (335, 160), 63, 255, -1)
        circle, message = fit_wrist_circle(mask, np.zeros_like(mask))
        self.assertIsNone(circle)
        self.assertIn('Multiple plausible circle centers', message)
        self.assertIn('Center (125.0, 160.0)', message)
        self.assertIn('Center (335.0, 160.0)', message)
        self.assertEqual(message.count('radius'), 2)
        self.assertEqual(message.count('residual'), 2)
        self.assertEqual(message.count('visible IoU'), 2)

    def test_circle_requires_visible_overlap_outside_the_exclusion(self):
        mask = np.zeros((300, 400), np.uint8)
        cv2.circle(mask, (190, 150), 62, 255, -1)
        exclusion = np.zeros_like(mask)
        cv2.circle(exclusion, (190, 150), 50, 255, -1)
        mask[exclusion != 0] = 0
        circle, message = fit_wrist_circle(mask, exclusion)
        self.assertIsNotNone(circle, message)
        self.assertGreater(circle.visible_iou, 0.97)
        circle, message = fit_wrist_circle(mask, np.zeros_like(mask))
        self.assertIsNone(circle)
        self.assertIn('visible IoU', message)

    def test_mask_editor_maps_preview_clicks_to_native_pixels_and_requires_open_s6(self):
        editor = object.__new__(WristEllipsePreview)
        row = {'pulse': 1600, 'busy': False, 'awaiting': False, 'job': None}
        app = SimpleNamespace(rows={6: row}, motion_locked=False, ready=True)
        frame = np.zeros((200, 300, 3), np.uint8)
        editor.preview = SimpleNamespace(
            camera=1, panel=SimpleNamespace(app=app, remaining=0, wrist_jog=None, pick_lift=SimpleNamespace(active=False)),
            sampling=False, discard_frames=0,
            frames=[frame], photo=SimpleNamespace(width=lambda: 150, height=lambda: 100),
            pose_signature=((6, 1600),), pwm_signature=lambda: ((6, row['pulse']),))
        editor.edit_frame = None
        editor.edit_controls = Mock()
        editor.enabled = Mock()
        editor.notice = Mock()
        editor.polygons, editor.vertices = [], []
        editor.begin_mask()
        self.assertFalse(editor.editing)
        row['pulse'] = 1100
        editor.begin_mask()
        self.assertFalse(editor.editing)
        editor.preview.pose_signature = ((6, 1100),)
        editor.begin_mask()
        self.assertTrue(editor.editing)
        for x, y in ((5, 10), (30, 10), (30, 40)):
            editor.add_vertex(SimpleNamespace(x=x, y=y))
        with patch('gui.wrist_ellipse_preview.save_gripper_exclusion') as save:
            editor.save_mask()
        save.assert_called_once_with(GripperExclusion(1, (300, 200), (((10, 20), (60, 20), (60, 80)),)))
        self.assertFalse(editor.editing)

    def test_experimental_preview_keeps_raw_frames_and_uses_no_teach_reference(self):
        preview = object.__new__(WristPreview)
        preview.camera = 1
        preview.color = None
        preview.source = Mock()
        raw = np.zeros((200, 300, 3), np.uint8)
        preview.source.read.return_value = raw.copy()
        overlay = np.full_like(raw, 255)
        preview.ellipse_preview = Mock()
        preview.ellipse_preview.enabled.get.return_value = True
        preview.ellipse_preview.render.return_value = (overlay, 'ellipse diagnostics')
        preview.panel = Mock()
        preview.panel.camera_index.return_value = 1
        preview.panel.app.rows = {}
        preview.panel.app.motion_locked = False
        preview.frames = []
        preview.pose_signature = None
        preview.discard_frames = 0
        preview.geometry_adjusted = True
        for attr in ('status', 'pixel_status', 'rim_status', 'image', 'after'):
            setattr(preview, attr, Mock())
        with patch('gui.wrist_preview.tk.PhotoImage'):
            preview.refresh()
        preview.panel.preview_reference.assert_not_called()
        preview.ellipse_preview.render.assert_called_once()
        preview.status.configure.assert_called_once_with(text='ellipse diagnostics')
        np.testing.assert_array_equal(preview.frames[0], raw)
