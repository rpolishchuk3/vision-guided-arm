from dataclasses import replace
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import cv2
import numpy as np

from gui.wrist_ellipse_preview import WristEllipsePreview
from vision.pickup import OrangeTargetUnavailable
from vision.wrist_circle import (WristCircleDetector, WristCircleSeries, circle_mode_at_height, circle_radius_defaults,
                                 load_circle_detector, measure_circle_radius, save_circle_detector)
from vision.wrist_ellipse import GripperExclusion, save_gripper_exclusion
from vision.wrist_profile import WristColor


def fixture_mask():
    return GripperExclusion(0, (640, 480), (((0, 456), (639, 456), (639, 479), (0, 479)),))


def orange_frame(center, radius):
    frame = np.zeros((480, 640, 3), np.uint8)
    cv2.circle(frame, center, radius, (0, 140, 255), -1)
    return frame


class WristCircleTests(unittest.TestCase):
    def test_preview_selects_circle_range_from_fk_height(self):
        panel = SimpleNamespace(app=SimpleNamespace(cartesian=SimpleNamespace(current_pose=None)))
        preview = object.__new__(WristEllipsePreview)
        preview.preview = SimpleNamespace(panel=panel, camera=0)
        with patch('gui.wrist_ellipse_preview.load_circle_detector') as load:
            for z, mode, bounds in ((59.9, 'Hover', (57, 68)), (35.2, 'Lower', (70, 85))):
                panel.app.cartesian.current_pose = SimpleNamespace(tcp=(139, 0, z))
                load.return_value = WristCircleDetector(mode, fixture_mask(), None, *circle_radius_defaults(mode))
                self.assertEqual(preview.circle_detector((640, 480)).bounds, bounds)
                load.assert_called_with(0, (640, 480), mode)
        with self.assertRaisesRegex(ValueError, 'Hover Z 60'):
            circle_mode_at_height(44)

    def test_saved_radius_and_confirmation_are_independent_and_mask_changes_invalidate_both(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            masks = root / 'mask.json'
            settings = root / 'circle.json'
            save_gripper_exclusion(fixture_mask(), masks)
            with patch('vision.wrist_circle.load_wrist_color', return_value=None):
                def load(mode):
                    return load_circle_detector(0, (640, 480), mode, path=settings, mask_path=masks)

                hover = replace(load('Hover'), nominal=63.35)
                lower = replace(load('Lower'), nominal=78.20)
                save_circle_detector(replace(hover, confirmed_signature=hover.signature), settings)
                save_circle_detector(lower, settings)
                self.assertTrue(load('Hover').confirmed)
                self.assertEqual(load('Hover').nominal, 63.35)
                self.assertEqual(load('Lower').nominal, 78.20)
                self.assertFalse(load('Lower').confirmed)
                save_circle_detector(replace(lower, confirmed_signature=lower.signature), settings)
                self.assertTrue(load('Lower').confirmed)
                changed = replace(fixture_mask(), polygons=(((0, 450), (639, 450), (639, 479), (0, 479)),))
                save_gripper_exclusion(changed, masks)
                self.assertFalse(load('Hover').confirmed)
                self.assertFalse(load('Lower').confirmed)

    def test_changed_hsv_or_radius_requires_new_confirmation(self):
        detector = WristCircleDetector('Lower', fixture_mask(), None, *circle_radius_defaults('Lower'))
        detector = replace(detector, confirmed_signature=detector.signature)
        self.assertTrue(detector.confirmed)
        self.assertFalse(replace(detector, color=WristColor((8, 100, 70), (20, 255, 255))).confirmed)
        self.assertFalse(replace(detector, nominal=78).confirmed)

    def test_radius_measurement_requires_a_clear_stationary_circle(self):
        for mode, radius in (('Hover', 63), ('Lower', 78)):
            with self.subTest(mode=mode):
                detector = WristCircleDetector(mode, fixture_mask(), None, *circle_radius_defaults(mode))
                frame = orange_frame((320, 270), radius)
                self.assertAlmostEqual(measure_circle_radius([frame] * 4, detector), radius, delta=1)
                overlapping = replace(fixture_mask(), polygons=(((310, 250), (330, 250), (330, 300), (310, 300)),))
                masked = replace(detector, exclusion=overlapping)
                # The fitted rim is still complete, but radius capture requires an unmasked interior.
                self.assertIsNotNone(masked.fit(masked.segment(frame))[0])
                with self.assertRaisesRegex(ValueError, 'outside the gripper mask'):
                    measure_circle_radius([frame] * 4, masked)

    def test_circle_center_survives_noise_and_20_to_50_percent_masking_at_both_heights(self):
        y, x = np.indices((480, 640))
        center = (320, 375)
        rng = np.random.default_rng(14)
        for mode, radius in (('Hover', 63), ('Lower', 78)):
            frame = orange_frame(center, radius)
            for u, v in rng.integers((10, 10), (620, 460), size=(35, 2)):
                cv2.circle(frame, (int(u), int(v)), 2, (0, 140, 255), -1)
            detector = WristCircleDetector(mode, fixture_mask(), None, *circle_radius_defaults(mode))
            baseline, status = detector.fit(detector.segment(frame))
            self.assertIsNotNone(baseline, status)
            disk = np.hypot(x - center[0], y - center[1]) <= radius
            for fraction in (0.2, 0.3, 0.4, 0.5):
                with self.subTest(mode=mode, fraction=fraction):
                    cutoff = int(np.quantile(x[disk], 1 - fraction))
                    jaw = ((cutoff, 285), (480, 285), (480, 474), (cutoff, 474))
                    masked = replace(detector, exclusion=replace(detector.exclusion, polygons=(*detector.exclusion.polygons, jaw)))
                    component, status, _ = masked.observation(frame)
                    self.assertIsNotNone(component, status)
                    self.assertEqual(component.center_quality, 'circle fit')
                    self.assertTrue(component.occluded)
                    self.assertFalse(component.clipped)
                    self.assertLess(math.dist(component.center, baseline.center), 1)
            series = WristCircleSeries(detector)
            for _ in range(4):
                series.add(frame)
            self.assertTrue(series.stable().reliable_center)
            series.add(np.zeros_like(frame))
            with self.assertRaises(OrangeTargetUnavailable):
                series.stable()
