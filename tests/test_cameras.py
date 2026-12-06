from pathlib import Path
import sys
import unittest
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vision import cameras


class FakeCapture:
    """VideoCapture stand-in: opens or not, and returns the given frames in turn."""

    def __init__(self, opened, frames):
        self.opened = opened
        self.frames = list(frames)
        self.released = False

    def isOpened(self):
        return self.opened

    def read(self):
        if not self.frames:
            return False, None
        return True, self.frames.pop(0)

    def release(self):
        self.released = True


class FakeDetector:
    """Stands in for the ArUco detector: each fake frame carries the tag ids it 'shows'."""


def fake_detect(detector, frame):
    tags = {}
    for tag_id in frame.tag_ids:
        tags[tag_id] = np.zeros((4, 2))
    return tags


class TaggedFrame(np.ndarray):
    pass


def frame_with(tag_ids, width=640, height=480):
    frame = np.zeros((height, width, 3), dtype=np.uint8).view(TaggedFrame)
    frame.tag_ids = tag_ids
    return frame


class OverheadSearchTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.captures = {}
        patcher = mock.patch.object(cameras, "detect_tags", fake_detect)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(cameras.release_all)

    def factory(self, index, backend):
        self.calls.append((index, backend))
        return self.captures[index]

    def test_picks_the_firewire_camera_that_sees_the_whole_board(self):
        self.captures = {
            0: FakeCapture(True, [frame_with((0, 1))] * 3),
            1: FakeCapture(False, []),
            2: FakeCapture(True, [frame_with(()), frame_with((0, 1, 2, 3, 4), 1024, 768)]),
            3: FakeCapture(True, [frame_with((0, 1, 2, 3))]),
        }
        said = []
        capture, index, resolution = cameras.open_overhead(None, capture_factory=self.factory,
                                                           detector=FakeDetector(), say=said.append)
        self.assertEqual(index, 2)
        self.assertEqual(resolution, (1024, 768))
        self.assertIs(capture, self.captures[2])
        # Every camera is opened with FireWire, never with the default backend
        for called_index, backend in self.calls:
            self.assertEqual(backend, cv2.CAP_FIREWIRE)
        # The camera that only saw two tags was released, and the search stopped at index 2
        self.assertTrue(self.captures[0].released)
        self.assertEqual([call[0] for call in self.calls], [0, 1, 2])
        self.assertIn("index 2", said[0])

    def test_refuses_when_no_firewire_camera_sees_the_board(self):
        self.captures = {0: FakeCapture(True, [frame_with((0, 1, 2))] * 20), 1: FakeCapture(False, []),
                         2: FakeCapture(False, []), 3: FakeCapture(False, [])}
        with self.assertRaisesRegex(cameras.CameraError, "sees all four board tags"):
            cameras.open_overhead(None, capture_factory=self.factory, detector=FakeDetector(), say=print)
        self.assertTrue(self.captures[0].released)

    def test_no_firewire_camera_at_all_suggests_replugging(self):
        self.captures = {0: FakeCapture(False, []), 1: FakeCapture(False, []),
                         2: FakeCapture(False, []), 3: FakeCapture(False, [])}
        with self.assertRaisesRegex(cameras.CameraError, "unplug the FireWire cable"):
            cameras.open_overhead(None, capture_factory=self.factory, detector=FakeDetector(), say=print)

    def test_an_explicit_index_tries_only_that_camera(self):
        self.captures = {1: FakeCapture(True, [frame_with((0, 1, 2, 3))])}
        capture, index, resolution = cameras.open_overhead(1, capture_factory=self.factory,
                                                           detector=FakeDetector(), say=lambda text: None)
        self.assertEqual(index, 1)
        self.assertEqual(self.calls, [(1, cv2.CAP_FIREWIRE)])

    def test_wrist_camera_opens_with_v4l2(self):
        self.captures = {1: FakeCapture(True, [])}
        cameras.open_wrist(1, capture_factory=self.factory, say=lambda text: None)
        self.assertEqual(self.calls, [(1, cv2.CAP_V4L2)])

    def test_release_all_releases_every_open_capture(self):
        self.captures = {0: FakeCapture(True, []), 1: FakeCapture(True, [])}
        first = cameras.open_capture(0, "v4l2", self.factory)
        second = cameras.open_capture(1, "firewire", self.factory)
        cameras.release_all()
        self.assertTrue(first.released)
        self.assertTrue(second.released)


if __name__ == "__main__":
    unittest.main()
