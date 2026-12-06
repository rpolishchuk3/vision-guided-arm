from pathlib import Path
import sys
import unittest
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import vision_config as cfg
from vision import cameras


class FakeClock:
    """Time that moves only when a frame is read or something sleeps."""

    def __init__(self):
        self.now = 0.0

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.now = self.now + seconds


class TaggedFrame(np.ndarray):
    """A blank frame that carries the tag ids it 'shows', read by fake_detect."""


def frame_with(tag_ids, width=640, height=480):
    frame = np.zeros((height, width, 3), dtype=np.uint8).view(TaggedFrame)
    frame.tag_ids = tag_ids
    return frame


def fake_detect(detector, frame):
    tags = {}
    for tag_id in frame.tag_ids:
        tags[tag_id] = np.zeros((4, 2))
    return tags


class FakeCapture:
    """VideoCapture stand-in. Each read takes 0.1 s of fake time. During the first warmup_s it
    returns warmup_frame (dark, no tags), then frame on every read. dead: every read fails."""

    def __init__(self, clock, opened=True, frame=None, warmup_frame=None, warmup_s=1.5, dead=False):
        self.clock = clock
        self.opened = opened
        self.frame = frame
        self.warmup_frame = warmup_frame
        self.warmup_s = warmup_s
        self.dead = dead
        self.released = False
        self.start = clock.now

    def isOpened(self):
        return self.opened

    def read(self):
        self.clock.now = self.clock.now + 0.1
        if self.dead:
            return False, None
        if self.warmup_frame is not None and self.clock.now - self.start < self.warmup_s:
            return True, self.warmup_frame
        return True, self.frame

    def release(self):
        self.released = True


class OverheadSearchTests(unittest.TestCase):
    def setUp(self):
        self.calls = []
        self.captures = {}
        self.fake_clock = FakeClock()
        self.said = []
        patcher = mock.patch.object(cameras, "detect_tags", fake_detect)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.addCleanup(cameras.release_all)

    def factory(self, index, backend):
        self.calls.append((index, backend))
        capture = self.captures.get(index)
        if capture is None:
            return FakeCapture(self.fake_clock, opened=False)
        # The warm-up starts when the camera is opened
        capture.start = self.fake_clock.now
        return capture

    def search(self, index=None):
        return cameras.open_overhead(index, capture_factory=self.factory, detector=object(), say=self.said.append,
                                     clock=self.fake_clock.clock, sleep=self.fake_clock.sleep)

    def test_picks_the_firewire_camera_with_the_most_board_tags(self):
        self.captures = {
            0: FakeCapture(self.fake_clock, frame=frame_with((0, 1))),
            2: FakeCapture(self.fake_clock, frame=frame_with((0, 1, 2, 4), 1024, 768)),
            3: FakeCapture(self.fake_clock, frame=frame_with((3,))),
        }
        capture, index, resolution = self.search()
        self.assertEqual(index, 2)
        self.assertEqual(resolution, (1024, 768))
        self.assertIs(capture, self.captures[2])
        # Every camera is opened with FireWire, never with the default backend
        for called_index, backend in self.calls:
            self.assertEqual(backend, cv2.CAP_FIREWIRE)
        # The weaker cameras are released, the chosen one stays open
        self.assertTrue(self.captures[0].released)
        self.assertTrue(self.captures[3].released)
        self.assertFalse(self.captures[2].released)
        self.assertIn("3 of 4 board tags visible", self.said[-2])

    def test_dark_warm_up_frames_are_not_counted(self):
        # Camera 0 shows the whole board only during its warm-up, camera 1 only after it
        self.captures = {
            0: FakeCapture(self.fake_clock, frame=frame_with(()), warmup_frame=frame_with((0, 1, 2, 3)),
                           warmup_s=cfg.OVERHEAD_WARMUP_S),
            1: FakeCapture(self.fake_clock, frame=frame_with((0, 1, 2, 3)), warmup_frame=frame_with(()),
                           warmup_s=cfg.OVERHEAD_WARMUP_S - 0.05),
        }
        capture, index, resolution = self.search()
        self.assertEqual(index, 1)

    def test_whole_board_stops_the_search(self):
        self.captures = {0: FakeCapture(self.fake_clock, frame=frame_with((0, 1, 2, 3))),
                         1: FakeCapture(self.fake_clock, frame=frame_with((0, 1, 2, 3)))}
        capture, index, resolution = self.search()
        self.assertEqual(index, 0)
        self.assertEqual([call[0] for call in self.calls], [0])

    def test_no_tags_anywhere_still_opens_index_0(self):
        self.captures = {0: FakeCapture(self.fake_clock, frame=frame_with(())),
                         1: FakeCapture(self.fake_clock, frame=frame_with(()))}
        capture, index, resolution = self.search()
        self.assertEqual(index, 0)
        self.assertIs(capture, self.captures[0])
        self.assertTrue(self.captures[1].released)
        self.assertIn("0 of 4 board tags", self.said[-2])
        self.assertIn("shown anyway", self.said[-1])

    def test_no_firewire_camera_names_the_programs_that_may_hold_it(self):
        with self.assertRaises(cameras.CameraError) as raised:
            self.search()
        message = str(raised.exception)
        self.assertIn("Only one program can use the FireWire camera", message)
        for name in ("goto_point", "teach_points", "viewer"):
            self.assertIn(name, message)
        self.assertIn("unplug the FireWire cable", message)

    def test_a_camera_that_sends_no_frames_is_released_and_explained(self):
        self.captures = {0: FakeCapture(self.fake_clock, dead=True)}
        with self.assertRaisesRegex(cameras.CameraError, "index 0 opened but sent no frames"):
            self.search()
        self.assertTrue(self.captures[0].released)

    def test_an_explicit_index_tries_only_that_camera(self):
        self.captures = {1: FakeCapture(self.fake_clock, frame=frame_with((0,)))}
        capture, index, resolution = self.search(1)
        self.assertEqual(index, 1)
        self.assertEqual(self.calls, [(1, cv2.CAP_FIREWIRE)])

    def test_reading_stops_with_the_hint_after_the_retries(self):
        capture = FakeCapture(self.fake_clock, dead=True)
        with self.assertRaisesRegex(cameras.CameraError, "another program may be holding it"):
            cameras.read_frame(capture)

    def test_wrist_camera_opens_with_v4l2(self):
        self.captures = {1: FakeCapture(self.fake_clock)}
        cameras.open_wrist(1, capture_factory=self.factory, say=self.said.append)
        self.assertEqual(self.calls, [(1, cv2.CAP_V4L2)])

    def test_release_all_releases_every_open_capture(self):
        self.captures = {0: FakeCapture(self.fake_clock), 1: FakeCapture(self.fake_clock)}
        first = cameras.open_capture(0, "v4l2", self.factory)
        second = cameras.open_capture(1, "firewire", self.factory)
        cameras.release_all()
        self.assertTrue(first.released)
        self.assertTrue(second.released)


if __name__ == "__main__":
    unittest.main()
