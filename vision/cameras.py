"""Open the two cameras with the right OpenCV backend, and always release them.

The overhead camera is a FireWire (libdc1394) camera and the wrist camera is USB (V4L2). A plain
cv2.VideoCapture(0) tries V4L2 first, so "camera 0" was sometimes the wrist camera and only fell
back to FireWire when /dev/video0 was busy. Here the overhead camera is only ever opened with
CAP_FIREWIRE, and the search keeps the FireWire camera that sees all four board tags. There is no
fallback to another camera.

Every capture opened here is remembered and released at interpreter exit, which also covers
Ctrl+C and uncaught errors. A FireWire camera can stay reserved after a crash, so a failed open
prints a hint to replug the FireWire cable.
"""

import atexit

import cv2

from config import vision_config as cfg
from vision.markers import BOARD_TAG_IDS, create_detector, detect_tags


# Backend names used in config/vision_config.py, mapped to OpenCV constants
BACKENDS = {
    "firewire": cv2.CAP_FIREWIRE,
    "v4l2": cv2.CAP_V4L2,
}

FIREWIRE_HINT = ("If the FireWire camera is connected, it may still be reserved by a program that crashed. "
                 "Close other camera programs, unplug the FireWire cable, wait a few seconds and plug it back in.")

# Captures opened through this module that have not been released yet
_open_captures = []


class CameraError(RuntimeError):
    """No suitable camera could be opened. The message says what to check."""


def backend_constant(name):
    """OpenCV backend constant for a backend name from the config."""

    if name not in BACKENDS:
        raise CameraError("Unknown camera backend '{}'. Use one of: {}.".format(name, ", ".join(sorted(BACKENDS))))
    return BACKENDS[name]


def open_capture(index, backend_name, capture_factory=cv2.VideoCapture):
    """Open one camera with an explicit backend. Returns the capture or None when it does not open."""

    capture = capture_factory(index, backend_constant(backend_name))
    if not capture.isOpened():
        capture.release()
        return None
    _open_captures.append(capture)
    return capture


def release(capture):
    """Release a capture opened by open_capture. Releasing twice is harmless."""

    if capture is None:
        return
    capture.release()
    if capture in _open_captures:
        _open_captures.remove(capture)


def release_all():
    """Release every capture still open. Runs at interpreter exit."""

    while _open_captures:
        capture = _open_captures.pop()
        try:
            capture.release()
        except cv2.error:
            # Already gone, for example after the cable was pulled
            pass


atexit.register(release_all)


def frame_resolution(frame):
    """(width, height) of a frame."""

    height = frame.shape[0]
    width = frame.shape[1]
    return width, height


def sees_all_board_tags(frame, detector):
    """True when board tags 0 to 3 are all visible in the frame."""

    tags = detect_tags(detector, frame)
    for tag_id in BOARD_TAG_IDS:
        if tag_id not in tags:
            return False
    return True


def probe_for_board(capture, frame_count, detector):
    """Read up to frame_count frames. Returns the first frame that shows all four board tags,
    or None. Also returns how many frames were read at all."""

    frames_read = 0
    for attempt in range(frame_count):
        ok, frame = capture.read()
        if not ok or frame is None:
            continue
        frames_read = frames_read + 1
        if sees_all_board_tags(frame, detector):
            return frame, frames_read
    return None, frames_read


def open_overhead(index=None, *, capture_factory=cv2.VideoCapture, detector=None, say=print):
    """Open the overhead FireWire camera. With index None, try OVERHEAD_CAMERA_SEARCH_INDICES and
    keep the first camera that sees all four board tags. With an index, use only that one, and
    still require the board. Returns (capture, index, (width, height)). Raises CameraError
    instead of falling back to another camera."""

    if detector is None:
        detector = create_detector()
    if index is None:
        indices = tuple(cfg.OVERHEAD_CAMERA_SEARCH_INDICES)
    else:
        indices = (index,)
    backend = cfg.OVERHEAD_CAMERA_BACKEND

    # Step 1: try each index and keep the first that sees the whole board
    opened_without_board = []
    for candidate in indices:
        capture = open_capture(candidate, backend, capture_factory)
        if capture is None:
            continue
        frame, frames_read = probe_for_board(capture, cfg.OVERHEAD_PROBE_FRAMES, detector)
        if frame is not None:
            width, height = frame_resolution(frame)
            say("Overhead camera: backend {} (CAP_FIREWIRE), index {}, {}x{}.".format(backend, candidate, width, height))
            return capture, candidate, (width, height)
        release(capture)
        if frames_read == 0:
            opened_without_board.append("{} (no frames)".format(candidate))
        else:
            opened_without_board.append("{} (board tags 0 to 3 not all visible)".format(candidate))

    # Step 2: explain what went wrong
    tried = ", ".join(str(candidate) for candidate in indices)
    if opened_without_board:
        raise CameraError("No FireWire camera sees all four board tags. Opened: {}. Check that the board is "
                          "under the camera, lit, and that tags 0 to 3 are not covered.".format(
                              ", ".join(opened_without_board)))
    raise CameraError("No FireWire camera opened at index {}. {}".format(tried, FIREWIRE_HINT))


def open_wrist(index=None, *, capture_factory=cv2.VideoCapture, say=print):
    """Open the USB wrist camera with V4L2. Returns the capture. Raises CameraError."""

    if index is None:
        index = cfg.WRIST_CAMERA_INDEX
    backend = cfg.WRIST_CAMERA_BACKEND
    capture = open_capture(index, backend, capture_factory)
    if capture is None:
        raise CameraError("Could not open the wrist camera (backend {}, index {}). Check the USB cable and "
                          "try another --wrist-camera index.".format(backend, index))
    say("Wrist camera: backend {} (CAP_V4L2), index {}.".format(backend, index))
    return capture


def check_cameras(wrist_index=None):
    """Open the overhead camera (and the wrist camera when wrist_index is given), print what was
    chosen, and show live frames with the detected tags until q or Esc. Moves nothing."""

    detector = create_detector()
    overhead, index, resolution = open_overhead(None, detector=detector)
    wrist = None
    try:
        if wrist_index is not None:
            wrist = open_wrist(wrist_index)
        print("Showing the cameras. Press q or Esc in a window to close.")
        while True:
            ok, frame = overhead.read()
            if ok and frame is not None:
                tags = detect_tags(detector, frame)
                for tag_id in tags:
                    corners = tags[tag_id].astype(int)
                    cv2.polylines(frame, [corners], True, (0, 255, 0), 2)
                    cv2.putText(frame, "id " + str(tag_id), (int(corners[0][0]), int(corners[0][1]) - 8),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                cv2.imshow("Overhead (FireWire index {})".format(index), frame)
            if wrist is not None:
                ok, wrist_frame = wrist.read()
                if ok and wrist_frame is not None:
                    cv2.imshow("Wrist (V4L2 index {})".format(wrist_index), wrist_frame)
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("q"), 27):
                break
    finally:
        release(wrist)
        release(overhead)
        cv2.destroyAllWindows()


if __name__ == "__main__":
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Check which cameras open: python -m vision.cameras [--wrist 1]")
    parser.add_argument("--wrist", type=int, default=None, metavar="INDEX",
                        help="also open the USB wrist camera at this V4L2 index")
    arguments = parser.parse_args()
    try:
        check_cameras(arguments.wrist)
    except CameraError as exc:
        sys.exit(str(exc))
    except KeyboardInterrupt:
        sys.exit("Interrupted. Cameras released.")
