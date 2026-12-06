"""Open the two cameras with the right OpenCV backend, and always release them.

The overhead camera is a FireWire (libdc1394) camera and the wrist camera is USB (V4L2). A plain
cv2.VideoCapture(0) tries V4L2 first, so "camera 0" was sometimes the wrist camera and only fell
back to FireWire when /dev/video0 was busy. Here the overhead camera is only ever opened with
CAP_FIREWIRE. The search throws away the dark frames a FireWire camera sends at first, then keeps
the camera that shows the most board tags. A camera that sees no tag is still opened, so the
viewers can show what it sees. Only the programs that move the arm need a locked board pose,
and they check that themselves.

Every capture opened here is remembered and released at interpreter exit, which also covers
Ctrl+C and uncaught errors. Only one program can use the FireWire camera at a time, and it can
stay reserved after a crash, so a camera that does not open or sends no frames gets a hint.
"""

import atexit
import time

import cv2

from config import vision_config as cfg
from vision.markers import BOARD_TAG_IDS, create_detector, detect_tags


# Backend names used in config/vision_config.py, mapped to OpenCV constants
BACKENDS = {
    "firewire": cv2.CAP_FIREWIRE,
    "v4l2": cv2.CAP_V4L2,
}

HOLDING_HINT = ("Only one program can use the FireWire camera at a time, so another program may be holding it: "
                "scripts/goto_point.py, scripts/teach_points.py, scripts/calibrate_kinematics.py, "
                "vision/viewer.py or python -m vision.cameras. Close it and try again. If a program crashed, "
                "unplug the FireWire cable, wait a few seconds and plug it back in.")

# Captures opened through this module that have not been released yet
_open_captures = []


class CameraError(RuntimeError):
    """No camera could be opened or read. The message says what to check."""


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
    """Release a capture opened by open_capture. Releasing twice or releasing None is harmless."""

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


def read_frame(capture, what="The overhead camera"):
    """The next frame. Retries a few failed reads, then raises CameraError with the hint."""

    for attempt in range(cfg.CAMERA_READ_RETRIES):
        ok, frame = capture.read()
        if ok and frame is not None:
            return frame
    raise CameraError("{} stopped sending frames. {}".format(what, HOLDING_HINT))


def frame_resolution(frame):
    """(width, height) of a frame."""

    height = frame.shape[0]
    width = frame.shape[1]
    return width, height


def board_tag_count(frame, detector):
    """How many of the board tags 0 to 3 are visible in the frame."""

    tags = detect_tags(detector, frame)
    count = 0
    for tag_id in BOARD_TAG_IDS:
        if tag_id in tags:
            count = count + 1
    return count


def warm_up(capture, seconds, clock, sleep):
    """Read and throw away frames for this long. Returns how many frames came."""

    frames = 0
    start = clock()
    while clock() - start < seconds:
        ok, frame = capture.read()
        if ok and frame is not None:
            frames = frames + 1
        else:
            # A failed read can return at once, so do not spin
            sleep(0.05)
    return frames


def probe(capture, frame_count, detector):
    """Read frame_count frames. Returns (most board tags in one frame, frames read, that frame)."""

    best_count = 0
    best_frame = None
    frames_read = 0
    for attempt in range(frame_count):
        ok, frame = capture.read()
        if not ok or frame is None:
            continue
        frames_read = frames_read + 1
        count = board_tag_count(frame, detector)
        if best_frame is None or count > best_count:
            best_count = count
            best_frame = frame
        if best_count == len(BOARD_TAG_IDS):
            break
    return best_count, frames_read, best_frame


def open_overhead(index=None, *, capture_factory=cv2.VideoCapture, detector=None, say=print,
                  clock=time.monotonic, sleep=time.sleep):
    """Open the overhead FireWire camera. With index None, try OVERHEAD_CAMERA_SEARCH_INDICES and
    keep the camera that shows the most board tags, the lowest index on a tie, even when it shows
    none. With an index, only that one. Returns (capture, index, (width, height)). Raises
    CameraError only when no FireWire camera opens and sends frames."""

    if detector is None:
        detector = create_detector()
    if index is None:
        indices = tuple(cfg.OVERHEAD_CAMERA_SEARCH_INDICES)
    else:
        indices = (index,)
    backend = cfg.OVERHEAD_CAMERA_BACKEND

    # Step 1: open each index, let it warm up, count the board tags. Keep only the best open.
    best = None             # (tag count, index, capture, frame)
    problems = []
    for candidate in indices:
        capture = open_capture(candidate, backend, capture_factory)
        if capture is None:
            problems.append("index {} did not open".format(candidate))
            continue
        warm_up(capture, cfg.OVERHEAD_WARMUP_S, clock, sleep)
        count, frames_read, frame = probe(capture, cfg.OVERHEAD_PROBE_FRAMES, detector)
        if frames_read == 0:
            release(capture)
            problems.append("index {} opened but sent no frames".format(candidate))
            continue
        say("  FireWire index {}: {} of {} board tags visible.".format(candidate, count, len(BOARD_TAG_IDS)))
        if best is None or count > best[0]:
            if best is not None:
                release(best[2])
            best = (count, candidate, capture, frame)
        else:
            release(capture)
        if count == len(BOARD_TAG_IDS):
            # Nothing can do better, so the remaining indices are not opened
            break

    # Step 2: report the choice, or explain why there is none
    if best is None:
        raise CameraError("No FireWire camera could be used ({}). {}".format("; ".join(problems), HOLDING_HINT))
    count, chosen, capture, frame = best
    width, height = frame_resolution(frame)
    say("Overhead camera: backend {} (CAP_FIREWIRE), index {}, {}x{}, {} of {} board tags visible.".format(
        backend, chosen, width, height, count, len(BOARD_TAG_IDS)))
    if count < len(BOARD_TAG_IDS):
        say("Not every board tag is visible yet. The image is shown anyway: check the board and the light.")
    return capture, chosen, (width, height)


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
    chosen, and show the live image with the tags, the missing ones and the grid until q or Esc,
    whatever the number of visible tags. Moves nothing."""

    # Imported here because vision.viewer imports this module
    from vision import viewer
    from vision.tracker import BoardTracker

    detector = create_detector()
    overhead, index, resolution = open_overhead(None, detector=detector)
    wrist = None
    try:
        if wrist_index is not None:
            wrist = open_wrist(wrist_index)
        tracker = BoardTracker(viewer.load_layout_or_none())
        window = "Overhead (FireWire index {})".format(index)
        print("Showing the cameras. Press q or Esc in a window to close.")
        while True:
            frame = read_frame(overhead)
            image = frame.copy()
            lines = viewer.overlay_board(image, tracker.update(frame), tracker)
            viewer.draw_text(image, lines)
            viewer.show(window, image, viewer.display_scale(frame))
            if wrist is not None:
                wrist_frame = read_frame(wrist, "The wrist camera")
                viewer.show("Wrist (V4L2 index {})".format(wrist_index), wrist_frame, viewer.display_scale(wrist_frame))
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
