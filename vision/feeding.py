"""Fresh overhead observations for the fixed feeding point and the game board."""

from dataclasses import dataclass
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Event, Lock, Thread
import time

import cv2
import numpy as np

from config import motion_config, vision_config as cfg
from vision.board import GRID_MM, board_to_pixel, cell_at_board, load_layout, pixel_to_board
from vision.camera import point_below
from vision.markers import BOARD_TAG_IDS
from vision.pickup import colored_pieces, orange_blobs
from vision.tracker import BoardTracker
from vision.viewer import FrameSource


ROI_PATH = Path(__file__).resolve().parents[1] / 'data' / 'teach_replay' / 'feeding_roi.json'
MAX_FRAME_AGE = 1.0
STABLE_FRAMES = 4
REFERENCE_SIZE = 24


def thumbnail(image):
    return cv2.resize(image, (REFERENCE_SIZE, REFERENCE_SIZE), interpolation=cv2.INTER_AREA)


@dataclass(frozen=True)
class FeedingROI:
    camera: int
    frame_size: tuple
    bounds: tuple
    empty: np.ndarray

    def crop(self, image):
        x, y, width, height = self.bounds
        if image.shape[1::-1] != self.frame_size:
            raise ValueError('Feeding ROI does not match the camera resolution.')
        return image[y:y + height, x:x + width]

    @classmethod
    def from_empty_frame(cls, camera, image, bounds, polygon):
        size = image.shape[1::-1]
        validate_bounds(bounds, size)
        x, y, w, h = bounds
        if not outside_board(bounds, polygon):
            raise ValueError('Show all four board tags and select a feeding area outside the board.')
        crop = image[y:y+h, x:x+w]
        orange = cv2.inRange(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV), cfg.PICKUP_HSV_LOW, cfg.PICKUP_HSV_HIGH)
        if any(orange_blobs(orange)):
            raise ValueError('Remove the piece before saving the empty feeding ROI.')
        return cls(camera, size, bounds, thumbnail(crop))


def outside_board(bounds, polygon):
    x, y, w, h = bounds
    rect = np.float32(((x, y), (x + w, y), (x + w, y + h), (x, y + h)))
    return polygon is not None and cv2.intersectConvexConvex(rect, polygon)[0] == 0


def validate_bounds(bounds, size):
    if len(bounds) != 4 or len(size) != 2 or any(type(value) is not int for value in (*bounds, *size)):
        raise ValueError('Invalid feeding ROI coordinates.')
    x, y, w, h = bounds
    if min(x, y) < 0 or min(w, h) < 24 or x+w > size[0] or y+h > size[1]:
        raise ValueError('Select a feeding ROI of at least 24 × 24 pixels inside the frame.')


def load_roi(path=ROI_PATH):
    try:
        with path.open(encoding='utf-8') as file:
            data = json.load(file)
        size, bounds = tuple(data['frame_size']), tuple(data['bounds'])
        validate_bounds(bounds, size)
        image = np.asarray(data['empty'])
        if (type(data['camera']) is not int or image.shape != (REFERENCE_SIZE, REFERENCE_SIZE, 3)
                or image.dtype.kind not in 'iu' or image.min() < 0 or image.max() > 255):
            raise ValueError('Invalid empty feeding reference.')
        return FeedingROI(data['camera'], size, bounds, image.astype(np.uint8))
    except FileNotFoundError:
        return None
    except (TypeError, KeyError) as exc:
        raise ValueError('Invalid feeding ROI file.') from exc


def save_roi(roi, path=ROI_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = None
    try:
        with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as file:
            staged = Path(file.name)
            json.dump(dict(camera=roi.camera, frame_size=roi.frame_size, bounds=roi.bounds,
                           empty=roi.empty.tolist()), file)
        staged.replace(path)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def changed_pixels(first, second):
    return np.max(cv2.absdiff(first, second), axis=2) > 28


def shadow_pixels(sample, empty):
    """Identify dimming that preserves the empty background's color."""
    current = sample.astype(np.float32)
    reference = empty.astype(np.float32)
    intensity = np.sum(current * reference, axis=2) / np.maximum(np.sum(reference * reference, axis=2), 1)
    color_change = np.max(np.abs(current - reference * intensity[..., None]), axis=2)
    return (intensity >= 0.35) & (intensity < 1) & (color_change < 8)


def classify_feeding(crop, sample, empty, previous, *, pieces=None):
    if previous is not None and changed_pixels(sample, previous).mean() > 0.07:
        return None
    changed = changed_pixels(sample, empty)
    pieces = colored_pieces(crop) if pieces is None else pieces
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    handles = list(orange_blobs(cv2.inRange(hsv, cfg.PICKUP_HSV_LOW, cfg.PICKUP_HSV_HIGH), allow_clipped=True))
    cross_present = len(handles) == len(pieces) == 1 and pieces[0].kind == 'X'
    # Only discount a shadow after identifying the X. An empty reading still
    # uses the unmodified reference check before it can rearm the feeder.
    if cross_present:
        changed &= ~shadow_pixels(sample, empty)
    border = np.concatenate((changed[:2].ravel(), changed[-2:].ravel(),
                             changed[:, :2].ravel(), changed[:, -2:].ravel()))
    if border.mean() > 0.12:
        return None
    if cross_present:
        return 'Piece detected'
    if not handles and not pieces and changed.mean() < 0.06:
        return 'Empty'
    return None


def board_polygon(tracker):
    if not tracker.current_board or not set(BOARD_TAG_IDS).issubset(tracker.board_tags):
        return None
    return np.float32([board_to_pixel(tracker.homography, x, y)
                      for x, y in ((0, 0), (GRID_MM, 0), (GRID_MM, GRID_MM), (0, GRID_MM))])


def blue_ring_cells(hsv, homography):
    """Map closed blue rings to the board plane. Reject ambiguous blue shapes on the grid."""
    mask = cv2.inRange(hsv, *cfg.O_HSV_RANGE)
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    cells = set()
    if hierarchy is None:
        return cells
    for contour, links in zip(contours, hierarchy[0]):
        if links[3] >= 0:
            continue
        area = cv2.contourArea(contour)
        if area < cfg.PICKUP_MIN_AREA_PX:
            continue
        moments = cv2.moments(contour)
        center = moments['m10'] / moments['m00'], moments['m01'] / moments['m00']
        cell = cell_at_board(*pixel_to_board(homography, *center))
        if cell is None:
            continue
        # OpenCV lists sibling holes in contour order. Small gaps in the blue
        # mask may precede the physical opening of the ring.
        openings = []
        hole = links[2]
        while hole >= 0:
            ratio = cv2.contourArea(contours[hole]) / area
            if ratio >= 0.10:
                openings.append(ratio)
            hole = hierarchy[0][hole][0]
        perimeter = cv2.arcLength(contour, True)
        circularity = 4 * math.pi * area / perimeter**2
        if len(openings) != 1 or openings[0] > 0.75 or circularity < 0.55 or cell in cells:
            return None
        cells.add(cell)
    return cells


def muted_red_cross(hsv, center, area):
    """Check for four red arms around an orange handle on the board."""
    handle_radius = math.sqrt(area / math.pi)
    radius = math.ceil(cfg.PIECE_COLOR_RADIUS_FACTOR * handle_radius)
    x, y = map(round, center)
    height, width = hsv.shape[:2]
    if x - radius < 0 or y - radius < 0 or x + radius >= width or y + radius >= height:
        return False
    patch = hsv[y-radius:y+radius+1, x-radius:x+radius+1]
    # Shadows on the board can mute the body while its red hue remains visible.
    red_low, red_high = (cv2.inRange(patch, (low[0], 100, low[2]), high)
                         for low, high in cfg.X_HSV_RANGES)
    dy, dx = np.ogrid[-radius:radius+1, -radius:radius+1]
    dx, dy = dx + x - center[0], dy + y - center[1]
    distance = np.hypot(dx, dy)
    annulus = (distance >= 1.4 * handle_radius) & (distance <= cfg.PIECE_COLOR_RADIUS_FACTOR * handle_radius)
    angles = np.rad2deg(np.arctan2(dy, dx))[annulus]
    red = cv2.bitwise_or(red_low, red_high)[annulus] != 0
    for rotation in (0, 15, 30):
        sectors = (((angles + 22.5 - rotation) % 360) // 45).astype(np.intp)
        counts = np.bincount(sectors, minlength=8)
        coverage = np.bincount(sectors, weights=red, minlength=8) / np.maximum(counts, 1)
        # Four alternating sectors must contain the arms, with gaps between them.
        for arms, gaps in ((coverage[::2], coverage[1::2]), (coverage[1::2], coverage[::2])):
            if arms.min() >= 0.12 and arms.mean() - gaps.mean() >= 0.25:
                return True
    return False


def read_board(frame, tracker, pieces=None):
    polygon = board_polygon(tracker)
    height_px, width_px = frame.shape[:2]
    if polygon is None or not ((polygon >= 0) & (polygon < (width_px, height_px))).all():
        return None
    camera = tracker.camera()
    height = motion_config.HANDLE_TOP_MM
    if camera is None or height >= abs(float(camera.position[2, 0])):
        return None
    pieces = colored_pieces(frame) if pieces is None else pieces
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    orange = cv2.inRange(hsv, cfg.PICKUP_HSV_LOW, cfg.PICKUP_HSV_HIGH)
    result = [''] * 9
    for center, area in orange_blobs(orange):
        cell = cell_at_board(*point_below(camera, *center, height))
        if cell is None:
            continue
        index = cell[0] * 3 + cell[1]
        match = next((piece for piece in pieces if math.dist(piece.pixel, center) < 1), None)
        if result[index]:
            return None
        if match is not None:
            result[index] = match.kind
        elif muted_red_cross(hsv, center, area):
            result[index] = 'X'
        else:
            return None
    rings = blue_ring_cells(hsv, tracker.homography)
    if rings is None:
        return None
    for row, col in rings:
        index = row * 3 + col
        if result[index] == 'X':
            return None
        result[index] = 'O'
    return tuple(result)


class StableFrames:
    def __init__(self):
        self.clear()

    def clear(self):
        self.value = None
        self.count = 0

    def add(self, value):
        if value is None:
            self.clear()
        elif value != self.value:
            self.value, self.count = value, 1
        else:
            self.count += 1
        return self.value if self.count >= STABLE_FRAMES else None


@dataclass(frozen=True)
class Observation:
    stamp: float
    frame: np.ndarray | None = None
    polygon: np.ndarray | None = None
    board: tuple | None = None
    feeding: str | None = None
    error: str | None = None
    sequence: int = 0


class OverheadFeed:
    """Own the camera in a worker. Only the GUI thread approves or sends motion."""

    def __init__(self, camera, roi):
        self.camera, self.roi = camera, roi
        self.done = Event()
        self.lock = Lock()
        self.latest = None
        self.thread = Thread(target=self.capture, daemon=True)
        self.thread.start()

    def publish(self, observation):
        with self.lock:
            self.latest = observation

    def snapshot(self):
        with self.lock:
            return self.latest

    def stop(self):
        self.done.set()

    def capture(self):
        source = None
        try:
            detector = BoardTracker(load_layout())
            source = FrameSource(self.camera)
            previous = None
            sequence = 0
            while not self.done.is_set():
                stamp = time.monotonic()
                frame = source.read()
                detector.update(frame)
                polygon = board_polygon(detector)
                roi = self.roi
                feeding_visible = (roi is not None and roi.camera == self.camera
                                   and (polygon is None or outside_board(roi.bounds, polygon)))
                pieces = colored_pieces(frame) if polygon is not None or feeding_visible else []
                board = read_board(frame, detector, pieces) if polygon is not None else None
                # Store a raw crop classification. Consecutive frames are confirmed in the GUI.
                presence = None
                if feeding_visible:
                    crop = roi.crop(frame)
                    sample = thumbnail(crop)
                    x, y, w, h = roi.bounds
                    feeding_pieces = [piece for piece in pieces if x <= piece.pixel[0] < x+w
                                      and y <= piece.pixel[1] < y+h]
                    presence = classify_feeding(crop, sample, roi.empty, previous, pieces=feeding_pieces)
                    previous = sample
                else:
                    previous = None
                sequence += 1
                self.publish(Observation(stamp, frame, polygon, board, presence, sequence=sequence))
                self.done.wait(0.08)
        except (OSError, ValueError, cv2.error, SystemExit) as exc:
            self.publish(Observation(time.monotonic(), error=str(exc)))
        finally:
            if source is not None:
                source.close()
