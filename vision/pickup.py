"""Find orange pickup features and identify colored tic-tac-toe pieces."""

from dataclasses import dataclass
import math

import cv2
import numpy as np

from config import vision_config as cfg


@dataclass(frozen=True)
class Piece:
    kind: str
    pixel: tuple[float, float]


def orange_blobs(hsv):
    mask = cv2.inRange(hsv, cfg.PICKUP_HSV_LOW, cfg.PICKUP_HSV_HIGH)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    height, width = mask.shape
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if x == 0 or y == 0 or x + w == width or y + h == height:
            continue
        moments = cv2.moments(contour)
        if moments["m00"] < cfg.PICKUP_MIN_AREA_PX:
            continue
        center = moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]
        yield center, moments["m00"]


def orange_centers(frame, radius_px=None):
    """Return orange centers, using the top rim when its hover radius is known."""
    if radius_px is None:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        return [center for center, area in orange_blobs(hsv)]
    return [(u, v) for u, v, radius in orange_rims(frame, radius_px)]


def orange_rims(frame, radius_px, other_radius_px=None):
    """Return (u, v, radius) for orange rims within the expected size range."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    orange = cv2.inRange(hsv, cfg.PICKUP_HSV_LOW, cfg.PICKUP_HSV_HIGH)
    if cv2.countNonZero(orange) < cfg.PICKUP_MIN_AREA_PX:
        return []
    gray = cv2.medianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 5)
    # Keep gradients inside the orange region. The O's bar is also orange,
    # so we need to see the cylinder rim rather than take the whole blob centroid.
    support = cv2.dilate(orange, np.ones((3, 3), np.uint8))
    gray = cv2.bitwise_and(gray, gray, mask=support)
    if other_radius_px is None:
        other_radius_px = radius_px
    tolerance = cfg.PICKUP_RADIUS_TOLERANCE
    height, width = orange.shape
    smallest = max(2, math.floor(min(radius_px, other_radius_px) * (1 - tolerance)))
    largest = min(min(height, width) // 2 - 1, math.ceil(max(radius_px, other_radius_px) * (1 + tolerance)))
    if smallest >= largest:
        return []
    circles = cv2.HoughCircles(
        gray, cv2.HOUGH_GRADIENT, 1, min(radius_px, other_radius_px),
        param1=cfg.PICKUP_RIM_EDGE_THRESHOLD, param2=cfg.PICKUP_RIM_VOTE_THRESHOLD,
        minRadius=smallest, maxRadius=largest)
    if circles is None:
        return []

    rims = []
    for u, v, radius in circles[0]:
        if u - radius < 0 or v - radius < 0 or u + radius >= width or v + radius >= height:
            continue
        inner = max(1, round(radius * 0.75))
        x, y = round(u), round(v)
        local = orange[y - inner:y + inner + 1, x - inner:x + inner + 1]
        disk = circle_mask(inner)
        fraction = cv2.countNonZero(cv2.bitwise_and(local, disk)) / cv2.countNonZero(disk)
        if fraction >= cfg.PICKUP_ORANGE_COVERAGE:
            rims.append((float(u), float(v), float(radius)))
    return rims


def circle_mask(radius):
    diameter = 2 * radius + 1
    mask = np.zeros((diameter, diameter), np.uint8)
    cv2.circle(mask, (radius, radius), radius, 255, -1)
    return mask


def colored_pieces(frame):
    """Identify an overhead orange feature from the red or blue body around it."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    red_low, red_high = (cv2.inRange(hsv, *limits) for limits in cfg.X_HSV_RANGES)
    red = cv2.bitwise_or(red_low, red_high)
    blue = cv2.inRange(hsv, *cfg.O_HSV_RANGE)
    height, width = hsv.shape[:2]
    pieces = []
    for (u, v), area in orange_blobs(hsv):
        radius = math.ceil(cfg.PIECE_COLOR_RADIUS_FACTOR * math.sqrt(area / math.pi))
        x, y = round(u), round(v)
        if x - radius < 0 or y - radius < 0 or x + radius >= width or y + radius >= height:
            continue
        region = np.s_[y - radius:y + radius + 1, x - radius:x + radius + 1]
        disk = circle_mask(radius)
        red_count = cv2.countNonZero(cv2.bitwise_and(red[region], disk))
        blue_count = cv2.countNonZero(cv2.bitwise_and(blue[region], disk))
        strongest = max(red_count, blue_count)
        if strongest < cfg.PIECE_COLOR_FRACTION * cv2.countNonZero(disk):
            continue
        if strongest < 2 * min(red_count, blue_count):
            continue
        kind = "X" if red_count > blue_count else "O"
        pieces.append(Piece(kind, (u, v)))
    return pieces
