"""Detect orange pickup cylinders in a camera frame."""

import cv2

from config import vision_config as cfg


def orange_centers(frame):
    """Return full orange blobs as (u, v) centres in original camera pixels."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, cfg.PICKUP_HSV_LOW, cfg.PICKUP_HSV_HIGH)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    height, width = mask.shape
    centers = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if x == 0 or y == 0 or x + w == width or y + h == height:
            continue
        moments = cv2.moments(contour)
        if moments["m00"] < cfg.PICKUP_MIN_AREA_PX:
            continue
        centers.append((moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]))
    return centers
