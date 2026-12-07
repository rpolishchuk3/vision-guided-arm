"""Find orange pickup features and identify colored tic-tac-toe pieces."""

from collections import deque
from dataclasses import dataclass, replace
import math
from statistics import median

import cv2
import numpy as np

from config import vision_config as cfg
from vision.wrist_profile import TEACH_MASK_SIZE, WristColor, WristTeachView


@dataclass(frozen=True)
class Piece:
    kind: str
    pixel: tuple[float, float]
    area_px: float = 0.0


class OrangeTargetUnavailable(ValueError):
    """The wrist could not measure a stable orange center."""


class OrangeTargetUnstable(OrangeTargetUnavailable):
    """One orange target is visible, but its center needs more time to settle."""


class OrangeTargetOccluded(OrangeTargetUnavailable):
    """The visible patch does not provide a reliable handle center."""

    def __init__(self, component):
        self.component = component
        super().__init__(f'Orange handle obscured. {component.center_status()}')


@dataclass(frozen=True)
class OrangeComponent:
    center: tuple[float, float]
    area: int
    clipped: bool
    bounds: tuple[int, int, int, int]
    center_quality: str = 'centroid'
    occluded: bool = False
    rim_center: tuple[float, float] | None = None
    teach_view: WristTeachView | None = None
    center_issue: str = ''

    @property
    def reliable_center(self):
        return self.center_quality != 'unreliable'

    def center_status(self):
        detail = f' | {self.center_issue}' if self.center_issue else ''
        return (f'Orange area {self.area:,} px | center {self.center_quality} | '
                f'occlusion {"yes" if self.occluded or self.clipped else "no"}{detail}')


class WristCentroidWindow:
    """Track consecutive observations of one orange component at a settled pose."""

    def __init__(self):
        self.samples = deque(maxlen=cfg.PICKUP_SAMPLE_FRAMES)
        self.views = deque(maxlen=cfg.PICKUP_SAMPLE_FRAMES)
        self.clear()

    def clear(self):
        self.component = None
        self.candidates = 0
        self.samples.clear()
        self.views.clear()

    def add(self, component, candidates):
        previous = self.component
        usable = candidates == 1 and component.reliable_center
        same_target = (usable and previous is not None and self.candidates == 1
                       and previous.clipped == component.clipped and previous.center_quality == component.center_quality
                       and overlapping_bounds(previous.bounds, component.bounds))
        if not same_target:
            self.samples.clear()
            self.views.clear()
        self.component = component
        self.candidates = candidates
        if usable:
            self.samples.append(component.center)
            self.views.append(component.teach_view)

    def stable_teach_view(self):
        views = [view for view in self.views if view is not None]
        if len(views) < cfg.PICKUP_MIN_STABLE_FRAMES:
            return None
        area = median(view.area for view in views)
        reference = min(views, key=lambda view: abs(view.area - area))
        agreeing = [view for view in views if _same_teach_shape(view, reference)]
        if len(agreeing) < cfg.PICKUP_MIN_STABLE_FRAMES:
            return None
        paired = [view.centroid_minus_rim for view in agreeing if view.centroid_minus_rim is not None]
        bias = None
        if len(paired) >= cfg.PICKUP_MIN_STABLE_FRAMES:
            center = tuple(median(axis) for axis in zip(*paired))
            if max(math.dist(point, center) for point in paired) <= cfg.PICKUP_CENTER_JITTER_PX:
                bias = center
        return replace(reference, centroid_minus_rim=bias)

    def estimate(self):
        if not self.samples:
            return None, None
        center = tuple(median(axis) for axis in zip(*self.samples))
        return center, max(math.dist(point, center) for point in self.samples)

    def stable_center(self):
        if self.candidates > 1:
            raise ValueError(f'{self.candidates} orange candidates detected. Keep one handle in view.')
        if self.candidates == 1 and not self.component.reliable_center:
            raise OrangeTargetOccluded(self.component)
        if not self.samples:
            raise OrangeTargetUnavailable('Orange target not detected.')
        if len(self.samples) < cfg.PICKUP_MIN_STABLE_FRAMES:
            raise OrangeTargetUnstable('Orange centroid detected but unstable. Waiting for more consecutive frames.')
        center, deviation = self.estimate()
        if deviation > cfg.PICKUP_CENTER_JITTER_PX:
            raise OrangeTargetUnstable(f'Orange centroid detected but unstable. Deviation {deviation:.1f} px.')
        return center


def overlapping_bounds(first, second):
    x, y, width, height = first
    u, v, other_width, other_height = second
    return (max(x, u) < min(x + width, u + other_width)
            and max(y, v) < min(y + height, v + other_height))


def wrist_xy_mask(frame, *, color=None):
    """Clean the same HSV mask for both teaching and runtime XY."""
    mask = orange_mask(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV), color)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, circle_mask(cfg.PICKUP_XY_CORE_RADIUS_PX),
                            borderType=cv2.BORDER_CONSTANT, borderValue=0)


def largest_orange_component(mask, min_pixels, *, verify_center=False, clear_area=None,
                             pickup=None, teach_view=None, collect_teach_view=False):
    """Return the largest patch and how many patches pass the minimum area."""
    count, labels, stats, _centers = cv2.connectedComponentsWithStats(mask)
    if count <= 1:
        return None, 0
    areas = stats[1:, cv2.CC_STAT_AREA]
    index = int(areas.argmax()) + 1
    x, y, w, h, area = map(int, stats[index])
    patch = (labels[y:y + h, x:x + w] == index).astype(np.uint8)
    moments = cv2.moments(patch, binaryImage=True)
    center = (x + moments['m10'] / moments['m00'], y + moments['m01'] / moments['m00'])
    height, width = mask.shape
    clipped = x == 0 or y == 0 or x + w == width or y + h == height
    component = OrangeComponent(center, area, clipped, (x, y, w, h))
    candidates = int(np.count_nonzero(areas >= min_pixels))
    if candidates != 1:
        return component, candidates
    if collect_teach_view and not clipped:
        measured = _verify_wrist_center(component, patch, None)
        view = replace(_teach_view(component, patch), occluded=measured.occluded)
        if measured.rim_center is not None:
            bias = tuple(raw - fitted for raw, fitted in zip(center, measured.rim_center))
            view = replace(view, centroid_minus_rim=bias)
        component = replace(component, teach_view=view)
    elif (verify_center and pickup is not None and teach_view is not None and not clipped
          and math.dist(center, pickup) <= cfg.WRIST_TEACH_VIEW_MAX_ERROR_PX
          and _same_teach_shape(_teach_view(component, patch), teach_view)):
        component = replace(component, center_quality='Teach-view centroid', occluded=teach_view.occluded)
    elif verify_center:
        component = _verify_wrist_center(component, patch, clear_area)
        if pickup is not None:
            component = _comparable_center(component, teach_view)
    return component, candidates


def _teach_view(component, patch):
    cells = cv2.resize(patch.astype(np.float32), (TEACH_MASK_SIZE, TEACH_MASK_SIZE), interpolation=cv2.INTER_AREA) >= 0.5
    rows = tuple(sum(1 << col for col in np.flatnonzero(row).tolist()) for row in cells)
    return WristTeachView(component.area, component.bounds[2:], rows)


def _same_teach_shape(view, reference):
    for current, taught in zip((view.area, *view.size), (reference.area, *reference.size)):
        if min(current, taught) < cfg.WRIST_TEACH_VIEW_MIN_SIZE_FRACTION * max(current, taught):
            return False
    intersection = sum((a & b).bit_count() for a, b in zip(view.mask_rows, reference.mask_rows))
    union = sum((a | b).bit_count() for a, b in zip(view.mask_rows, reference.mask_rows))
    return union > 0 and intersection / union >= cfg.WRIST_TEACH_VIEW_MIN_MASK_IOU


def _comparable_center(component, teach_view):
    bias = teach_view.centroid_minus_rim if teach_view is not None else None
    if component.rim_center is not None and bias is not None:
        center = tuple(fitted + offset for fitted, offset in zip(component.rim_center, bias))
        return replace(component, center=center, center_quality='calibrated rim')
    if component.center_quality == 'rim fit':
        return replace(component, center_quality='unreliable', center_issue='rim offset to Teach centroid is unknown')
    return component


def _ellipse_support(points, ellipse, patch_shape):
    (u, v), (width, height), rotation = ellipse
    axes = np.array((width, height)) / 2
    if (not np.all(np.isfinite((u, v, *axes, rotation))) or min(axes) < cfg.PICKUP_MIN_RADIUS_PX
            or min(axes) / max(axes) < cfg.WRIST_RIM_MIN_AXIS_RATIO or max(axes) > max(patch_shape)
            or not (0 <= u < patch_shape[1] and 0 <= v < patch_shape[0])):
        return None
    theta = math.radians(rotation)
    cos_theta, sin_theta = math.cos(theta), math.sin(theta)
    local = (points - (u, v)) @ np.array(((cos_theta, -sin_theta), (sin_theta, cos_theta)))
    unit = local / axes
    distances = np.abs(np.linalg.norm(unit, axis=1) - 1) * max(axes)
    inliers = distances <= cfg.PICKUP_RIM_EDGE_TOLERANCE_PX
    angles = np.arctan2(unit[inliers, 1], unit[inliers, 0])
    bins = 24
    arc_fraction = len(np.unique(((angles + math.pi) * bins / (2 * math.pi)).astype(int) % bins)) / bins
    return inliers, arc_fraction, math.pi * math.prod(axes)


def _verify_wrist_center(component, patch, clear_area):
    """Use moments for a clear handle and infer an obscured center from its supported outer arc."""
    contours, _ = cv2.findContours(patch, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contour = max(contours, key=cv2.contourArea).reshape(-1, 2)
    if len(contour) < 8:
        return replace(component, center_quality='unreliable', occluded=True)
    points = contour[np.linspace(0, len(contour), min(128, len(contour)), endpoint=False, dtype=int)]
    full = cv2.fitEllipse(points)
    support = _ellipse_support(points, full, patch.shape)
    area_drop = clear_area is not None and component.area < cfg.WRIST_OCCLUSION_AREA_FRACTION * clear_area
    if support is not None and not component.clipped and not area_drop:
        inliers, coverage, fitted_area = support
        min_coverage, min_inliers = cfg.WRIST_CLEAR_RIM_SUPPORT
        min_ratio, max_ratio = cfg.WRIST_CLEAR_RIM_AREA_RATIO
        if coverage >= min_coverage and np.mean(inliers) >= min_inliers and min_ratio <= component.area / fitted_area <= max_ratio:
            x, y = component.bounds[:2]
            return replace(component, rim_center=(x + full[0][0], y + full[0][1]))

    # The Z rim detector requires a known radius and a mostly filled disk. Fit the visible
    # component contour instead. Remove long straight cuts before fitting the remaining arc.
    polygon = cv2.approxPolyDP(contour, cfg.PICKUP_RIM_EDGE_TOLERANCE_PX, True).reshape(-1, 2)
    arc_points = np.ones(len(points), dtype=bool)
    for first, second in zip(polygon, np.roll(polygon, -1, axis=0)):
        dx, dy = second - first
        length = math.hypot(dx, dy)
        if length <= cfg.WRIST_RIM_CUT_LENGTH_FRACTION * max(patch.shape):
            continue
        x, y = (points - first).T
        projection = (dx * x + dy * y) / length
        distance = np.abs(dx * y - dy * x) / length
        arc_points &= ~((projection >= 0) & (projection <= length)
                        & (distance <= cfg.PICKUP_RIM_EDGE_TOLERANCE_PX))
    points = points[arc_points]
    if len(points) < 8:
        return replace(component, center_quality='unreliable', occluded=True)

    rng = np.random.default_rng(0)
    minimum_area = 0 if clear_area is None else cfg.WRIST_OCCLUDED_RIM_MIN_AREA_FRACTION * clear_area
    min_ratio, max_ratio = cfg.WRIST_OCCLUDED_RIM_AREA_RATIO

    def supported_fit(ellipse):
        support = _ellipse_support(points, ellipse, patch.shape)
        if support is None:
            return None
        inliers, coverage, fitted_area = support
        if (coverage >= cfg.WRIST_OCCLUDED_RIM_MIN_ARC_FRACTION
                and np.mean(inliers) >= cfg.WRIST_OCCLUDED_RIM_MIN_INLIER_FRACTION
                and fitted_area >= minimum_area and min_ratio <= component.area / fitted_area <= max_ratio):
            return inliers, coverage
        return None

    candidates = []
    for _ in range(64):
        sample = points[rng.choice(len(points), 8, replace=False)]
        support = supported_fit(cv2.fitEllipseDirect(sample))
        if support is None:
            continue
        refined = cv2.fitEllipse(points[support[0]])
        support = supported_fit(refined)
        if support is not None:
            inliers, coverage = support
            candidates.append(((coverage, float(np.mean(inliers))), refined[0]))

    if candidates:
        candidates.sort(reverse=True)
        (coverage, fraction), center = candidates[0]
        # Similar arc fits must agree on the inferred center before it can drive XY.
        support = [point for (arc, inlier_fraction), point in candidates
                   if arc >= coverage - 1 / 24 and inlier_fraction >= fraction - 0.05]
        if len(support) >= 3 and all(math.dist(center, point) <= cfg.PICKUP_CENTER_JITTER_PX for point in support):
            x, y, _, _ = component.bounds
            center = (x + center[0], y + center[1])
            return replace(component, center=center, rim_center=center, center_quality='rim fit', occluded=True)
    return replace(component, center_quality='unreliable', occluded=True)


def sample_wrist_color(frames, pixel):
    """Estimate HSV limits from the interior of a stationary handle."""

    x, y = pixel
    radius = cfg.PICKUP_COLOR_PATCH_RADIUS_PX
    samples = []
    for frame in frames:
        height, width = frame.shape[:2]
        if not (radius <= x < width - radius and radius <= y < height - radius):
            raise ValueError("Click inside the orange handle, away from its edge.")
        patch = frame[y - radius:y + radius + 1, x - radius:x + radius + 1]
        samples.append(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3))
    if not samples:
        raise ValueError("Wait for the wrist preview to collect frames.")

    pixels = np.concatenate(samples).astype(int)
    usable = pixels[(pixels[:, 1] >= cfg.PICKUP_COLOR_MIN_SATURATION)
                    & (pixels[:, 2] >= cfg.PICKUP_COLOR_MIN_VALUE)]
    if len(usable) < len(pixels) / 2:
        raise ValueError("Sample a colored part of the handle away from glare or shadow.")

    # Unwrap hue around the most common shade so nearby hues across red stay close together.
    reference = int(np.argmax(np.bincount(usable[:, 0])))
    usable[:, 0] = (usable[:, 0] - reference + 90) % 180 - 90
    lower, upper = np.percentile(usable, cfg.PICKUP_COLOR_PERCENTILES, axis=0)
    if upper[0] - lower[0] > cfg.PICKUP_COLOR_MAX_HUE_SPREAD:
        raise ValueError("Click a uniform part of the orange handle.")

    hue_margin, saturation_margin, value_margin = cfg.PICKUP_COLOR_MARGIN
    low = ((reference + math.floor(lower[0]) - hue_margin) % 180,
           max(cfg.PICKUP_COLOR_MIN_SATURATION, math.floor(lower[1]) - saturation_margin),
           max(cfg.PICKUP_COLOR_MIN_VALUE, math.floor(lower[2]) - value_margin))
    high = ((reference + math.ceil(upper[0]) + hue_margin) % 180, 255, 255)
    return WristColor(low, high)


def orange_mask(hsv, color=None):
    """Select vivid orange and faded colors close to the wrist handle's hue."""
    if color is not None:
        low, high = color.low_hsv, color.high_hsv
        if low[0] <= high[0]:
            mask = cv2.inRange(hsv, low, high)
        else:
            red_end = cv2.inRange(hsv, low, (179, *high[1:]))
            red_start = cv2.inRange(hsv, (0, *low[1:]), high)
            mask = cv2.bitwise_or(red_end, red_start)
        # Remove isolated specks and fill pinholes in the binary mask.
        return cv2.medianBlur(mask, 3)

    vivid_low = (*cfg.PICKUP_HSV_LOW[:2], cfg.PICKUP_WRIST_MIN_VALUE)
    vivid = cv2.inRange(hsv, vivid_low, cfg.PICKUP_HSV_HIGH)
    faded = cv2.inRange(hsv, cfg.PICKUP_FADED_HSV_LOW, cfg.PICKUP_FADED_HSV_HIGH)
    return cv2.bitwise_or(vivid, faded)


def wrist_orange_mask(hsv, radius_px=None, *, color=None):
    """Remove long thin regions while keeping solid, potentially clipped fragments."""

    mask = orange_mask(hsv, color)
    if radius_px is not None:
        core_radius = max(1, round(radius_px * cfg.PICKUP_WRIST_CORE_RADIUS_FRACTION))
    elif color is not None:
        core_radius = cfg.PICKUP_WRIST_CORE_RADIUS_PX
    else:
        return mask
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, circle_mask(core_radius),
                            borderType=cv2.BORDER_CONSTANT, borderValue=0)


def orange_blobs(mask, *, allow_clipped=False):
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    height, width = mask.shape
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if not allow_clipped and (x == 0 or y == 0 or x + w == width or y + h == height):
            continue
        moments = cv2.moments(contour)
        if moments["m00"] < cfg.PICKUP_MIN_AREA_PX:
            continue
        center = moments["m10"] / moments["m00"], moments["m01"] / moments["m00"]
        yield center, moments["m00"]


def orange_centers(frame, radius_px=None, *, color=None):
    """Return orange centers, using the top rim when its hover radius is known."""
    if radius_px is None:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        return [center for center, area in orange_blobs(wrist_orange_mask(hsv, color=color))]
    return [(u, v) for u, v, radius in orange_rims(frame, radius_px, allow_edge=True, color=color)]


def stable_orange_center(samples):
    """Find a repeatable center in fresh frames from one stationary pose."""
    largest_count = max(map(len, samples), default=0)
    if largest_count > 1:
        raise ValueError(f'{largest_count} orange candidates detected. Keep one full cylinder in view.')
    centers = [sample[0] for sample in samples if sample]
    if len(centers) < cfg.PICKUP_MIN_STABLE_FRAMES:
        raise OrangeTargetUnavailable(
            f'Orange center seen in {len(centers)}/{len(samples)} frames. Check focus, lighting, and radius.'
        )
    center = tuple(median(axis) for axis in zip(*centers))
    if any(math.dist(point, center) > cfg.PICKUP_CENTER_JITTER_PX for point in centers):
        raise OrangeTargetUnavailable('Orange center is shifting between frames. Wait for the arm to settle and check the rim.')
    return center


def coarse_orange_centers(frame, radius_px, *, min_pixels=cfg.PICKUP_COARSE_MIN_PIXELS, color=None):
    """Find the visible portion of a plausible orange cylinder, including clipped blobs."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    mask = wrist_orange_mask(hsv, radius_px, color=color)
    centers, _largest_pixels = coarse_orange_patches(mask, min_pixels)
    return centers


def coarse_orange_patches(mask, min_pixels):
    """Return qualifying centers and the largest patch's area before the cutoff."""
    _count, _labels, stats, centers = cv2.connectedComponentsWithStats(mask)
    areas = stats[1:, cv2.CC_STAT_AREA]
    qualified = centers[1:][areas >= min_pixels]
    return [tuple(center) for center in qualified], int(max(areas, default=0))


def orange_rims(frame, radius_px, other_radius_px=None, *, allow_edge=False, color=None):
    """Return (u, v, radius) for orange rims within the expected size range."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    if other_radius_px is None:
        other_radius_px = radius_px
    orange = wrist_orange_mask(hsv, min(radius_px, other_radius_px), color=color)
    if cv2.countNonZero(orange) < cfg.PICKUP_MIN_AREA_PX:
        return []
    gray = cv2.medianBlur(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), 5)
    # Keep gradients inside the orange region. The O's bar is also orange,
    # so we need to see the cylinder rim rather than take the whole blob centroid.
    support = cv2.dilate(orange, np.ones((3, 3), np.uint8))
    rim_image = cv2.bitwise_and(gray, gray, mask=support)
    tolerance = cfg.PICKUP_RADIUS_TOLERANCE
    height, width = orange.shape
    smallest = max(2, math.floor(min(radius_px, other_radius_px) * (1 - tolerance)))
    largest = min(min(height, width) // 2 - 1, math.ceil(max(radius_px, other_radius_px) * (1 + tolerance)))
    if smallest >= largest:
        return []
    circles = cv2.HoughCircles(
        rim_image, cv2.HOUGH_GRADIENT, 1, min(radius_px, other_radius_px),
        param1=cfg.PICKUP_RIM_EDGE_THRESHOLD, param2=cfg.PICKUP_RIM_VOTE_THRESHOLD,
        minRadius=smallest, maxRadius=largest)
    if circles is None:
        return []

    # Validate against real image edges. The orange mask can produce curved edges of its own.
    edges = cv2.Canny(gray, cfg.PICKUP_RIM_EDGE_THRESHOLD / 2, cfg.PICKUP_RIM_EDGE_THRESHOLD)
    edge_distance = cv2.distanceTransform(cv2.bitwise_not(edges), cv2.DIST_L2, 3)
    angles = np.linspace(0, 2 * math.pi, 48, endpoint=False)
    direction_x, direction_y = np.cos(angles), np.sin(angles)
    candidates = []
    for u, v, radius in circles[0]:
        if not allow_edge and (
            u - radius < 0 or v - radius < 0 or round(u + radius) >= width or round(v + radius) >= height
        ):
            continue
        inner = max(1, round(radius * 0.75))
        x, y = round(u), round(v)
        if x - inner < 0 or y - inner < 0 or x + inner >= width or y + inner >= height:
            continue
        local = orange[y - inner:y + inner + 1, x - inner:x + inner + 1]
        disk = circle_mask(inner)
        fraction = cv2.countNonZero(cv2.bitwise_and(local, disk)) / cv2.countNonZero(disk)
        if fraction < cfg.PICKUP_ORANGE_COVERAGE:
            continue
        edge_x = np.rint(u + radius * direction_x).astype(int)
        edge_y = np.rint(v + radius * direction_y).astype(int)
        in_frame = (edge_x >= 0) & (edge_x < width) & (edge_y >= 0) & (edge_y < height)
        if np.mean(in_frame) < cfg.PICKUP_XY_MIN_VISIBLE_RIM:
            continue
        distances = edge_distance[edge_y[in_frame], edge_x[in_frame]]
        supported = distances <= cfg.PICKUP_RIM_EDGE_TOLERANCE_PX
        coverage = np.count_nonzero(supported) / len(in_frame)
        if coverage >= cfg.PICKUP_RIM_MIN_EDGE_FRACTION:
            # Prefer a more complete rim, then the fit closest to the edge.
            score = (-coverage, float(np.mean(distances[supported])))
            candidates.append((score, (float(u), float(v), float(radius))))

    rims = []
    for score, rim in sorted(candidates, key=lambda candidate: candidate[0]):
        if any(math.dist(rim[:2], other[:2]) < min(rim[2], other[2]) for other in rims):
            continue
        rims.append(rim)
    return rims


def circle_mask(radius):
    diameter = 2 * radius + 1
    mask = np.zeros((diameter, diameter), np.uint8)
    cv2.circle(mask, (radius, radius), radius, 255, -1)
    return mask


def _piece_body_masks(hsv):
    red_low, red_high = (cv2.inRange(hsv, *limits) for limits in cfg.X_HSV_RANGES)
    return cv2.bitwise_or(red_low, red_high), cv2.inRange(hsv, *cfg.O_HSV_RANGE)


def _piece_kind(center, area, red, blue):
    height, width = red.shape
    radius = math.ceil(cfg.PIECE_COLOR_RADIUS_FACTOR * math.sqrt(area / math.pi))
    x, y = map(round, center)
    if x - radius < 0 or y - radius < 0 or x + radius >= width or y + radius >= height:
        return None
    region = np.s_[y - radius:y + radius + 1, x - radius:x + radius + 1]
    disk = circle_mask(radius)
    red_count = cv2.countNonZero(cv2.bitwise_and(red[region], disk))
    blue_count = cv2.countNonZero(cv2.bitwise_and(blue[region], disk))
    strongest = max(red_count, blue_count)
    if strongest < cfg.PIECE_COLOR_FRACTION * cv2.countNonZero(disk) or strongest < 2 * min(red_count, blue_count):
        return None
    return "X" if red_count > blue_count else "O"


def wrist_piece_kind(frame, component):
    """Identify the body around a handle already found with the wrist HSV settings."""
    masks = _piece_body_masks(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV))
    return _piece_kind(component.center, component.area, *masks)


def colored_pieces(frame):
    """Identify an overhead orange feature from the red or blue body around it."""
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    red, blue = _piece_body_masks(hsv)
    orange = cv2.inRange(hsv, cfg.PICKUP_HSV_LOW, cfg.PICKUP_HSV_HIGH)
    pieces = []
    for center, area in orange_blobs(orange):
        kind = _piece_kind(center, area, red, blue)
        if kind is not None:
            pieces.append(Piece(kind, center, area))
    return pieces
