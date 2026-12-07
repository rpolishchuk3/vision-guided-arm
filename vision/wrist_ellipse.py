"""Experimental wrist-cylinder detection and capture, independent of arm control."""

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from tempfile import mkdtemp

import cv2
import numpy as np

from config import vision_config as cfg
from vision.pickup import wrist_xy_mask
from vision.wrist_profile import PROFILE_PATH, WristColor, write_json


MASK_PATH = PROFILE_PATH.with_name('wrist_gripper_mask.json')
CAPTURE_ROOT = PROFILE_PATH.parents[1] / 'output' / 'wrist_ellipse'
Ellipse = tuple[tuple[float, float], tuple[float, float], float]


@dataclass(frozen=True)
class GripperExclusion:
    camera: int
    frame_size: tuple[int, int]
    polygons: tuple[tuple[tuple[int, int], ...], ...]
    s6_us: int = cfg.WRIST_ELLIPSE_GRIPPER_US

    def __post_init__(self):
        width, height = self.frame_size
        if (type(self.camera) is not int or self.camera < 0 or type(width) is not int or type(height) is not int
                or width < 1 or height < 1 or type(self.s6_us) is not int
                or self.s6_us != cfg.WRIST_ELLIPSE_GRIPPER_US or not self.polygons):
            raise ValueError('Invalid wrist camera, resolution, or open gripper mask.')
        for polygon in self.polygons:
            if len(polygon) < 3 or len(set(polygon)) != len(polygon):
                raise ValueError('Each polygon needs at least three distinct vertices.')
            if any(type(x) is not int or type(y) is not int or not (0 <= x < width and 0 <= y < height)
                   for x, y in polygon):
                raise ValueError('Gripper mask vertices must be inside the camera frame.')
            if cv2.contourArea(np.asarray(polygon, dtype=np.int32)) <= 0:
                raise ValueError('Gripper mask polygon has no interior.')

    @property
    def key(self):
        width, height = self.frame_size
        return f'{self.camera}:{width}x{height}'

    def image(self):
        width, height = self.frame_size
        mask = np.zeros((height, width), dtype=np.uint8)
        for polygon in self.polygons:
            cv2.fillPoly(mask, [np.asarray(polygon, dtype=np.int32)], 255)
        return mask

    @classmethod
    def from_json(cls, data):
        return cls(data['camera'], tuple(data['frame_size']),
                   tuple(tuple(tuple(point) for point in polygon) for polygon in data['polygons']), data['s6_us'])


def _read_masks(path):
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return {}
    if not isinstance(data, dict) or data.get('version') != 1 or not isinstance(data.get('masks'), dict):
        raise ValueError(f'Invalid gripper mask file {path.name}.')
    return data['masks']


def load_gripper_exclusion(camera, frame_size, path=MASK_PATH):
    width, height = frame_size
    data = _read_masks(path).get(f'{camera}:{width}x{height}')
    if data is None:
        return None
    try:
        mask = GripperExclusion.from_json(data)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f'Invalid wrist gripper mask in {path.name}: {exc}') from exc
    if mask.camera != camera or mask.frame_size != frame_size:
        raise ValueError('Saved gripper mask uses another camera or resolution.')
    return mask


def save_gripper_exclusion(mask, path=MASK_PATH):
    masks = _read_masks(path)
    masks[mask.key] = asdict(mask)
    write_json(path, {'version': 1, 'masks': masks})


@dataclass(frozen=True)
class CylinderFit:
    ellipse: Ellipse
    arc_fraction: float
    median_residual_px: float
    visible_iou: float
    inliers: int
    radius: float | None = None

    @property
    def center(self):
        return self.ellipse[0]

    def status(self):
        u, v = self.center
        width, height = self.ellipse[1]
        size = f'axes {width:.1f} × {height:.1f} px' if self.radius is None else f'radius {self.radius:.2f} px'
        return (f'Center ({u:.1f}, {v:.1f}) px | {size}\n'
                f'Arc {self.arc_fraction:.0%} | residual {self.median_residual_px:.2f} px | '
                f'visible IoU {self.visible_iou:.0%} | {self.inliers} rim points')


def _rim_points(visible, exclusion):
    margin = cfg.WRIST_ELLIPSE_EDGE_MARGIN_PX
    height, width = visible.shape
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * margin + 1, 2 * margin + 1))
    near_gripper = cv2.dilate(exclusion, kernel)
    contours, _ = cv2.findContours(visible, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    arcs = []
    for contour in contours:
        points = contour.reshape(-1, 2)
        x, y = points.T
        keep = ((x >= margin) & (y >= margin) & (x < width - margin) & (y < height - margin)
                & (near_gripper[y, x] == 0))
        if np.count_nonzero(keep) >= 8:
            arcs.append(points[keep])
    return arcs


def _visible_rim(orange, exclusion):
    if orange.ndim != 2 or exclusion.shape != orange.shape or orange.dtype != np.uint8 or exclusion.dtype != np.uint8:
        raise ValueError('Orange and gripper masks must be matching 8-bit mono images.')
    visible = cv2.bitwise_and(orange, cv2.bitwise_not(exclusion))
    arcs = _rim_points(visible, exclusion)
    points = np.concatenate(arcs) if arcs else np.empty((0, 2), dtype=np.int32)
    points = points[np.linspace(0, len(points), min(len(points), 512), endpoint=False, dtype=int)]
    return visible, arcs, points


def _ellipse_evidence(points, ellipse, frame_shape):
    (u, v), (diameter_a, diameter_b), angle = ellipse
    if not all(math.isfinite(value) for value in (u, v, diameter_a, diameter_b, angle)):
        return None
    short, long = sorted((diameter_a, diameter_b))
    height, width = frame_shape
    minimum, maximum = (min(frame_shape) * fraction for fraction in cfg.WRIST_ELLIPSE_DIAMETER_FRACTION)
    if (short <= 0 or long <= 0 or not minimum <= math.sqrt(short * long) <= maximum
            or short / long < cfg.WRIST_ELLIPSE_MIN_AXIS_RATIO or not (0 <= u < width and 0 <= v < height)):
        return None
    theta = math.radians(angle)
    cos_theta, sin_theta = math.cos(theta), math.sin(theta)
    local = (points - (u, v)) @ np.array(((cos_theta, -sin_theta), (sin_theta, cos_theta)))
    unit = local / (diameter_a / 2, diameter_b / 2)
    residual = np.abs(np.linalg.norm(unit, axis=1) - 1) * long / 2
    return _rim_evidence(unit, residual)


def _rim_evidence(vectors, residual):
    inliers = residual <= cfg.WRIST_ELLIPSE_INLIER_DISTANCE_PX
    if np.count_nonzero(inliers) < 12:
        return None
    angles = np.arctan2(vectors[inliers, 1], vectors[inliers, 0])
    bins = 36
    sectors = ((angles + math.pi) * bins / (2 * math.pi)).astype(int) % bins
    arc = len(np.unique(sectors)) / bins
    return inliers, arc, float(np.median(residual[inliers]))


def _visible_iou(ellipse, visible, exclusion):
    x, y, width, height = cv2.boundingRect(cv2.boxPoints(ellipse))
    margin = cfg.WRIST_ELLIPSE_EDGE_MARGIN_PX
    top, left = max(0, y - margin), max(0, x - margin)
    bottom = min(visible.shape[0], y + height + margin)
    right = min(visible.shape[1], x + width + margin)
    expected = np.zeros((bottom - top, right - left), dtype=np.uint8)
    (u, v), axes, angle = ellipse
    cv2.ellipse(expected, ((u - left, v - top), axes, angle), 255, -1)
    expected[exclusion[top:bottom, left:right] != 0] = 0
    observed = visible[top:bottom, left:right]
    union = cv2.countNonZero(cv2.bitwise_or(expected, observed))
    return cv2.countNonZero(cv2.bitwise_and(expected, observed)) / union if union else 0.0


def fit_wrist_cylinder(orange, exclusion):
    """Return a supported ellipse and a diagnostic message for one segmented wrist frame."""
    visible, arcs, points = _visible_rim(orange, exclusion)
    if not arcs:
        return None, 'No orange rim points away from the gripper and frame edges.'
    if len(points) < 12:
        return None, 'Too few visible orange rim points.'
    rng = np.random.default_rng(0)
    samples = [points, *arcs]
    # Sampling from both individual arcs and their union also handles a handle split by a jaw.
    samples.extend(points[rng.choice(len(points), 8, replace=False)] for _ in range(96))
    candidates = []
    for sample in samples:
        ellipse = cv2.fitEllipseDirect(sample)
        evidence = _ellipse_evidence(points, ellipse, visible.shape)
        if evidence is None:
            continue
        inliers, arc, residual = evidence
        if arc < cfg.WRIST_ELLIPSE_MIN_ARC_FRACTION:
            continue
        candidates.append((arc, residual, inliers))

    fits = []
    checked = []
    for _, _, inliers in sorted(candidates, key=lambda item: (-item[0], item[1])):
        refined = cv2.fitEllipseDirect(points[inliers])
        # Compare distinct center/size hypotheses without rasterizing the same ellipse repeatedly.
        if any(math.dist(refined[0], saved[0]) < 2 and math.dist(sorted(refined[1]), sorted(saved[1])) < 4
               for saved in checked):
            continue
        checked.append(refined)
        evidence = _ellipse_evidence(points, refined, visible.shape)
        if evidence is None:
            continue
        supporting, arc, residual = evidence
        if arc >= cfg.WRIST_ELLIPSE_MIN_ARC_FRACTION:
            iou = _visible_iou(refined, visible, exclusion)
            fits.append(CylinderFit(refined, arc, residual, iou, int(np.count_nonzero(supporting))))
        if len(checked) >= 20:
            break

    if not fits:
        return None, 'Visible rim does not support an ellipse of the expected size and shape.'
    fits.sort(key=lambda fit: (fit.visible_iou, fit.arc_fraction, -fit.median_residual_px), reverse=True)
    best = fits[0]
    if best.visible_iou < cfg.WRIST_ELLIPSE_MIN_VISIBLE_IOU:
        return None, f'Ellipse disagrees with the visible orange region. Best visible IoU {best.visible_iou:.0%}.'
    if any(fit.visible_iou >= max(cfg.WRIST_ELLIPSE_MIN_VISIBLE_IOU, best.visible_iou - 0.04)
           and math.dist(fit.center, best.center) > cfg.PICKUP_CENTER_JITTER_PX for fit in fits[1:]):
        return None, 'Multiple plausible ellipse centers.'
    return best, best.status()


def _circle_seed(points):
    origin = np.mean(points, axis=0)
    xy = points - origin
    solution, _, rank, _ = np.linalg.lstsq(
        np.column_stack((2 * xy, np.ones(len(xy)))), np.sum(xy * xy, axis=1), rcond=None)
    if rank < 3:
        return None
    u, v, constant = solution
    squared_radius = constant + u * u + v * v
    if squared_radius <= 0:
        return None
    return np.array((origin[0] + u, origin[1] + v, math.sqrt(squared_radius)))


def _circle_evidence(points, circle, shape, radius_range):
    u, v, radius = circle
    height, width = shape
    if (not np.all(np.isfinite(circle)) or not 0 <= u < width or not 0 <= v < height
            or not radius_range[0] <= radius <= radius_range[1]):
        return None
    offsets = points - circle[:2]
    return _rim_evidence(offsets, np.abs(np.linalg.norm(offsets, axis=1) - radius))


def _refine_circle(points, circle, inliers, shape, radius_range):
    """Refit radial inliers with a bounded radius and an unconstrained image center."""
    for _ in range(6):
        offsets = circle[:2] - points[inliers]
        distances = np.linalg.norm(offsets, axis=1)
        # The center cannot be an inlier on this radius of circle.
        jacobian = offsets / distances[:, None]
        residual = distances - circle[2]
        design = np.column_stack((jacobian, -np.ones(len(distances))))
        update, _, rank, _ = np.linalg.lstsq(design, -residual, rcond=None)
        if rank < 3:
            return None
        radius = float(np.clip(circle[2] + update[2], *radius_range))
        if radius != circle[2] + update[2]:
            xy, *_ = np.linalg.lstsq(jacobian, radius - circle[2] - residual, rcond=None)
            update[:2] = xy
        refined = np.array((circle[0] + update[0], circle[1] + update[1], radius))
        movement = np.linalg.norm(refined - circle)
        circle = refined
        evidence = _circle_evidence(points, circle, shape, radius_range)
        if evidence is None:
            return None
        inliers, arc, residual_px = evidence
        if movement < 0.01:
            break
    return circle, inliers, arc, residual_px


def fit_wrist_circle(orange, exclusion, *, nominal=cfg.WRIST_CIRCLE_HOVER_RADIUS_PX,
                     bounds=cfg.WRIST_CIRCLE_HOVER_RADIUS_RANGE_PX):
    """Fit a circle within the calibrated radius range to the visible wrist rim."""
    if not all(map(math.isfinite, (nominal, *bounds))) or not 0 < bounds[0] <= nominal <= bounds[1]:
        raise ValueError('The nominal wrist circle radius must be within its positive search range.')
    visible, arcs, points = _visible_rim(orange, exclusion)
    if len(points) < 12:
        return None, 'Too few orange rim points away from the gripper and frame edges.'
    points = points.astype(np.float64)
    rng = np.random.default_rng(0)
    seeds = [_circle_seed(sample) for sample in (points, *arcs)]
    for _ in range(128):
        a, b, c = points[rng.choice(len(points), 3, replace=False)]
        seeds.append(_circle_seed(np.array((a, b, c))))
        chord = b - a
        length = np.linalg.norm(chord)
        if nominal <= length <= 2 * nominal:
            # A chord and the nominal radius give two possible centers.
            offset = np.array((-chord[1], chord[0])) * math.sqrt(nominal**2 - (length / 2)**2) / length
            middle = (a + b) / 2
            seeds.extend(np.array((*(middle + sign * offset), nominal)) for sign in (-1, 1))

    proposals = []
    for seed in seeds:
        if seed is None:
            continue
        seed[2] = np.clip(seed[2], *bounds)
        evidence = _circle_evidence(points, seed, visible.shape, bounds)
        if evidence is None:
            continue
        inliers, arc, residual = evidence
        if arc >= cfg.WRIST_ELLIPSE_MIN_ARC_FRACTION:
            proposals.append((arc, residual, seed, inliers))

    fits = []
    checked_seeds = []
    for _, _, seed, inliers in sorted(proposals, key=lambda proposal: (-proposal[0], proposal[1])):
        if any(math.dist(seed, other) < 0.5 for other in checked_seeds):
            continue
        checked_seeds.append(seed)
        refined = _refine_circle(points, seed, inliers, visible.shape, bounds)
        if refined is None:
            continue
        (u, v, radius), supporting, arc, residual = refined
        if arc < cfg.WRIST_ELLIPSE_MIN_ARC_FRACTION:
            continue
        center = (float(u), float(v))
        radius = float(radius)
        if any(math.dist(center, fit.center) < 1 and abs(radius - fit.radius) < 1 for fit in fits):
            continue
        ellipse = (center, (2 * radius, 2 * radius), 0.0)
        iou = _visible_iou(ellipse, visible, exclusion)
        fits.append(CylinderFit(ellipse, arc, residual, iou, int(np.count_nonzero(supporting)), radius=radius))

    if not fits:
        return None, f'Visible rim does not support a circle with radius {bounds[0]:g}–{bounds[1]:g} px.'
    fits.sort(key=lambda fit: (fit.visible_iou, fit.arc_fraction, -fit.median_residual_px), reverse=True)
    best = fits[0]
    if best.visible_iou < cfg.WRIST_ELLIPSE_MIN_VISIBLE_IOU:
        return None, f'Circle disagrees with the visible orange region. Best visible IoU {best.visible_iou:.0%}.'
    competing = [best]
    for fit in fits[1:]:
        if (fit.visible_iou >= max(cfg.WRIST_ELLIPSE_MIN_VISIBLE_IOU, best.visible_iou - 0.04)
                and all(math.dist(fit.center, other.center) > cfg.PICKUP_CENTER_JITTER_PX for other in competing)):
            competing.append(fit)
    if len(competing) > 1:
        lines = [
            f'{index}. Center ({fit.center[0]:.1f}, {fit.center[1]:.1f}) px | radius {fit.radius:.2f} px | '
            f'residual {fit.median_residual_px:.2f} px | visible IoU {fit.visible_iou:.1%}'
            for index, fit in enumerate(competing, 1)
        ]
        return None, 'Multiple plausible circle centers.\n' + '\n'.join(lines)
    return best, best.status()


def save_wrist_capture(frames, exclusion, color, root=CAPTURE_ROOT, *, model='ellipse', circle=None):
    """Save native camera frames and the inputs required to run the detector again."""
    if not frames:
        raise ValueError('Wait for a settled camera frame before capturing.')
    root.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix='capture-', dir=root))
    for index, frame in enumerate(frames, 1):
        if not cv2.imwrite(str(directory / f'frame-{index:02d}.png'), frame):
            raise OSError(f'Could not save wrist frame in {directory}.')
    write_json(directory / 'capture.json', {'version': 1, 'mask': asdict(exclusion), 'model': model, 'circle': circle,
                                             'hsv': asdict(color) if color is not None else None})
    return directory


def main():
    from argparse import ArgumentParser

    parser = ArgumentParser(description='Replay an experimental wrist cylinder capture without hardware.')
    parser.add_argument('capture', type=Path, help='Directory saved by Save raw frames')
    parser.add_argument('--model', choices=('ellipse', 'circle'))
    parser.add_argument('--height', choices=('hover', 'lower'), help='Override the captured circle radius with height defaults')
    args = parser.parse_args()
    directory = args.capture
    data = json.loads((directory / 'capture.json').read_text(encoding='utf-8'))
    model = args.model or data.get('model', 'ellipse')
    if model not in ('ellipse', 'circle'):
        parser.error('The capture must specify ellipse or circle.')
    detect = fit_wrist_circle if model == 'circle' else fit_wrist_cylinder
    circle = data.get('circle') if model == 'circle' else None
    fit_settings = {'nominal': circle['nominal'], 'bounds': circle['bounds']} if circle is not None else {}
    if args.height is not None:
        if model != 'circle':
            parser.error('--height applies to the circle model.')
        from vision.wrist_circle import circle_radius_defaults

        nominal, bounds = circle_radius_defaults(args.height.capitalize())
        fit_settings = {'nominal': nominal, 'bounds': bounds}
    exclusion = GripperExclusion.from_json(data['mask']).image()
    color = data['hsv']
    if color is not None:
        color = WristColor(tuple(color['low_hsv']), tuple(color['high_hsv']))
    for path in sorted(directory.glob('frame-*.png')):
        frame = cv2.imread(str(path))
        if frame is None:
            print(f'{path.name} | Could not read the frame.')
            continue
        _, status = detect(wrist_xy_mask(frame, color=color), exclusion, **fit_settings)
        detail = ' | '.join(status.splitlines())
        print(f'{path.name} | {detail}')


if __name__ == '__main__':
    main()
