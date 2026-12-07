"""Height-specific wrist circle settings and stationary measurements."""

from dataclasses import asdict, dataclass, replace
from functools import cached_property
import hashlib
import json
import math
from statistics import median

import cv2
import numpy as np

from config import motion_config, vision_config as cfg
from vision.pickup import OrangeComponent, OrangeTargetUnavailable, OrangeTargetUnstable, WristCentroidWindow, wrist_xy_mask
from vision.wrist_ellipse import GripperExclusion, fit_wrist_circle, load_gripper_exclusion
from vision.wrist_profile import PROFILE_PATH, WristColor, load_wrist_color, write_json


CIRCLE_PROFILE_PATH = PROFILE_PATH.with_name('wrist_circle_profiles.json')


def circle_mode_at_height(z):
    for mode, height in (('Hover', cfg.EMPIRICAL_OVERHEAD_HOVER[0]), ('Lower', motion_config.PICK_LIFT_LOWER_Z_MM)):
        if abs(z - height) <= cfg.WRIST_CIRCLE_HEIGHT_TOLERANCE_MM:
            return mode
    raise ValueError('Move to the Hover Z 60 mm or Lower Z 35 mm circle check pose.')


def circle_radius_defaults(mode):
    return {
        'Hover': (cfg.WRIST_CIRCLE_HOVER_RADIUS_PX, cfg.WRIST_CIRCLE_HOVER_RADIUS_RANGE_PX),
        'Lower': (cfg.WRIST_CIRCLE_LOWER_RADIUS_PX, cfg.WRIST_CIRCLE_LOWER_RADIUS_RANGE_PX),
    }[mode]


@dataclass(frozen=True)
class WristCircleDetector:
    mode: str
    exclusion: GripperExclusion
    color: WristColor | None
    nominal: float
    bounds: tuple[float, float]
    confirmed_signature: str | None = None

    @property
    def key(self):
        return f'{self.exclusion.key}:{self.mode}'

    @cached_property
    def mask(self):
        return self.exclusion.image()

    @cached_property
    def signature(self):
        settings = ('constrained-circle-v1', self.mode, asdict(self.exclusion), asdict(self.color) if self.color else None,
                    self.nominal, self.bounds, cfg.WRIST_ELLIPSE_EDGE_MARGIN_PX, cfg.WRIST_ELLIPSE_INLIER_DISTANCE_PX,
                    cfg.WRIST_ELLIPSE_MIN_ARC_FRACTION, cfg.WRIST_ELLIPSE_MIN_VISIBLE_IOU, cfg.PICKUP_XY_CORE_RADIUS_PX)
        return hashlib.sha256(json.dumps(settings, sort_keys=True).encode()).hexdigest()

    @property
    def confirmed(self):
        return self.confirmed_signature == self.signature

    def require_confirmed(self):
        if not self.confirmed:
            raise ValueError(f'Check the {self.mode} circle and mask in Preview, then click Confirm circle check.')

    def segment(self, frame):
        return wrist_xy_mask(frame, color=self.color)

    def fit(self, orange):
        return fit_wrist_circle(orange, self.mask, nominal=self.nominal, bounds=self.bounds)

    def observation(self, frame):
        orange = self.segment(frame)
        fit, status = self.fit(orange)
        if fit is None:
            visible = cv2.bitwise_and(orange, cv2.bitwise_not(self.mask))
            return None, status, cv2.countNonZero(visible) != 0
        u, v = fit.center
        r = fit.radius
        h, w = self.mask.shape
        left, top = max(0, math.floor(u - r)), max(0, math.floor(v - r))
        right, bottom = min(w, math.ceil(u + r) + 1), min(h, math.ceil(v + r) + 1)
        circle = np.zeros((bottom - top, right - left), np.uint8)
        cv2.ellipse(circle, ((u - left, v - top), (2 * r, 2 * r), 0), 255, -1)
        local_mask = self.mask[top:bottom, left:right]
        excluded = cv2.countNonZero(cv2.bitwise_and(circle, local_mask)) > 0
        visible_circle = cv2.bitwise_and(circle, cv2.bitwise_not(local_mask))
        area = cv2.countNonZero(cv2.bitwise_and(visible_circle, orange[top:bottom, left:right]))
        clipped = u - r < 0 or v - r < 0 or u + r >= w or v + r >= h
        component = OrangeComponent(fit.center, area, clipped, (left, top, right - left, bottom - top),
                                    center_quality='circle fit', occluded=excluded, center_issue=fit.status().splitlines()[-1])
        return component, status, True


class WristCircleSeries:
    """Use consecutive successful fits from the same estimator and retain failure diagnostics."""

    def __init__(self, detector):
        self.detector = detector
        self.history = WristCentroidWindow()
        self.status = ''
        self.orange_visible = False

    def add(self, frame):
        component, self.status, self.orange_visible = self.detector.observation(frame)
        self.history.add(component, int(component is not None))

    def stable(self):
        if self.history.component is None:
            if self.orange_visible:
                raise OrangeTargetUnstable(self.status)
            raise OrangeTargetUnavailable('Orange target not detected outside the gripper mask.')
        return replace(self.history.component, center=self.history.stable_center())


def _read_profiles(path):
    try:
        data = json.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        return {}
    if not isinstance(data, dict) or data.get('version') != 1 or not isinstance(data.get('profiles'), dict):
        raise ValueError(f'Invalid circle profile file {path.name}.')
    return data['profiles']


def load_circle_detector(camera, size, mode, *, path=CIRCLE_PROFILE_PATH, mask_path=None):
    exclusion = (load_gripper_exclusion(camera, size) if mask_path is None
                 else load_gripper_exclusion(camera, size, mask_path))
    if exclusion is None:
        raise ValueError('Draw and save an open gripper mask for this wrist camera and resolution.')
    default_nominal, bounds = circle_radius_defaults(mode)
    saved = _read_profiles(path).get(f'{exclusion.key}:{mode}', {})
    if not isinstance(saved, dict):
        raise ValueError(f'Invalid {mode} circle profile.')
    nominal = saved.get('nominal', default_nominal)
    if type(nominal) not in (int, float) or not math.isfinite(nominal):
        raise ValueError(f'Invalid saved {mode} nominal radius.')
    signature = saved.get('confirmed_signature')
    if not bounds[0] <= nominal <= bounds[1]:
        nominal, signature = default_nominal, None
    return WristCircleDetector(mode, exclusion, load_wrist_color(camera), nominal, bounds, signature)


def save_circle_detector(detector, path=CIRCLE_PROFILE_PATH):
    profiles = _read_profiles(path)
    profiles[detector.key] = {'nominal': detector.nominal, 'confirmed_signature': detector.confirmed_signature}
    write_json(path, {'version': 1, 'profiles': profiles})


def measure_circle_radius(frames, detector):
    """Measure radius from consecutive complete, stationary views outside the exclusion."""
    clear = []
    h, w = detector.mask.shape
    for frame in frames:
        fit, _ = detector.fit(detector.segment(frame))
        valid = (fit is not None and fit.arc_fraction >= cfg.WRIST_CIRCLE_CALIBRATION_MIN_ARC
                 and fit.visible_iou >= cfg.WRIST_CIRCLE_CALIBRATION_MIN_IOU)
        if valid:
            u, v = fit.center
            radius = fit.radius + cfg.WRIST_ELLIPSE_EDGE_MARGIN_PX
            valid = radius <= u < w - radius and radius <= v < h - radius
            if valid:
                disk = np.zeros_like(detector.mask)
                cv2.circle(disk, (round(u), round(v)), math.ceil(radius), 255, -1)
                valid = cv2.countNonZero(cv2.bitwise_and(disk, detector.mask)) == 0
        if valid:
            clear.append(fit)
        else:
            clear.clear()
    if (len(clear) < cfg.PICKUP_MIN_STABLE_FRAMES
            or max(fit.radius for fit in clear) - min(fit.radius for fit in clear) > cfg.WRIST_CIRCLE_CALIBRATION_MAX_RADIUS_SPREAD_PX
            or max(math.dist(a.center, b.center) for a in clear for b in clear) > cfg.PICKUP_CENTER_JITTER_PX):
        raise ValueError('Show the complete orange handle outside the gripper mask and let it settle before measuring radius.')
    return round(median(fit.radius for fit in clear), 2)
