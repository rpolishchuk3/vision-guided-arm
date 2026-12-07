"""Local camera settings and alignment taught at pickup hover."""

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

from config import geometry_config as geom
from config.vision_config import PICKUP_COARSE_MIN_PIXELS, PICKUP_MIN_RADIUS_PX, WRIST_CAMERA_ABOVE_TCP_MM


PROFILE_PATH = Path(__file__).resolve().parents[1] / "config" / "wrist_profile.json"
COLOR_PATH = PROFILE_PATH.with_name("wrist_color.json")
TEACH_MASK_SIZE = 16


@dataclass(frozen=True)
class WristColor:
    low_hsv: tuple[int, int, int]
    high_hsv: tuple[int, int, int]

    def __post_init__(self):
        for bounds in (self.low_hsv, self.high_hsv):
            if len(bounds) != 3 or any(type(value) is not int or not 0 <= value <= limit
                                       for value, limit in zip(bounds, (179, 255, 255))):
                raise ValueError("Invalid wrist HSV bounds.")
        # Hue can wrap through zero. Saturation and brightness are linear.
        if any(low > high for low, high in zip(self.low_hsv[1:], self.high_hsv[1:])):
            raise ValueError("Invalid wrist saturation or brightness range.")


@dataclass(frozen=True)
class HoverPose:
    tcp: tuple[float, float, float]
    pitch_deg: float
    roll_deg: float


def wrist_kinematics_signature():
    """Identify the configured geometry and angle references used for Teach."""
    rows = sorted(geom.Z_COMPENSATION_BY_ROW_MM.items()) if geom.Z_COMPENSATION_ENABLED else []
    return json.dumps((
        geom.BASE_HEIGHT_MM, geom.SHOULDER_OFFSET_MM, geom.UPPER_ARM_MM, geom.FOREARM_MM,
        geom.TOOL_MM, geom.LATERAL_TCP_OFFSET_MM, geom.REFERENCE_PWM, geom.JOINT_DIRECTION,
        geom.HAND_TAUGHT_JOINT_OFFSETS_DEG, rows,
    ), sort_keys=True, separators=(",", ":"))


@dataclass(frozen=True)
class WristTeachView:
    area: int
    size: tuple[int, int]
    mask_rows: tuple[int, ...]
    centroid_minus_rim: tuple[float, float] | None = None
    occluded: bool = False


@dataclass(frozen=True)
class WristAlignment:
    hover: HoverPose
    mapping: tuple[tuple[float, float], tuple[float, float]]
    pickup_centroid: tuple[float, float] | None = None
    kinematics_signature: str | None = field(default_factory=wrist_kinematics_signature)
    teach_view: WristTeachView | None = None
    circle_signature: str | None = None

    @property
    def matches_kinematics(self):
        return self.kinematics_signature == wrist_kinematics_signature()


@dataclass(frozen=True)
class WristProfile:
    camera: int
    pickup: tuple[int, int]
    radius: float | None
    frame_size: tuple[int, int]
    step_mm: float = 0.5
    alignment: WristAlignment | None = None
    camera_above_tcp_mm: float = WRIST_CAMERA_ABOVE_TCP_MM
    grasp_radius_px: float | None = None
    coarse_min_pixels: int = PICKUP_COARSE_MIN_PIXELS
    lower_alignment: WristAlignment | None = None

    @property
    def settings(self):
        return self.camera, self.pickup, self.radius


def finite_numbers(values, count):
    values = tuple(values)
    if len(values) != count or not all(type(value) in (int, float) and math.isfinite(value) for value in values):
        raise ValueError("Expected finite numeric values in the wrist profile.")
    return values


def read_alignment(saved, frame_size):
    if saved is None:
        return None
    hover = saved["hover"]
    tcp = finite_numbers(hover["tcp"], 3)
    pitch, roll = finite_numbers((hover["pitch_deg"], hover["roll_deg"]), 2)
    first, second = saved["mapping"]
    a, b = first = finite_numbers(first, 2)
    c, d = second = finite_numbers(second, 2)
    determinant = a * d - b * c
    if not math.isfinite(determinant) or determinant == 0:
        raise ValueError("Invalid wrist alignment mapping.")
    centroid = saved.get("pickup_centroid")
    if centroid is not None:
        u, v = centroid = finite_numbers(centroid, 2)
        width, height = frame_size
        if not 0 <= u < width or not 0 <= v < height:
            raise ValueError("Taught pickup centroid is outside the frame.")
    signature = saved.get("kinematics_signature")
    if signature is not None and not isinstance(signature, str):
        raise ValueError("Invalid wrist kinematics signature.")
    view = saved.get("teach_view")
    if view is not None:
        width, height = size = finite_numbers(view["size"], 2)
        area = view["area"]
        rows = tuple(view["mask_rows"])
        if (not all(type(value) is int for value in (area, width, height))
                or not 0 < area <= width * height or not 0 < width <= frame_size[0]
                or not 0 < height <= frame_size[1] or len(rows) != TEACH_MASK_SIZE or not any(rows)
                or any(type(row) is not int or not 0 <= row < 1 << TEACH_MASK_SIZE for row in rows)):
            raise ValueError("Invalid taught wrist silhouette.")
        bias = view.get("centroid_minus_rim")
        if bias is not None:
            bias = finite_numbers(bias, 2)
            if abs(bias[0]) > width or abs(bias[1]) > height:
                raise ValueError("Invalid taught wrist center offset.")
        occluded = view.get("occluded", False)
        if type(occluded) is not bool:
            raise ValueError("Invalid taught wrist occlusion flag.")
        view = WristTeachView(area, size, rows, bias, occluded)
    circle_signature = saved.get("circle_signature")
    if circle_signature is not None and not isinstance(circle_signature, str):
        raise ValueError("Invalid wrist circle signature.")
    return WristAlignment(HoverPose(tcp, pitch, roll), (first, second), centroid, signature, view, circle_signature)


def load_wrist_profile(path=PROFILE_PATH):
    """Return the saved profile, or None on a fresh checkout."""
    try:
        with path.open(encoding="utf-8") as stream:
            data = json.load(stream)
    except FileNotFoundError:
        return None

    try:
        if data["version"] != 1:
            raise ValueError("Unsupported wrist profile version.")
        camera = data["camera"]
        u, v = pickup = finite_numbers(data["pickup"], 2)
        width, height = frame_size = finite_numbers(data["frame_size"], 2)
        if (not all(type(value) is int for value in (camera, u, v, width, height))
                or camera < 0 or not 0 <= u < width or not 0 <= v < height):
            raise ValueError("Invalid camera index, frame size or pickup point.")
        radius = data["radius"]
        if radius is not None:
            finite_numbers((radius,), 1)
            if not PICKUP_MIN_RADIUS_PX <= radius <= min(frame_size) / 2:
                raise ValueError("Invalid handle radius.")
        step, = finite_numbers((data["step_mm"],), 1)
        if not 0 < step <= 2:
            raise ValueError("Invalid jog step.")
        offset, = finite_numbers((data.get("camera_above_tcp_mm", WRIST_CAMERA_ABOVE_TCP_MM),), 1)
        grasp_radius = data.get("grasp_radius_px")
        if grasp_radius is not None:
            finite_numbers((grasp_radius,), 1)
            if not PICKUP_MIN_RADIUS_PX <= grasp_radius <= min(frame_size) / 2:
                raise ValueError("Invalid taught grasp radius.")
        coarse_min_pixels = data.get("coarse_min_pixels", PICKUP_COARSE_MIN_PIXELS)
        if type(coarse_min_pixels) is not int or coarse_min_pixels < 1:
            raise ValueError("Invalid minimum orange pixel count.")

        alignment = read_alignment(data["alignment"], frame_size)
        lower_alignment = read_alignment(data.get("lower_alignment"), frame_size)
        return WristProfile(camera, pickup, radius, frame_size, step, alignment, offset, grasp_radius,
                            coarse_min_pixels, lower_alignment)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid wrist profile {path.name}: {exc}") from exc


def save_wrist_profile(profile, path=PROFILE_PATH):
    """Replace the saved profile only after its complete contents have been written."""

    write_json(path, {"version": 1, **asdict(profile)})


def read_wrist_colors(path):
    try:
        with path.open(encoding="utf-8") as stream:
            data = json.load(stream)
    except FileNotFoundError:
        return {}
    if not isinstance(data, dict) or data.get("version") != 1 or not isinstance(data.get("cameras"), dict):
        raise ValueError(f"Invalid wrist color file {path.name}.")
    return data["cameras"]


def load_wrist_color(camera, path=COLOR_PATH):
    """Return the color sampled for this wrist camera, if present."""

    data = read_wrist_colors(path).get(str(camera))
    if data is None:
        return None
    try:
        return WristColor(tuple(data["low_hsv"]), tuple(data["high_hsv"]))
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid wrist color for camera {camera}: {exc}") from exc


def save_wrist_color(camera, color, path=COLOR_PATH):
    cameras = read_wrist_colors(path)
    if color is None:
        if str(camera) not in cameras:
            return
        del cameras[str(camera)]
    else:
        cameras[str(camera)] = asdict(color)
    write_json(path, {"version": 1, "cameras": cameras})


def write_json(path, data):
    staged = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            staged = Path(stream.name)
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")
        staged.replace(path)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)
