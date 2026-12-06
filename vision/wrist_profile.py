"""Local camera settings and alignment taught at pickup hover."""

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

from config.vision_config import PICKUP_MIN_RADIUS_PX, WRIST_CAMERA_ABOVE_TCP_MM


PROFILE_PATH = Path(__file__).resolve().parents[1] / "config" / "wrist_profile.json"


@dataclass(frozen=True)
class HoverPose:
    tcp: tuple[float, float, float]
    pitch_deg: float
    roll_deg: float


@dataclass(frozen=True)
class WristAlignment:
    hover: HoverPose
    mapping: tuple[tuple[float, float], tuple[float, float]]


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

    @property
    def settings(self):
        return self.camera, self.pickup, self.radius


def finite_numbers(values, count):
    values = tuple(values)
    if len(values) != count or not all(type(value) in (int, float) and math.isfinite(value) for value in values):
        raise ValueError("Expected finite numeric values in the wrist profile.")
    return values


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

        alignment = None
        if data["alignment"] is not None:
            saved = data["alignment"]
            hover = saved["hover"]
            tcp = finite_numbers(hover["tcp"], 3)
            pitch, roll = finite_numbers((hover["pitch_deg"], hover["roll_deg"]), 2)
            first, second = saved["mapping"]
            a, b = first = finite_numbers(first, 2)
            c, d = second = finite_numbers(second, 2)
            determinant = a * d - b * c
            if not math.isfinite(determinant) or determinant == 0:
                raise ValueError("Invalid wrist alignment mapping.")
            alignment = WristAlignment(HoverPose(tcp, pitch, roll), (first, second))
        return WristProfile(camera, pickup, radius, frame_size, step, alignment, offset, grasp_radius)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"Invalid wrist profile {path.name}: {exc}") from exc


def save_wrist_profile(profile, path=PROFILE_PATH):
    """Replace the saved profile only after its complete contents have been written."""
    staged = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            staged = Path(stream.name)
            json.dump({"version": 1, **asdict(profile)}, stream, indent=2, allow_nan=False)
            stream.write("\n")
        staged.replace(path)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)
