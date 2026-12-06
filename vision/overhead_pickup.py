"""Track an overhead piece and the gripper in the same fresh board frame."""

from dataclasses import dataclass
from math import dist, isfinite

from config import vision_config as cfg
from config.motion_config import HANDLE_TOP_MM, TRANSIT_MIN_Z_MM
from vision import board
from vision.camera import locate_effector, point_below
from vision.pickup import colored_pieces


@dataclass(frozen=True)
class ApproachObservation:
    piece_xy: tuple[float, float] | None
    grip_xy: tuple[float, float]
    grip_height_mm: float


def observe_approach(frame, tracker, kind, cell):
    tracker.update(frame)
    if not tracker.current_board:
        raise ValueError("Show the overhead board tags for a fresh board pose.")
    camera = tracker.camera()
    if camera is None or tracker.gripper_tag is None:
        raise ValueError("Show gripper tag 4 and the board tags in the overhead camera.")
    grip = locate_effector(camera, tracker.gripper_tag)
    if grip is None or not all(isfinite(v) for v in (grip.board_x, grip.board_y, grip.height_mm)):
        raise ValueError("Could not measure the gripper from tag 4.")
    matches = []
    for piece in colored_pieces(frame):
        if piece.kind != kind:
            continue
        xy = point_below(camera, *piece.pixel, HANDLE_TOP_MM)
        if not all(isfinite(v) for v in xy):
            continue
        if cell is None or board.cell_at_board(*xy) == cell:
            matches.append(board.board_to_arm(*xy))
    if len(matches) > 1:
        raise ValueError(f"Found {len(matches)} matching {kind} pieces. Select a cell or isolate one piece.")
    target = matches[0] if matches else None
    return ApproachObservation(target, board.board_to_arm(grip.board_x, grip.board_y), grip.height_mm)


def approach_correction(observation, commanded_z, initial_target=None):
    """Return a bounded XY correction in arm mm, or None at the handoff point."""
    if (min(observation.grip_height_mm, commanded_z) < TRANSIT_MIN_Z_MM
            or abs(observation.grip_height_mm - commanded_z) > cfg.APPROACH_HEIGHT_TOLERANCE_MM):
        raise ValueError(
            f"Overhead grip height {observation.grip_height_mm:.1f} mm disagrees with a safe hover "
            f"at commanded Z {commanded_z:.1f} mm. Check the physical pose."
        )
    if observation.piece_xy is None:
        if initial_target is None:
            raise ValueError("The overhead camera cannot see the selected piece. If it is already under the jaws, use Align XY.")
        if dist(initial_target, observation.grip_xy) > cfg.APPROACH_OCCLUDED_HANDOFF_MM:
            raise ValueError("The overhead camera lost the piece before the gripper was close enough to hand off.")
        return None
    if initial_target is not None and dist(observation.piece_xy, initial_target) > cfg.APPROACH_TARGET_DRIFT_MM:
        raise ValueError("The overhead target moved during the approach.")
    error = dist(observation.piece_xy, observation.grip_xy)
    if error <= cfg.APPROACH_HANDOFF_MM:
        return None
    gain = min(cfg.APPROACH_GAIN, cfg.APPROACH_STEP_MM / error)
    return tuple((target - current) * gain for target, current in zip(observation.piece_xy, observation.grip_xy))
