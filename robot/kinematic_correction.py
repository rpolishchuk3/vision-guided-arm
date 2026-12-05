"""Kinematic correction fitted by scripts/calibrate_kinematics.py, applied by robot/kinematics.py.

The correction holds an angle offset for each joint (added to the angle the joint's calibration
curve gives), the fitted link lengths, and how much the shoulder and elbow sag per 100 mm of reach. It was fitted with the board placed at a particular
BOARD_CENTER_ARM_MM, which is stored with it so a later change to that setting can be noticed.
"""

from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from config import calibration_config as cal
from config import vision_config


CORRECTION_PATH = Path(__file__).resolve().parents[1] / "config" / cal.CORRECTION_FILE


@dataclass(frozen=True)
class KinematicCorrection:
    joint_offsets_deg: tuple        # S1 to S5, added to the kinematic angles
    links_mm: tuple                 # upper arm, forearm, tool
    board_center_arm_mm: tuple      # BOARD_CENTER_ARM_MM the fit used
    rms_before_mm: float = None     # fit quality, for the record
    rms_after_mm: float = None
    data_file: str = None           # raw measurements the fit came from
    sag_deg_per_100mm: tuple = (0.0, 0.0)   # shoulder and elbow droop per 100 mm of reach


def load_kinematic_correction(path=CORRECTION_PATH):
    """The saved correction, or None if the arm was never calibrated with the camera."""

    path = Path(path)
    if not path.exists():
        return None

    with open(path, encoding="utf-8") as file:
        data = json.load(file)
    if not isinstance(data, dict) or data.get("version") != 1:
        raise ValueError("Invalid kinematic correction file " + str(path))

    return KinematicCorrection(
        tuple(data["joint_offsets_deg"]),
        tuple(data["links_mm"]),
        tuple(data["board_center_arm_mm"]),
        data.get("rms_before_mm"),
        data.get("rms_after_mm"),
        data.get("data_file"),
        tuple(data.get("sag_deg_per_100mm", (0.0, 0.0))),
    )


def save_kinematic_correction(correction, path=CORRECTION_PATH):
    """Write the correction through a temporary file, so a crash cannot leave half a file."""

    path = Path(path)
    data = {
        "version": 1,
        "joint_offsets_deg": list(correction.joint_offsets_deg),
        "links_mm": list(correction.links_mm),
        "board_center_arm_mm": list(correction.board_center_arm_mm),
        "rms_before_mm": correction.rms_before_mm,
        "rms_after_mm": correction.rms_after_mm,
        "data_file": correction.data_file,
        "sag_deg_per_100mm": list(correction.sag_deg_per_100mm),
    }

    staged = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as output:
            staged = Path(output.name)
            json.dump(data, output, indent=2)
            output.write("\n")
        staged.replace(path)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def board_mismatch_message(correction):
    """A warning if BOARD_CENTER_ARM_MM changed since the fit, otherwise None. The joint offsets
    partly absorb where the board was, so they are only valid with the same board placement."""

    if correction is None:
        return None

    used = correction.board_center_arm_mm
    current = vision_config.BOARD_CENTER_ARM_MM
    dx = current[0] - used[0]
    dy = current[1] - used[1]
    if abs(dx) < 0.05 and abs(dy) < 0.05:
        return None
    return ("The kinematic correction expects BOARD_CENTER_ARM_MM = ({:.1f}, {:.1f}) but config/vision_config.py "
            "has ({:.1f}, {:.1f}). Set it to the expected value, or if the board moved, run "
            "scripts/calibrate_kinematics.py again.".format(used[0], used[1], current[0], current[1]))


def saved_correction_or_none(say=print):
    """Load the saved correction for the real arm, warning about a changed board placement."""

    correction = load_kinematic_correction()
    message = board_mismatch_message(correction)
    if message is not None:
        say("Warning: " + message)
    return correction
