"""Kinematic correction fitted by scripts/calibrate_kinematics.py, applied by robot/kinematics.py.

The correction holds an angle offset for each joint (added to the angle the joint's calibration
curve gives), the fitted link lengths, and how much the shoulder and elbow sag per 100 mm of reach. It was fitted with the board placed at a particular
BOARD_CENTER_ARM_MM, which is stored with it so a later change to that setting can be noticed.
"""

from dataclasses import dataclass
import json
import math
from pathlib import Path
from tempfile import NamedTemporaryFile

from config import calibration_config as cal
from config import vision_config
from config.geometry_config import TOOL_MM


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


def implausible_values(correction):
    """Reasons a correction's values are physically implausible, an empty list if none. Such a
    fit usually bent its values to absorb a structural error and is only valid near its data."""

    reasons = []
    for joint, offset in enumerate(correction.joint_offsets_deg, 1):
        if abs(offset) > cal.MAX_PLAUSIBLE_OFFSET_DEG:
            reasons.append("S{} offset {:+.1f} deg is beyond {:.0f} deg".format(
                joint, offset, cal.MAX_PLAUSIBLE_OFFSET_DEG))
    for name, sag in zip(("shoulder", "elbow"), correction.sag_deg_per_100mm):
        if abs(sag) > cal.MAX_PLAUSIBLE_SAG_DEG_PER_100MM:
            reasons.append("{} sag {:+.1f} deg per 100 mm is beyond {:.0f}".format(
                name, sag, cal.MAX_PLAUSIBLE_SAG_DEG_PER_100MM))
    # Imported here because robot.kinematics is the module that applies corrections
    from robot.kinematics import LINKS
    for name, length, measured in zip(("upper arm", "forearm", "tool"), correction.links_mm, LINKS):
        if abs(length - measured) > cal.MAX_PLAUSIBLE_LINK_CHANGE_MM:
            reasons.append("{} {:.1f} mm is more than {:.0f} mm from the measured {:.0f} mm".format(
                name, length, cal.MAX_PLAUSIBLE_LINK_CHANGE_MM, measured))
    return reasons


def park_check(correction):
    """(problems, warnings) of a correction at the park pulses. A problem means the corrected
    model puts a joint or the grip point below the table clearance at park, which cannot be
    true, so the correction must not be used. A warning means it moves the park grip point a lot."""

    # Imported here because robot.pick_place imports this module's users
    from config import geometry_config as geom
    from robot.pick_place import offline_kinematics, park_pwm

    problems = []
    warnings = []
    try:
        corrected = offline_kinematics(correction).forward_pwm(park_pwm())
    except ValueError as exc:
        return ["the park pulses cannot be converted with it: " + str(exc)], warnings
    measured = offline_kinematics().forward_pwm(park_pwm())

    for name in ("S3", "S4", "TCP"):
        height = corrected.joints[name][2]
        if height < geom.TABLE_CLEARANCE_MM:
            problems.append("at the park pulses it puts {} at {:.0f} mm, below the {:.0f} mm table clearance".format(
                name, height, geom.TABLE_CLEARANCE_MM))

    dx = corrected.tcp[0] - measured.tcp[0]
    dy = corrected.tcp[1] - measured.tcp[1]
    dz = corrected.tcp[2] - measured.tcp[2]
    shift = math.sqrt(dx**2 + dy**2 + dz**2)
    if shift > cal.PARK_MAX_SHIFT_MM:
        warnings.append("it moves the park grip point by {:.0f} mm, from ({:.0f}, {:.0f}, {:.0f}) to ({:.0f}, {:.0f}, "
                        "{:.0f}) mm".format(shift, measured.tcp[0], measured.tcp[1], measured.tcp[2],
                                            corrected.tcp[0], corrected.tcp[1], corrected.tcp[2]))
    return problems, warnings


def save_warning(correction):
    """A loud warning to show before saving a correction, or None when it looks sane. Covers
    implausible values and the park pose check."""

    reasons = implausible_values(correction)
    problems, warnings = park_check(correction)
    everything = reasons + problems + warnings
    if len(everything) == 0:
        return None

    lines = ["!" * 78,
             "WARNING: this fit is not physically plausible. It matches its own points, but",
             "the model has a structural error that the values were bent to absorb, so it is",
             "only valid near those points and can be badly wrong elsewhere:"]
    for reason in everything:
        lines.append("  - " + reason)
    if problems:
        lines.append("It would be REFUSED when loaded, because of the park pose check.")
    lines.append("Find the cause (calibration curves, references, a slipped horn, a servo that")
    lines.append("cannot hold the arm) instead of saving this.")
    lines.append("!" * 78)
    return "\n".join(lines)


# Typed to save a correction that save_warning complains about
SAVE_ANYWAY_TEXT = "save anyway"


def saved_correction_or_none(say=print, path=CORRECTION_PATH):
    """Load the saved correction for the real arm after checking its tool length and park pose."""

    correction = load_kinematic_correction(path)
    if correction is None:
        return None

    # Both fitters keep the measured tool length fixed while finding the correction.
    tool = correction.links_mm[2]
    if tool != TOOL_MM:
        say("REFUSED the kinematic correction in {}: it was fitted for a {} mm tool, but TOOL_MM is {} mm. "
            "Refit the raw measurements with the current geometry. Planning with the measured model.".format(
                path, tool, TOOL_MM))
        return None

    problems, warnings = park_check(correction)
    if problems:
        say("REFUSED the kinematic correction in {}: {}. Planning with the measured model. Rename or delete the "
            "file to stop this message.".format(path, "; ".join(problems)))
        return None
    for reason in implausible_values(correction) + warnings:
        say("Warning about the kinematic correction in {}: {}.".format(path, reason))

    message = board_mismatch_message(correction)
    if message is not None:
        say("Warning: " + message)
    return correction
