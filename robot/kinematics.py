"""Analytical kinematics for the five positioning joints. Public units are mm and degrees."""

from dataclasses import dataclass
from itertools import product
import math

from config import geometry_config as geom
from .joint_calibration import JointCalibration


EPS_MM = 1e-8
EPS_DEG = 1e-8
LINKS = (geom.UPPER_ARM_MM, geom.FOREARM_MM, geom.TOOL_MM)


@dataclass(frozen=True)
class Pose:
    tcp: tuple[float, float, float]
    pitch_deg: float
    roll_deg: float
    joints: dict


@dataclass(frozen=True)
class IKSolution:
    angles_deg: tuple
    pwm: tuple
    elbow: str


@dataclass(frozen=True)
class _CalibratedAxis:
    calibration: JointCalibration
    reference: float
    direction: int
    pwm_limits: tuple
    angle_limits: tuple
    max_slope: float


def _joint_values(values):
    values = tuple(values)
    if len(values) != len(geom.JOINTS) or not all(math.isfinite(v) for v in values):
        raise ValueError('Expected five finite values ordered S1 through S5.')
    return values


def z_compensation_mm(x):
    """Estimated loss of TCP height at arm-frame X, clamped to the measured rows."""
    if not geom.Z_COMPENSATION_ENABLED:
        return 0.0
    rows = sorted(geom.Z_COMPENSATION_BY_ROW_MM.items())
    if x <= rows[0][0]:
        return rows[0][1]
    for (left_x, left_z), (right_x, right_z) in zip(rows, rows[1:]):
        if x <= right_x:
            fraction = (x - left_x) / (right_x - left_x)
            return left_z + fraction * (right_z - left_z)
    return rows[-1][1]


def forward_kinematics(angles_deg, links=LINKS, lateral_mm=geom.LATERAL_TCP_OFFSET_MM):
    """Compute TCP and joint locations from kinematic angles ordered S1 to S5.
    links is (upper arm, forearm, tool) in mm. A kinematic correction may replace the measured ones.
    lateral_mm moves only the TCP sideways out of the arm plane, positive to the right looking
    outward along the arm. Only TCP height includes the empirical Z compensation."""
    a1, a2, a3, a4, a5 = _joint_values(angles_deg)
    yaw = math.radians(a1)
    cos_yaw, sin_yaw = math.cos(yaw), math.sin(yaw)
    radial, z = geom.SHOULDER_OFFSET_MM, geom.BASE_HEIGHT_MM
    joints = {'S1': (0.0, 0.0, z), 'S2': (radial * cos_yaw, radial * sin_yaw, z)}
    pitch = a2 + a3 + a4
    for name, length, angle in zip(('S3', 'S4', 'TCP'), links, (a2, a2 + a3, pitch)):
        direction = math.radians(angle)
        radial += length * math.cos(direction)
        z += length * math.sin(direction)
        joints[name] = (radial * cos_yaw, radial * sin_yaw, z)

    # The grip point sits lateral_mm to the right of the arm plane. Looking outward along the
    # heading (cos yaw, sin yaw), the right-hand direction is (sin yaw, -cos yaw).
    in_plane = joints['TCP']
    tcp_x = in_plane[0] + lateral_mm * sin_yaw
    tcp_y = in_plane[1] - lateral_mm * cos_yaw
    joints['TCP'] = (tcp_x, tcp_y, in_plane[2] - z_compensation_mm(tcp_x))
    return Pose(joints['TCP'], pitch, a5, joints)


def _clamp(value, lo, hi):
    return min(hi, max(lo, value))


def _equivalents(value, limits):
    lo, hi = limits
    value = math.remainder(value, 360)
    first = math.ceil((lo - value - EPS_DEG) / 360)
    last = math.floor((hi - value + EPS_DEG) / 360)
    return [_clamp(value + 360 * k, lo, hi) for k in range(first, last + 1)]


class ArmKinematics:
    """Use the existing calibration curves and the limits advertised by the controller.

    correction is an optional robot.kinematic_correction.KinematicCorrection fitted from camera
    measurements. Its joint offsets are added to the angles the calibration curves give, and its
    link lengths replace the measured ones.
    joint_offsets_deg are the hand-taught offsets, by default HAND_TAUGHT_JOINT_OFFSETS_DEG: IK
    turns angle + offset into a pulse, and FK turns a pulse into its angle - offset."""

    def __init__(self, calibrations, servo_limits, correction=None, lateral_mm=None, joint_offsets_deg=None):
        self.correction = correction
        # Hand-taught joint offsets (geometry_config.HAND_TAUGHT_JOINT_OFFSETS_DEG unless given):
        # an angle needs the pulse of angle + offset, and a pulse means its angle - offset
        if joint_offsets_deg is None:
            hand_offsets = []
            for joint in geom.JOINTS:
                hand_offsets.append(geom.HAND_TAUGHT_JOINT_OFFSETS_DEG[joint])
            self.hand_offsets = tuple(hand_offsets)
        else:
            self.hand_offsets = tuple(joint_offsets_deg)
        # Sideways grip point offset used by both FK and IK, so it is applied exactly once each way
        if lateral_mm is None:
            self.lateral_mm = geom.LATERAL_TCP_OFFSET_MM
        else:
            self.lateral_mm = lateral_mm
        self.offsets = (0.0,) * len(geom.JOINTS)
        self.links = LINKS
        if correction is not None:
            self.offsets = tuple(correction.joint_offsets_deg)
            self.links = tuple(correction.links_mm)
        self.axes = []
        for i in geom.JOINTS:
            calibration = calibrations.get(i)
            if calibration is None or not calibration.ready:
                raise ValueError(f'S{i} needs an angular calibration.')
            board_lo, board_hi = servo_limits[i]
            lo = max(board_lo, calibration.curve[0][0])
            hi = min(board_hi, calibration.curve[-1][0])
            if lo >= hi:
                raise ValueError(f'S{i} has no calibrated range within its PWM limits.')
            try:
                reference = calibration.pwm_to_angle(geom.REFERENCE_PWM[i])
            except ValueError as exc:
                raise ValueError(f'S{i} reference PWM is outside its calibration.') from exc
            direction = geom.JOINT_DIRECTION[i]
            bounds = tuple(sorted(direction * (calibration.pwm_to_angle(p) - reference)
                                  for p in (lo, hi)))
            slope = max(abs((b[1] - a[1]) / (b[0] - a[0]))
                        for a, b in zip(calibration.curve, calibration.curve[1:]))
            self.axes.append(_CalibratedAxis(calibration, reference, direction, (lo, hi), bounds, slope))
        # The angle added to each calibrated angle: the fitted correction offset minus the
        # hand-taught offset. self.offsets keeps the fitted correction alone.
        shifts = []
        for fitted, hand in zip(self.offsets, self.hand_offsets):
            shifts.append(fitted - hand)
        self.angle_shifts = tuple(shifts)
        # The usable angles move with the shifts. axis.angle_limits keeps the uncorrected ones.
        corrected_limits = []
        for axis, offset in zip(self.axes, self.angle_shifts):
            corrected_limits.append((axis.angle_limits[0] + offset, axis.angle_limits[1] + offset))
        self.angle_limits = tuple(corrected_limits)

    def pwm_to_angles(self, pwm):
        angles = []
        for i, pulse, axis, offset in zip(geom.JOINTS, _joint_values(pwm), self.axes, self.angle_shifts):
            lo, hi = axis.pwm_limits
            if not lo <= pulse <= hi:
                raise ValueError(f'S{i} PWM must be in its calibrated range {lo}–{hi} µs.')
            angles.append(axis.direction * (axis.calibration.pwm_to_angle(pulse) - axis.reference) + offset)
        return tuple(angles)

    def angles_to_pwm(self, angles_deg):
        pwm = []
        for i, corrected, axis, offset in zip(geom.JOINTS, _joint_values(angles_deg), self.axes, self.angle_shifts):
            # Remove the shift (fitted offset minus hand-taught offset) to get the angle the
            # calibration curve describes
            angle = corrected - offset
            lo, hi = axis.pwm_limits
            amin, amax = axis.angle_limits
            if not amin - EPS_DEG <= angle <= amax + EPS_DEG:
                raise ValueError(f'S{i} angle is outside its calibrated servo limits.')
            gui_angle = axis.reference + axis.direction * _clamp(angle, amin, amax)
            gui_angle = _clamp(gui_angle, *axis.calibration.angle_limits)
            pulse = axis.calibration.angle_to_pwm(gui_angle)
            if not lo <= pulse <= hi:
                raise ValueError(f'S{i} angle converts outside the configured PWM limits.')
            pwm.append(pulse)
        return tuple(pwm)

    def forward_pwm(self, pwm):
        return forward_kinematics(self.pwm_to_angles(pwm), self.links, self.lateral_mm)

    def inverse_kinematics(self, x, y, z, pitch_deg, roll_deg=None, *, current=None):
        """Return valid branches ordered by least travel from current kinematic angles."""
        if not all(math.isfinite(v) for v in (x, y, z, pitch_deg)):
            raise ValueError('X, Y, Z and pitch must be finite numbers.')
        if roll_deg is not None and not math.isfinite(roll_deg):
            raise ValueError('Roll must be a finite number.')
        preferred = _joint_values(current) if current is not None else (0,) * len(geom.JOINTS)
        yaw_limits, shoulder_limits, elbow_limits, wrist_limits, roll_limits = self.angle_limits
        rolls = ([_clamp(preferred[4], *roll_limits)] if roll_deg is None
                 else _equivalents(roll_deg, roll_limits))
        # radial is the reach inside the arm plane, from the base axis to below the grip point
        planes, radial = self._arm_planes(x, y, preferred[0], yaw_limits)

        upper, forearm, tool = self.links
        pitch_deg = math.remainder(pitch_deg, 360)
        pitch = math.radians(pitch_deg)
        wrist_z = z + z_compensation_mm(x) - geom.BASE_HEIGHT_MM - tool * math.sin(pitch)
        # Check both signed radial planes geometrically before reporting a joint-limit error.
        wrist_offset = geom.SHOULDER_OFFSET_MM + tool * math.cos(pitch)
        if not any(abs(upper - forearm) - EPS_MM <= math.hypot(r - wrist_offset, wrist_z)
                   <= upper + forearm + EPS_MM for r in (radial, -radial)):
            raise ValueError('Target is outside the workspace at the requested pitch.')

        solutions = {}
        for base, radius in planes:
            wrist_r = radius - wrist_offset
            distance = math.hypot(wrist_r, wrist_z)
            if not abs(upper - forearm) - EPS_MM <= distance <= upper + forearm + EPS_MM:
                continue
            cosine = (distance**2 - upper**2 - forearm**2) / (2 * upper * forearm)
            if abs(abs(cosine) - 1) <= 1e-12:
                cosine = math.copysign(1, cosine)
            bend = math.acos(_clamp(cosine, -1, 1))
            singular = abs(math.sin(bend)) < 1e-12
            for elbow, label in ((-bend, 'elbow-up'), (bend, 'elbow-down')):
                shoulder = (math.atan2(wrist_z, wrist_r)
                            - math.atan2(forearm * math.sin(elbow), upper + forearm * math.cos(elbow)))
                s2, s3 = math.degrees(shoulder), math.degrees(elbow)
                s4 = pitch_deg - s2 - s3
                for s2_eq, s3_eq, s4_eq, roll in product(_equivalents(s2, shoulder_limits),
                                                         _equivalents(s3, elbow_limits),
                                                         _equivalents(s4, wrist_limits), rolls):
                    angles = (base, s2_eq, s3_eq, s4_eq, roll)
                    pwm = self.angles_to_pwm(angles)
                    solutions.setdefault(pwm, IKSolution(angles, pwm, 'singular' if singular else label))
        if not solutions:
            raise ValueError('No IK solution within the calibrated servo limits at this pitch and roll.')
        return sorted(solutions.values(), key=lambda s: sum((q - p)**2 for q, p in
                                                            zip(self.pwm_to_angles(s.pwm), preferred)))

    def _arm_planes(self, x, y, preferred_base, yaw_limits):
        """Base angles and signed in-plane reaches that put the grip point above (x, y).
        Returns (planes, reach): planes is a list of (base angle in degrees, signed planar reach
        in mm), where a negative reach means the arm reaches back over the base, and reach is the
        unsigned planar reach. Raises ValueError when the target is too close to the base axis
        for the sideways offset."""

        offset = self.lateral_mm
        rho = math.sqrt(x**2 + y**2)

        # Step 1: no offset and a target on the base axis, so the base angle is free
        if offset == 0 and rho <= EPS_MM:
            # Keep the current base angle if possible
            return [(_clamp(preferred_base, *yaw_limits), 0.0)], 0.0

        # Step 2: the grip point is offset sideways, so it cannot reach within the offset of the axis
        if rho <= abs(offset):
            raise ValueError(f'Target is {rho:.1f} mm from the base axis, inside the {abs(offset):g} mm '
                             'sideways grip offset, so no base angle reaches it.')

        # Step 3: the reach inside the arm plane, and how far the heading turns away from the target
        reach = math.sqrt(rho**2 - offset**2)
        target_heading = math.degrees(math.atan2(y, x))
        turn = math.degrees(math.asin(offset / rho))

        # A grip point to the right of the arm plane needs the arm aimed left of the target, so
        # the forward heading is target_heading + turn. Reaching back over the base turns the
        # arm around, which puts the offset on the other side, so that heading is
        # target_heading + 180 - turn with a negative reach.
        planes = []
        for heading, signed_reach in ((target_heading + turn, reach), (target_heading + 180 - turn, -reach)):
            for base in _equivalents(heading, yaw_limits):
                planes.append((base, signed_reach))
        return planes, reach

    def check_table(self, pose):
        for name in ('S2', 'S3', 'S4', 'TCP'):
            if pose.joints[name][2] < geom.TABLE_CLEARANCE_MM:
                raise ValueError(f'{name} goes below the {geom.TABLE_CLEARANCE_MM:g} mm table clearance.')

    def validate_path(self, start_pwm, target_pwm):
        """Bound table clearance over the synchronized, monotonic PWM interpolation."""
        start_pwm, target_pwm = tuple(start_pwm), tuple(target_pwm)
        self.check_table(self.forward_pwm(start_pwm))
        self.check_table(self.forward_pwm(target_pwm))
        delta = tuple(b - a for a, b in zip(start_pwm, target_pwm))
        pitch_slopes = tuple(axis.max_slope for axis in self.axes[1:4])
        z_slope = 0.0
        if geom.Z_COMPENSATION_ENABLED:
            rows = sorted(geom.Z_COMPENSATION_BY_ROW_MM.items())
            z_slope = max((abs(b_z - a_z) / (b_x - a_x)
                           for (a_x, a_z), (b_x, b_z) in zip(rows, rows[1:])), default=0.0)
        yaw_radius = abs(geom.SHOULDER_OFFSET_MM) + sum(self.links) + abs(self.lateral_mm)

        def check_interval(lo, hi, depth):
            mid = (lo + hi) * 0.5
            pose = self.forward_pwm(a + mid * d for a, d in zip(start_pwm, delta))
            self.check_table(pose)
            # Bound height loss using |sin(a) - sin(b)| <= |a - b| and the
            # largest calibration slope. The extra half µs covers PWM rounding.
            half_width = (hi - lo) * 0.5
            sweep = height_bound = 0.0
            for name, length, d, slope in zip(('S3', 'S4', 'TCP'), self.links, delta[1:4], pitch_slopes):
                sweep += math.radians((abs(d) * half_width + 0.5) * slope) if d else 0.0
                height_bound += length * sweep
                if name == 'TCP' and z_slope:
                    # The same pitch sweep bounds planar reach. Yaw also changes TCP X,
                    # including the projection of the fixed lateral offset.
                    base_sweep = (math.radians((abs(delta[0]) * half_width + 0.5) * self.axes[0].max_slope)
                                  if delta[0] else 0.0)
                    x_bound = height_bound + yaw_radius * base_sweep
                    height_bound += x_bound * z_slope
                if pose.joints[name][2] - height_bound < geom.TABLE_CLEARANCE_MM:
                    break
            else:
                return
            if depth == 10:
                raise ValueError('Cannot verify table clearance over this motion. Choose a higher waypoint.')
            check_interval(lo, mid, depth + 1)
            check_interval(mid, hi, depth + 1)

        check_interval(0.0, 1.0, 0)
