"""Measured forward kinematics for the fixed-roll overhead XYZ workflow."""

import math

from config import geometry_config as geom
from config import vision_config
from config import xyz_servo_config as cfg
from .joint_calibration import JointCalibration
from .kinematic_correction import KinematicCorrection
from .kinematics import ArmKinematics, Pose, forward_kinematics


class XYZKinematics(ArmKinematics):
    def __init__(self, calibrations, servo_limits, correction=None):
        if correction is not None:
            raise ValueError('The overhead XYZ model already has its own measured correction.')
        elbow = JointCalibration(cfg.ELBOW_CALIBRATION_POINTS, extrapolation_pwm=servo_limits[3])
        references = {**geom.REFERENCE_PWM, 3: elbow.points[0][0]}
        forward, self.sideways_mm, down = cfg.GRIP_OFFSET_MM
        self.tool_pitch_offset_deg = math.degrees(math.atan2(forward, down))
        # The equivalent in-plane link length also bounds the grip's vertical sweep.
        links = (*cfg.ARM_LINKS_MM, math.hypot(forward, down))
        measured = KinematicCorrection(cfg.JOINT_ZERO_OFFSETS_DEG, links, vision_config.BOARD_CENTER_ARM_MM)
        super().__init__({**calibrations, 3: elbow}, servo_limits, measured, reference_pwm=references)

    def forward_pwm(self, pwm):
        pwm = tuple(pwm)
        base, shoulder, elbow, wrist, roll = self.pwm_to_angles(pwm)
        if pwm[4] != cfg.FIXED_ROLL_PWM:
            raise ValueError(f'The overhead XYZ model requires S5 at {cfg.FIXED_ROLL_PWM} µs.')
        pose = forward_kinematics((base, shoulder, elbow, wrist + self.tool_pitch_offset_deg, roll),
                                  self.links, base_height_mm=cfg.BASE_HEIGHT_MM)
        yaw = math.radians(base)
        x, y, z = pose.tcp
        tcp = (x - self.sideways_mm * math.sin(yaw), y + self.sideways_mm * math.cos(yaw), z)
        return Pose(tcp, shoulder + elbow + wrist, roll, {**pose.joints, 'TCP': tcp})

    def inverse_kinematics(self, x, y, z, pitch_deg, roll_deg=None, *, current=None):
        raise ValueError('The fixed-roll overhead XYZ model uses measured Jacobian control.')
