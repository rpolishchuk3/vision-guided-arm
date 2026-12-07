"""Local, camera-measured XYZ visual servo with three independent joints."""

import math

import numpy as np

from config import xyz_servo_config as cfg


def condition(jacobian):
    if jacobian.shape != (3, 3) or not np.isfinite(jacobian).all():
        raise ValueError('Expected a finite 3 by 3 XYZ Jacobian.')
    if np.linalg.matrix_rank(jacobian) != 3:
        raise ValueError('XYZ Jacobian is rank deficient.')
    value = float(np.linalg.cond(jacobian))
    if value > cfg.MAX_CONDITION:
        raise ValueError(f'XYZ Jacobian condition number {value:.1f} exceeds {cfg.MAX_CONDITION:g}.')
    return value


def numerical_column(displacement, joint_degrees):
    if abs(joint_degrees) < cfg.MIN_JOINT_DISPLACEMENT_DEG:
        raise ValueError('Calibration step is below the joint resolution threshold.')
    if np.linalg.norm(displacement) < cfg.CAMERA_NOISE_MM:
        raise ValueError('Calibration displacement is below the camera noise threshold.')
    return displacement / joint_degrees


def damped_correction(jacobian, error):
    condition(jacobian)
    system = jacobian @ jacobian.T + cfg.DAMPING**2 * np.eye(3)
    delta = cfg.GAIN * jacobian.T @ np.linalg.solve(system, error)
    peak = np.max(np.abs(delta))
    limit = cfg.MAX_JOINT_STEP_DEG * cfg.COMMAND_STEP_FRACTION
    if peak > limit:
        delta *= limit / peak
    return delta


def update_jacobian(jacobian, dq, displacement, *, backlash=False):
    if backlash:
        return jacobian, 'rejected: direction change or backlash take-up'
    if np.linalg.norm(dq) < cfg.MIN_JOINT_DISPLACEMENT_DEG:
        return jacobian, 'rejected: joint step below resolution'
    if np.linalg.norm(displacement) < cfg.CAMERA_NOISE_MM:
        return jacobian, 'rejected: displacement below camera noise'
    updated = jacobian + np.outer(displacement - jacobian @ dq, dq) / (dq @ dq)
    try:
        condition(updated)
    except (ValueError, np.linalg.LinAlgError) as exc:
        return jacobian, f'rejected: {exc}'
    return updated, 'accepted'


def reached(error):
    return math.hypot(*error[:2]) <= cfg.XY_TOLERANCE_MM and abs(error[2]) <= cfg.Z_TOLERANCE_MM


def reversal(previous, requested):
    direction = np.sign(requested)
    return (previous != 0) & (direction != 0) & (previous != direction)


def require_workspace(point):
    if len(point) != 3 or not all(math.isfinite(v) and lo <= v <= hi
                                 for v, (lo, hi) in zip(point, cfg.WORKSPACE_MM)):
        raise ValueError(f'XYZ {np.round(point, 2)} is outside the configured workspace.')


class XYZServo:
    def __init__(self, arm, measure, *, compensate=cfg.COMPENSATE_WRIST, base_probe_direction=None, log=print):
        self.arm = arm
        self.model = arm.kinematics
        self.measure = measure
        self.compensate = compensate
        self.base_probe_direction = base_probe_direction
        self.hold_pitch_deg = cfg.WRIST_PITCH_DEG
        self.log = log
        self.directions = np.zeros(3)
        self.travel = 0.0
        self.jacobian = None

    def observe(self):
        point = np.asarray(self.measure(), dtype=float)
        require_workspace(point)
        pose = self.model.forward_pwm(self.arm.joint_pwm())
        z_error = abs(point[2] - pose.tcp[2])
        if z_error > cfg.MAX_MODEL_Z_ERROR_MM:
            raise ValueError(f'Camera height and modeled grip Z disagree. Camera Z {point[2]:.1f} mm, '
                             f'modeled Z {pose.tcp[2]:.1f} mm, difference {z_error:.1f} mm '
                             f'(limit {cfg.MAX_MODEL_Z_ERROR_MM:.1f} mm). Check the physical clearance and calibration.')
        return point

    def plan(self, delta, *, start=None):
        if start is None:
            start = self.arm.joint_pwm()
        angles = np.asarray(self.model.pwm_to_angles(start))
        desired = angles.copy()
        desired[:3] += delta
        if self.compensate:
            desired[3] = self.hold_pitch_deg - desired[1] - desired[2]
        converted = self.model.angles_to_pwm(desired)
        # Preserve unchanged channels, including S5, through PWM quantization.
        target = tuple(converted[i] if desired[i] != angles[i] else start[i] for i in range(5))
        actual = np.asarray(self.model.pwm_to_angles(target))
        achieved = actual[:3] - angles[:3]
        if not np.any(achieved):
            raise ValueError('Correction is below the available PWM resolution.')
        if np.max(np.abs(achieved)) > cfg.MAX_JOINT_STEP_DEG:
            raise ValueError('Quantized joint correction exceeds the configured step limit.')
        if abs(actual[3] - angles[3]) > cfg.MAX_WRIST_STEP_DEG:
            raise ValueError('S4 compensation exceeds the configured wrist step limit.')
        for i, limits in enumerate(cfg.JOINT_LIMITS_DEG):
            if limits is not None and not limits[0] <= actual[i] <= limits[1]:
                raise ValueError(f'S{i + 1} exceeds the configured XYZ joint limits.')
        require_workspace(self.model.forward_pwm(start).tcp)
        require_workspace(self.model.forward_pwm(target).tcp)
        self.model.validate_path(start, target)
        return target, achieved

    def plan_takeup(self, delta):
        peak = np.max(np.abs(delta))
        if peak == 0:
            return []
        if peak <= cfg.MAX_JOINT_STEP_DEG:
            return [self.plan(delta)]

        # Split large take-up over checked commands with room for PWM rounding.
        steps = math.ceil(peak / (cfg.MAX_JOINT_STEP_DEG * cfg.COMMAND_STEP_FRACTION))
        start = self.arm.joint_pwm()
        origin = angles = np.asarray(self.model.pwm_to_angles(start)[:3])
        plans = []
        for index in range(1, steps + 1):
            goal = origin + delta * (index / steps)
            plan = self.plan(goal - angles, start=start)
            plans.append(plan)
            start, _ = plan
            angles = np.asarray(self.model.pwm_to_angles(start)[:3])
        return plans

    def send(self, plan):
        target, achieved = plan
        travel = np.sum(np.abs(achieved))
        if self.travel + travel > cfg.MAX_TOTAL_JOINT_TRAVEL_DEG:
            raise ValueError('XYZ joint travel budget exhausted.')
        self.arm.move_joints(target)
        self.travel += travel
        changed = achieved != 0
        self.directions[changed] = np.sign(achieved[changed])
        self.arm.wait(cfg.SETTLE_S)
        return achieved

    def send_takeup(self, plans, position):
        for plan in plans:
            self.send(plan)
            position = self.observe()
        return position

    def move(self, delta, before):
        reversed_axes = reversal(self.directions, delta)
        take_up = np.where(reversed_axes, np.sign(delta) * np.asarray(cfg.BACKLASH_DEG), 0.0)
        if np.any(take_up):
            self.log(f'Backlash take-up S1–S3 [deg] {take_up}. No Jacobian update.')
            before = self.send_takeup(self.plan_takeup(take_up), before)
        dq = self.send(self.plan(delta))
        after = self.observe()
        return dq, after - before, after, bool(np.any(reversed_axes))

    def calibrate(self, position):
        columns = []
        for axis in range(3):
            delta = np.zeros(3)
            delta[axis] = cfg.CALIBRATION_STEP_DEG
            take_up = np.zeros(3)
            take_up[axis] = cfg.BACKLASH_DEG[axis]
            directions = (1, -1)
            if axis == 0 and self.base_probe_direction is not None:
                directions = (self.base_probe_direction,)
            for index, direction in enumerate(directions):
                try:
                    preload = self.plan_takeup(direction * take_up)
                    probe = self.plan(direction * delta, start=preload[-1][0] if preload else None)
                except ValueError:
                    if index == len(directions) - 1:
                        raise
                else:
                    break
            if preload:
                self.log(f'Preloading S{axis + 1} before measuring the Jacobian column.')
                position = self.send_takeup(preload, position)
            dq = self.send(probe)
            after = self.observe()
            displacement = after - position
            columns.append(numerical_column(displacement, dq[axis]))
            self.log(f'Calibrated S{axis + 1}: {dq[axis]:+.3f} deg, measured XYZ change {displacement} mm.')
            # The return reverses direction. Take up its backlash before the next probe.
            _, _, position, _ = self.move(-dq, after)
        self.jacobian = np.column_stack(columns)
        self.log(f'Initial Jacobian [mm/deg]\n{self.jacobian}')
        self.log(f'Initial Jacobian condition {condition(self.jacobian):.2f}')
        return position

    def confirm_endpoint(self, target, position):
        if not reached(target - position):
            return position
        self.arm.wait(cfg.SETTLE_S)
        position = self.observe()
        if not reached(target - position):
            self.log(f'Endpoint confirmation outside tolerance. Grip XYZ [mm] {position}.')
        return position

    def run(self, target=None):
        """Run one move, or run and check only the probes when no target is given."""
        try:
            return self._run(None if target is None else np.asarray(target, dtype=float))
        except (Exception, KeyboardInterrupt):
            self.arm.hold()
            raise

    def _run(self, target):
        if target is not None:
            require_workspace(target)
        start_pwm = self.arm.joint_pwm()
        pose = self.model.forward_pwm(start_pwm)
        if self.compensate and abs(pose.pitch_deg - cfg.WRIST_PITCH_DEG) > cfg.START_PITCH_TOLERANCE_DEG:
            raise ValueError(f'Start from a verified hover at the configured wrist pitch. '
                             f'Modeled pitch {pose.pitch_deg:+.1f}° (expected {cfg.WRIST_PITCH_DEG:+.1f}° '
                             f'± {cfg.START_PITCH_TOLERANCE_DEG:.1f}°), modeled grip Z {pose.tcp[2]:.1f} mm, '
                             f'commanded S1–S5 PWM {tuple(start_pwm)}.')
        # Hold the checked starting pitch so the first base probe isolates S1.
        self.hold_pitch_deg = pose.pitch_deg
        self.arm.wait(cfg.SETTLE_S)
        position = self.observe()
        if target is None:
            return self.calibrate(position)
        position = self.confirm_endpoint(target, position)
        if np.linalg.norm(target - position) > cfg.MAX_TARGET_DISTANCE_MM:
            raise ValueError('Target is too far from the starting point for a local XYZ run.')
        if reached(target - position):
            return position
        position = self.calibrate(position)
        stalls = increases = 0
        for iteration in range(1, cfg.MAX_ITERATIONS + 1):
            position = self.confirm_endpoint(target, position)
            error = target - position
            if reached(error):
                return position
            error_norm = np.linalg.norm(error)
            angles = self.model.pwm_to_angles(self.arm.joint_pwm())
            delta = damped_correction(self.jacobian, error)
            self.log(f'Iteration {iteration} | target XYZ {target} | current XYZ {position} | '
                     f'error {error} | norm {error_norm:.2f} mm | joints {angles} deg | requested {delta} deg | '
                     f'condition {condition(self.jacobian):.2f}\nJacobian [mm/deg]\n{self.jacobian}')
            try:
                dq, displacement, position, backlash = self.move(delta, position)
            except (Exception, KeyboardInterrupt) as exc:
                self.log(f'Jacobian update rejected: no valid settled measurement ({exc}).')
                raise
            self.jacobian, update = update_jacobian(self.jacobian, dq, displacement, backlash=backlash)
            self.log(f'Measured XYZ displacement {displacement} mm | sent S1–S3 {dq} deg | '
                     f'backlash {backlash} | Jacobian update {update}.')
            stalls = stalls + 1 if np.linalg.norm(displacement) < cfg.CAMERA_NOISE_MM else 0
            increases = increases + 1 if np.linalg.norm(target - position) > error_norm + cfg.CAMERA_NOISE_MM else 0
            if stalls >= cfg.MAX_CONSECUTIVE_STALLS:
                raise ValueError('XYZ stopped after repeated commands with no measurable movement.')
            if increases >= cfg.MAX_CONSECUTIVE_INCREASES:
                raise ValueError('XYZ error increased after successive corrections.')
        position = self.confirm_endpoint(target, position)
        if reached(target - position):
            return position
        raise ValueError('XYZ iteration limit reached before reaching tolerance.')
