"""Storage and validation for the two-cell PWM experiment."""

from dataclasses import dataclass
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from config import motion_config as cfg
from config.geometry_config import JOINTS
from robot.gripper import GRIPPER_MOTOR, load_gripper_calibration
from robot.joint_calibration import PWM_LIMITS_US
from robot.pick_place import check_transit


POSE_PATH = Path(__file__).resolve().parents[1] / 'data' / 'teach_replay' / 'poses.json'
LOG_PATH = POSE_PATH.with_name('runs.jsonl')
POSE_NAMES = ('Cell A Hover', 'Cell A Grasp', 'Cell B Hover', 'Cell B Grasp', 'Safe Transit')
TRANSIT = POSE_NAMES[-1]
CELL_POSES = {'A': POSE_NAMES[:2], 'B': POSE_NAMES[2:4]}
CELLS = {'A': (1, 1), 'B': (1, 2)}


def load_poses(path=POSE_PATH):
    try:
        with path.open(encoding='utf-8') as file:
            data = json.load(file)
    except FileNotFoundError:
        return {}
    if not isinstance(data, dict) or data.get('version') != 1 or not isinstance(data.get('poses'), dict):
        raise ValueError('Invalid Teach & Replay pose file.')
    poses = {}
    low, high = PWM_LIMITS_US
    for name, pwm in data['poses'].items():
        if (name not in POSE_NAMES or not isinstance(pwm, list) or len(pwm) != len(JOINTS)
                or any(type(pulse) is not int or not low <= pulse <= high for pulse in pwm)):
            raise ValueError(f'Invalid taught PWM for {name}.')
        poses[name] = tuple(pwm)
    return poses


def save_poses(poses, path=POSE_PATH):
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = None
    try:
        with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as file:
            staged = Path(file.name)
            json.dump({'version': 1, 'poses': poses}, file, indent=2)
            file.write('\n')
        staged.replace(path)
    finally:
        if staged is not None:
            staged.unlink(missing_ok=True)


def gripper_calibration(limits):
    try:
        calibration = load_gripper_calibration()
    except (KeyError, ValueError) as exc:
        raise ValueError(f'Invalid gripper calibration. {exc}') from exc
    if calibration is None:
        raise ValueError('Calibrate S6 before running a transfer.')
    calibration.validate(limits)
    return calibration


@dataclass(frozen=True)
class Command:
    label: str
    pwm: tuple | int
    transit: bool = False
    settle_s: float = 0
    confirm: bool = True

    def resulting_pose(self, start):
        if isinstance(self.pwm, tuple):
            return (*self.pwm, start[-1])
        return (*start[:-1], self.pwm)


def transfer_commands(poses, source, destination, gripper):
    missing = [name for name in POSE_NAMES if name not in poses]
    if missing:
        raise ValueError('Teach these poses first: ' + ', '.join(missing))
    source_hover, source_grasp = CELL_POSES[source]
    dest_hover, dest_grasp = CELL_POSES[destination]
    transit = Command(TRANSIT, poses[TRANSIT], transit=True)
    release = Command('Open gripper', gripper.release_us, settle_s=cfg.RELEASE_SETTLE_S)
    return (
        transit, release,
        Command(source_hover, poses[source_hover], transit=True),
        Command(source_grasp, poses[source_grasp], settle_s=cfg.ARM_SETTLE_S),
        Command(f'Close gripper (then back off to {gripper.hold_us} µs)',
                gripper.firm_us, settle_s=cfg.GRIP_SETTLE_S),
        Command('Back off to calibrated hold', gripper.hold_us, confirm=False),
        Command(source_hover, poses[source_hover]), transit,
        Command(dest_hover, poses[dest_hover], transit=True),
        Command(dest_grasp, poses[dest_grasp], settle_s=cfg.ARM_SETTLE_S),
        release, Command(dest_hover, poses[dest_hover]), transit,
    )


def replay_command(poses, name, start):
    if name not in poses:
        raise ValueError(f'Teach {name} first.')
    for hover, grasp in CELL_POSES.values():
        if name == grasp:
            if start not in (poses.get(hover), poses[grasp]):
                raise ValueError(f'Replay {hover} before {grasp}.')
            return Command(name, poses[name])
        if name == hover and start == poses.get(grasp):
            return Command(name, poses[name])
    return Command(name, poses[name], transit=True)


def validate_commands(model, start, commands, gripper_limits):
    """Validate all commanded PWM paths in order, using FK only for safety."""
    low, high = gripper_limits
    if type(start[-1]) is not int or not low <= start[-1] <= high:
        raise ValueError(f'S{GRIPPER_MOTOR} must have a valid enabled pulse.')
    for command in commands:
        if isinstance(command.pwm, tuple):
            if command.transit:
                check_transit(model, start[:-1], command.pwm, command.label)
            else:
                try:
                    model.validate_path(start[:-1], command.pwm)
                except ValueError as exc:
                    raise ValueError(f'{command.label}: {exc}') from exc
        elif not low <= command.pwm <= high:
            raise ValueError(f'{command.label}: S{GRIPPER_MOTOR} PWM is outside the controller limits.')
        start = command.resulting_pose(start)
    return start
