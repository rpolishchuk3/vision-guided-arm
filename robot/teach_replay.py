"""Storage and validation for taught PWM poses on the 3×3 board."""

from dataclasses import dataclass
from itertools import permutations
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
TRANSIT = 'Safe Transit'
OBSERVATION = 'Observation Pose'
FEEDING = 'Feeding Point'
FEED_POSES = ('Feeding Hover', 'Feeding Grasp')
CELLS = tuple((row, col) for row in range(3) for col in range(3))
DEFAULT_ROUTE = ((1, 1), (1, 2))
CELL_POSES = {cell: tuple(f'Cell {cell} {kind}' for kind in ('Hover', 'Grasp')) for cell in CELLS}
BOARD_POSE_NAMES = tuple(name for names in CELL_POSES.values() for name in names) + (TRANSIT,)
FEEDING_POSE_NAMES = (*BOARD_POSE_NAMES, *FEED_POSES)
POSE_NAMES = (*FEEDING_POSE_NAMES, OBSERVATION)
LEGACY_POSE_NAMES = {
    **dict(zip(('Cell A Hover', 'Cell A Grasp'), CELL_POSES[DEFAULT_ROUTE[0]])),
    **dict(zip(('Cell B Hover', 'Cell B Grasp'), CELL_POSES[DEFAULT_ROUTE[1]])),
    TRANSIT: TRANSIT,
}


def load_poses(path=POSE_PATH):
    try:
        original = path.read_bytes()
    except FileNotFoundError:
        return {}
    data = json.loads(original)
    if not isinstance(data, dict) or not isinstance(data.get('poses'), dict):
        raise ValueError('Invalid Teach & Replay pose file.')
    version = data.get('version')
    if type(version) is not int or version not in (1, 2, 3, 4):
        raise ValueError('Unsupported Teach & Replay pose version.')
    if version == 4:
        return checked_poses(data['poses'], POSE_NAMES)
    if version == 1:
        old = checked_poses(data['poses'], LEGACY_POSE_NAMES)
        migrated = {LEGACY_POSE_NAMES[name]: pwm for name, pwm in old.items()}
    elif version == 2:
        migrated = checked_poses(data['poses'], BOARD_POSE_NAMES)
    else:
        migrated = checked_poses(data['poses'], FEEDING_POSE_NAMES)
    backup_legacy_poses(path, original, version)
    if path.read_bytes() != original:
        raise ValueError('Teach & Replay poses changed during migration. Reload them before teaching.')
    save_poses(migrated, path)
    return migrated


def checked_poses(values, allowed_names):
    poses = {}
    low, high = PWM_LIMITS_US
    for name, pwm in values.items():
        if (name not in allowed_names or not isinstance(pwm, (list, tuple)) or len(pwm) != len(JOINTS)
                or any(type(pulse) is not int or not low <= pulse <= high for pulse in pwm)):
            raise ValueError(f'Invalid taught PWM for {name}.')
        poses[name] = tuple(pwm)
    return poses


def backup_legacy_poses(path, original, version):
    backup = path.with_name(path.name + f'.v{version}.bak')
    # Publish the backup only after it is complete, and never replace an existing backup.
    with NamedTemporaryFile(dir=path.parent) as staged:
        staged.write(original)
        staged.flush()
        try:
            backup.hardlink_to(staged.name)
        except FileExistsError:
            if backup.read_bytes() != original:
                raise ValueError(f'The legacy pose file differs from its existing backup {backup}.')


def save_poses(poses, path=POSE_PATH):
    poses = checked_poses(poses, POSE_NAMES)
    path.parent.mkdir(parents=True, exist_ok=True)
    staged = None
    try:
        with NamedTemporaryFile(mode='w', encoding='utf-8', dir=path.parent, delete=False) as file:
            staged = Path(file.name)
            json.dump({'version': 4, 'poses': poses}, file, indent=2)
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


def taught_cells(poses):
    return tuple(cell for cell in CELLS if all(name in poses for name in CELL_POSES[cell]))


def check_route(poses, source, destination):
    if source not in CELLS or destination not in CELLS:
        raise ValueError('Select two cells on the 3×3 board.')
    if source == destination:
        raise ValueError('Pick from and Place to must be different cells.')
    require_poses(poses, (*CELL_POSES[source], *CELL_POSES[destination], TRANSIT))


def require_poses(poses, required):
    missing = [name for name in required if name not in poses]
    if missing:
        raise ValueError('Teach these poses first: ' + ', '.join(missing))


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
    check_route(poses, source, destination)
    return route_commands(poses, CELL_POSES[source], CELL_POSES[destination], gripper)


def check_feeding_route(poses, destination):
    if destination not in CELLS:
        raise ValueError('Select a destination on the 3×3 board.')
    require_poses(poses, (*FEED_POSES, *CELL_POSES[destination], TRANSIT))


def feeding_commands(poses, destination, gripper):
    check_feeding_route(poses, destination)
    return route_commands(poses, FEED_POSES, CELL_POSES[destination], gripper)


def observation_commands(poses, start):
    require_poses(poses, (OBSERVATION, TRANSIT))
    observe = Command(OBSERVATION, poses[OBSERVATION], transit=True, settle_s=cfg.ARM_SETTLE_S)
    if start == poses[OBSERVATION] or start == poses[TRANSIT]:
        return (observe,)
    return Command(TRANSIT, poses[TRANSIT], transit=True), observe


def game_commands(poses, destination, gripper):
    route = feeding_commands(poses, destination, gripper)
    return (*route, *observation_commands(poses, poses[TRANSIT]))


def route_commands(poses, source, destination, gripper):
    source_hover, source_grasp = source
    dest_hover, dest_grasp = destination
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
    for hover, grasp in (*CELL_POSES.values(), FEED_POSES):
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


def validate_taught_routes(model, poses, gripper, gripper_limits):
    """Report the model check for each directed route from the taught Safe Transit pose."""
    cells = taught_cells(poses)
    if len(cells) < 2 or TRANSIT not in poses:
        raise ValueError('Teach Safe Transit and at least two complete cells first.')
    return validate_routes(model, poses, gripper, gripper_limits, permutations(cells, 2), transfer_commands)


def validate_feeding_routes(model, poses, gripper, gripper_limits):
    require_poses(poses, (*FEED_POSES, TRANSIT))
    routes = ((FEEDING, cell) for cell in CELLS)
    return validate_routes(model, poses, gripper, gripper_limits, routes,
                           lambda poses, _source, dest, gripper: feeding_commands(poses, dest, gripper))


def validate_game_routes(model, poses, gripper, gripper_limits):
    require_poses(poses, POSE_NAMES)
    start = (*poses[OBSERVATION], gripper.release_us)
    return validate_routes(model, poses, gripper, gripper_limits, ((OBSERVATION, cell) for cell in CELLS),
                           lambda poses, _source, dest, gripper: game_commands(poses, dest, gripper), start=start)


def validate_routes(model, poses, gripper, gripper_limits, routes, commands, *, start=None):
    if start is None:
        start = (*poses[TRANSIT], gripper.release_us)
    results = {}
    for route in routes:
        try:
            validate_commands(model, start, commands(poses, *route, gripper), gripper_limits)
        except ValueError as exc:
            results[route] = str(exc)
        else:
            results[route] = None
    return results
