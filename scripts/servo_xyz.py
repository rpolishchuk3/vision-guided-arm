"""Measure overhead grip XYZ or run one local XYZ visual-servo move."""

import argparse
import logging
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import cv2

from config import vision_config, xyz_servo_config
from robot.arm import Arm, ArmError
from robot.kinematic_correction import saved_correction_or_none
from robot.xyz_servo import XYZServo, require_workspace
from vision.viewer import FrameSource
from vision.wrist import WristCalibration
from vision.xyz_tracking import OverheadXYZ


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--measure', action='store_true', help='show the camera measurement without opening a serial port')
    mode.add_argument('--target', type=float, nargs=3, metavar=('X', 'Y', 'Z'), help='arm-frame target in mm')
    mode.add_argument('--cell', type=int, nargs=2, metavar=('ROW', 'COL'), help='zero-based board cell, with --z')
    parser.add_argument('--z', type=float, help='arm-frame target height for --cell')
    parser.add_argument('--camera', type=int, default=vision_config.CAMERA_INDEX)
    parser.add_argument('--calibration', type=Path, required=True, help='overhead lens calibration .npz')
    parser.add_argument('--debug', action='store_true', help='show per-frame diagnostics throughout a move')
    parser.add_argument('--port', default='/dev/ttyACM0')
    parser.add_argument('--no-wrist-compensation', action='store_true', help='hold S4 and S5 at their starting PWM')
    args = parser.parse_args(argv)
    if args.measure or args.debug:
        logging.basicConfig(level=logging.DEBUG, format='%(message)s')
    target = args.target
    if args.cell is not None:
        from vision.board import cell_center_arm

        if args.z is None or not all(0 <= n < vision_config.GRID_CELLS for n in args.cell):
            parser.error('--cell takes a valid row and column and requires --z')
        target = (*cell_center_arm(*args.cell), args.z)
    elif args.z is not None:
        parser.error('--z is used with --cell')
    compensate = xyz_servo_config.COMPENSATE_WRIST and not args.no_wrist_compensation
    source = arm = None
    try:
        lens = WristCalibration.load(args.calibration)
        source = FrameSource(args.camera, frame_size=lens.frame_size)
        tracker = OverheadXYZ(source, lens, compensate=compensate)
        xyz = tracker.measure()
        print(f'Overhead grip XYZ [mm] {xyz}')
        if args.measure:
            return 0
        require_workspace(target)
        require_workspace(xyz)
        print(f'Target XYZ [mm] {target}. The run starts with three small joint probes.')
        print('Use an already enabled, stationary arm with verified clearance. Ctrl+C holds the arm.')
        if input('Type MOVE to start: ').strip() != 'MOVE':
            return 1
        arm = Arm()
        arm.connect(args.port, saved_correction_or_none())
        xyz = XYZServo(arm, tracker.measure, compensate=compensate).run(target)
        print(f'Finished within tolerance at XYZ [mm] {xyz}')
        return 0
    except (ArmError, OSError, ValueError, cv2.error, EOFError, KeyError, SystemExit) as exc:
        print(f'XYZ stopped. {exc}', file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print('XYZ interrupted.', file=sys.stderr)
        return 130
    finally:
        if arm is not None:
            arm.disconnect()
        if source is not None:
            source.close()


if __name__ == '__main__':
    sys.exit(main())
