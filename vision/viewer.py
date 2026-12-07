"""Camera window for the board: one-time setup, and live tracking with the effector cross.

    python vision/viewer.py --setup           click the 4 outer grid corners once
    python vision/viewer.py                   live tracking from CAMERA_INDEX
    python vision/viewer.py --camera 1        another camera
    python vision/viewer.py --image photo.jpg test on a still image
    python -m vision.viewer --wrist-calibration wrist_camera.npz --wrist-offset-mm 45

Keys are read by the camera window, not the terminal.
"""

import argparse
import math
from pathlib import Path
import sys

import cv2
import numpy as np

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import vision_config as cfg
from config.motion_config import HANDLE_TOP_MM
from vision import board as board_geometry
from vision.camera import point_below, undistort_overhead_frame
from vision.markers import BOARD_TAG_IDS, board_tags_only, create_detector, detect_tags
from vision.pickup import Piece, colored_pieces, largest_orange_component, orange_centers, wrist_xy_mask
from vision.tracker import BoardTracker
from vision.wrist import WristCalibration, WristTracker
from vision.wrist_profile import load_wrist_color


# Large images are shrunk to this size for display only
DISPLAY_MAX_PX = 1000

# Drawing colours (OpenCV uses blue, green, red)
GREEN = (0, 255, 0)
RED = (0, 0, 255)
YELLOW = (0, 255, 255)
CYAN = (255, 255, 0)
PURPLE = (255, 0, 255)


class FrameSource:
    """Frames from a camera, or the same still image again and again."""

    def __init__(self, camera_index, image_path=None, frame_size=None):
        self.capture = None
        self.image = None

        if image_path is not None:
            self.image = cv2.imread(image_path)
            if self.image is None:
                raise SystemExit("Could not read image " + image_path)
        else:
            self.capture = cv2.VideoCapture(camera_index)
            if not self.capture.isOpened():
                self.capture.release()
                raise SystemExit("Could not open camera {}".format(camera_index))
            if frame_size is not None:
                self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, frame_size[0])
                self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, frame_size[1])

    def read(self):
        if self.image is not None:
            return self.image.copy()

        ok, frame = self.capture.read()
        if not ok:
            raise SystemExit("Camera stopped sending frames")
        return frame

    def close(self):
        if self.capture is not None:
            self.capture.release()


def display_scale(frame):
    # Shrink big images (phone photos) so they fit on screen
    largest = max(frame.shape[0], frame.shape[1])
    if largest <= DISPLAY_MAX_PX:
        return 1.0
    return DISPLAY_MAX_PX / largest


def show(window, image, scale):
    if scale != 1.0:
        image = cv2.resize(image, None, fx=scale, fy=scale)
    cv2.imshow(window, image)


def draw_tags(image, tags):
    for tag_id in tags:
        corners = tags[tag_id].astype(np.int32)
        cv2.polylines(image, [corners], True, GREEN, 2)

        # Label at the tag's first corner
        cv2.putText(image, "id " + str(tag_id), (int(corners[0][0]), int(corners[0][1]) - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, GREEN, 2)


def draw_grid(image, homography):
    """Draw the board grid and cell centres where the homography says they are."""

    # 4 vertical and 4 horizontal grid lines
    for index in range(cfg.GRID_CELLS + 1):
        offset = index * cfg.CELL_MM

        start = board_geometry.board_to_pixel(homography, offset, 0.0)
        end = board_geometry.board_to_pixel(homography, offset, board_geometry.GRID_MM)
        cv2.line(image, (int(start[0]), int(start[1])), (int(end[0]), int(end[1])), CYAN, 2)

        start = board_geometry.board_to_pixel(homography, 0.0, offset)
        end = board_geometry.board_to_pixel(homography, board_geometry.GRID_MM, offset)
        cv2.line(image, (int(start[0]), int(start[1])), (int(end[0]), int(end[1])), CYAN, 2)

    # Cell centres labelled row,col
    for row in range(cfg.GRID_CELLS):
        for col in range(cfg.GRID_CELLS):
            x, y = board_geometry.cell_center_board(row, col)
            u, v = board_geometry.board_to_pixel(homography, x, y)
            cv2.circle(image, (int(u), int(v)), 6, RED, -1)
            cv2.putText(image, "{},{}".format(row, col), (int(u) + 8, int(v) - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, RED, 2)


def draw_effector(image, tracker, *, use_wrist=False, height_mm=None, use_tag_pose=False):
    """Purple cross on the middle of the effector, and a status line about it."""

    if tracker.gripper_tag is None:
        return "Gripper tag not seen"

    if use_wrist and height_mm is None:
        return "Effector pose unavailable - wrist Z missing"

    try:
        effector = tracker.effector(height_mm=height_mm, use_tag_pose=use_tag_pose)
    except (ValueError, cv2.error) as exc:
        return str(exc)
    if effector is None:
        return "Overhead XY unavailable"

    u = int(round(effector.pixel[0]))
    v = int(round(effector.pixel[1]))
    cv2.drawMarker(image, (u, v), PURPLE, cv2.MARKER_CROSS, 30, 3)

    arm_x, arm_y = board_geometry.board_to_arm(effector.board_x, effector.board_y)
    position = "board ({:.0f}, {:.0f}) mm, arm ({:.0f}, {:.0f}) mm, {:.0f} mm above paper".format(
        effector.board_x, effector.board_y, arm_x, arm_y, effector.height_mm)
    if effector.tilt_deg is not None:
        position += ", tilt {:.1f} deg".format(effector.tilt_deg)

    cell = board_geometry.cell_at_board(effector.board_x, effector.board_y)
    if cell is None:
        return "Effector outside the grid: " + position
    return "Effector over cell {},{}: {}".format(cell[0], cell[1], position)


def draw_text(image, lines):
    for index in range(len(lines)):
        cv2.putText(image, lines[index], (15, 35 + 32 * index), cv2.FONT_HERSHEY_SIMPLEX, 0.7, YELLOW, 2)


def run_setup(source, calibration=None):
    """Click the 4 outer grid corners in any order; the tag positions on the sheet are then saved."""

    window = "Board setup"
    detector = create_detector(
        corner_refinement_window=cfg.OVERHEAD_CORNER_REFINEMENT_PX if calibration is not None else None)
    clicks = []
    state = {"scale": 1.0}

    def on_mouse(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN or len(clicks) >= 4:
            return

        # Convert from the shrunk display back to full image pixels
        click = (x / state["scale"], y / state["scale"])
        clicks.append(click)
        print("Corner {} clicked at pixel ({:.0f}, {:.0f})".format(len(clicks), click[0], click[1]))

    cv2.namedWindow(window)
    cv2.setMouseCallback(window, on_mouse)

    print("Move the arm out of the camera view so all 4 board tags are visible.")
    print("Click the 4 outer corners of the 3x3 grid, in any order.")
    print("Keys (in the camera window): s = save, r = redo, q = quit")

    while True:
        frame = source.read()
        if calibration is not None:
            frame = undistort_overhead_frame(frame, calibration)
        state["scale"] = display_scale(frame)
        board_tags = board_tags_only(detect_tags(detector, frame))

        image = frame.copy()
        draw_tags(image, board_tags)
        for click in clicks:
            cv2.circle(image, (int(click[0]), int(click[1])), 6, RED, -1)

        visible = sorted(board_tags.keys())
        lines = ["Board tags visible: {}".format(visible)]
        if len(clicks) < 4:
            lines.append("Click the outer grid corners: {} of 4".format(len(clicks)))
        else:
            lines.append("Press s to save, r to redo")
        draw_text(image, lines)

        show(window, image, state["scale"])
        key = cv2.waitKey(30) & 0xFF

        if key == ord("q"):
            print("Quit without saving")
            return

        if key == ord("r"):
            clicks.clear()
            print("Clicks cleared")

        if key == ord("s"):
            if len(clicks) < 4:
                print("Click all 4 corners first")
                continue
            if len(visible) < len(BOARD_TAG_IDS):
                print("All 4 board tags must be visible to save; visible now:", visible)
                continue

            corners = board_geometry.assign_clicks_to_tags(clicks, board_tags)
            if corners is None:
                print("Two clicks are next to the same tag. Press r and click each outer corner once.")
                continue

            layout = board_geometry.compute_layout(board_tags, corners)

            # A wrong click can give the printed tags the wrong size in the layout.
            if not board_geometry.check_tag_sizes(layout):
                print("Not saved. Press r and click the corners again, exactly on the line crossings.")
                continue

            board_geometry.save_layout(layout)
            return


def draw_pickup_alignment(frame, pickup_pixel, grasp_z_mm, radius_px=None, *, overlay_text=True, targets=None,
                          target_color=GREEN, wrist_color=None, min_pixels=cfg.PICKUP_COARSE_MIN_PIXELS):
    if targets is None:
        mask = wrist_xy_mask(frame, color=wrist_color)
        component, candidates = largest_orange_component(mask, min_pixels)
        targets = [component.center] if candidates == 1 else []
    aim = None
    if pickup_pixel is not None:
        aim = tuple(round(value) for value in pickup_pixel)
        cv2.drawMarker(frame, aim, PURPLE, cv2.MARKER_CROSS, 30, 2)
        if radius_px is not None:
            cv2.circle(frame, aim, round(radius_px), PURPLE, 1)
    status = "Orange pickup center unavailable"
    if len(targets) == 1:
        u, v = targets[0]
        center = (round(u), round(v))
        cv2.circle(frame, center, 8, target_color, 2)
        if aim is None:
            status = "Orange center ({:.1f}, {:.1f}) px".format(u, v)
        else:
            cv2.line(frame, aim, center, target_color, 2)
            status = "Orange minus pickup: du {:+.1f}, dv {:+.1f} px".format(u - pickup_pixel[0], v - pickup_pixel[1])
    elif len(targets) > 1:
        for u, v in targets:
            cv2.circle(frame, (round(u), round(v)), 8, YELLOW, 2)
        status = "{} orange candidates - keep one target in view".format(len(targets))
    lines = [status]
    if grasp_z_mm is not None:
        lines.append("Configured grasp Z: {:.1f} mm above board".format(grasp_z_mm))
    if overlay_text:
        draw_text(frame, lines)
    return status


def run_tracking(source, wrist_source=None, wrist_tracker=None, *, pickup_pixel=None,
                 grasp_z_mm=None, piece_top_mm=None, identify_pieces=False, use_tag_pose=False, wrist_color=None):
    """Track the board live. Click a point on the paper to print its board and arm position."""

    window = "Board tracking"
    tracker = BoardTracker(board_geometry.load_layout())
    state = {"scale": 1.0, "targets": []}
    wrist_scale = 1.0

    def on_wrist_mouse(event, x, y, flags, param):
        nonlocal pickup_pixel
        if event == cv2.EVENT_LBUTTONDOWN:
            pickup_pixel = (int(x / wrist_scale), int(y / wrist_scale))
            print("Use --pickup-pixel {} {}".format(*pickup_pixel))

    def on_mouse(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if tracker.homography is None:
            print("Board not found yet")
            return

        u = x / state["scale"]
        v = y / state["scale"]
        if state["targets"]:
            target = min(state["targets"], key=lambda piece: math.dist(piece.pixel, (u, v)))
            if math.dist(target.pixel, (u, v)) * state["scale"] <= 12:
                camera = tracker.camera()
                if camera is None or piece_top_mm >= abs(camera.position[2, 0]):
                    print("Pickup X/Y unavailable. Check the board tags and piece top height.")
                    return
                board_x, board_y = point_below(camera, *target.pixel, piece_top_mm)
                arm_x, arm_y = board_geometry.board_to_arm(board_x, board_y)
                text = "{} pickup arm X/Y ({:.1f}, {:.1f}) mm".format(target.kind, arm_x, arm_y)
                if grasp_z_mm is not None:
                    text += ", grasp Z {:.1f} mm above board".format(grasp_z_mm)
                print(text, flush=True)
                return
        board_x, board_y = board_geometry.pixel_to_board(tracker.homography, u, v)
        arm_x, arm_y = board_geometry.board_to_arm(board_x, board_y)
        cell = board_geometry.cell_at_board(board_x, board_y)

        text = "Pixel ({:.0f}, {:.0f}) -> board ({:.1f}, {:.1f}) mm, arm ({:.1f}, {:.1f}) mm".format(
            u, v, board_x, board_y, arm_x, arm_y)
        if cell is None:
            print(text + ", outside the grid")
        else:
            print(text + ", cell {},{}".format(cell[0], cell[1]))

    cv2.namedWindow(window)
    cv2.setMouseCallback(window, on_mouse)
    if pickup_pixel is not None:
        cv2.namedWindow("Wrist camera")
        cv2.setMouseCallback("Wrist camera", on_wrist_mouse)
    print("Click a point on the paper to see its position. Press q to quit.")

    while True:
        frame = source.read()
        height_mm = None
        if wrist_source is not None:
            wrist_frame = wrist_source.read()
            if pickup_pixel is not None:
                if not (0 <= pickup_pixel[0] < wrist_frame.shape[1]
                        and 0 <= pickup_pixel[1] < wrist_frame.shape[0]):
                    raise ValueError("Pickup pixel is outside the wrist camera frame")
                draw_pickup_alignment(wrist_frame, pickup_pixel, grasp_z_mm, wrist_color=wrist_color)
            else:
                wrist_tags, height_mm = wrist_tracker.update(wrist_frame)
                draw_tags(wrist_frame, wrist_tags)
                status = "Wrist Z unavailable - need a valid board tag"
                if height_mm is not None:
                    status = "Wrist Z {:.1f} mm above paper".format(height_mm)
                draw_text(wrist_frame, [status])
            wrist_scale = display_scale(wrist_frame)
            show("Wrist camera", wrist_frame, wrist_scale)
        state["scale"] = display_scale(frame)
        tags = tracker.update(frame)

        image = frame.copy()
        draw_tags(image, tags)
        if tracker.homography is not None:
            draw_grid(image, tracker.homography)
        effector_line = draw_effector(image, tracker, use_wrist=wrist_tracker is not None, height_mm=height_mm,
                                     use_tag_pose=use_tag_pose)
        click_help = "Click: board position | q: quit"
        if identify_pieces:
            state["targets"] = colored_pieces(frame)
            click_help = "Click X or O center: pickup XY | q: quit"
        elif pickup_pixel is not None:
            state["targets"] = [Piece("Orange", center) for center in orange_centers(frame)]
            click_help = "Click orange center: pickup XY | q: quit"
        for piece in state["targets"]:
            u, v = map(round, piece.pixel)
            cv2.circle(image, (u, v), 8, GREEN, 2)
            if identify_pieces:
                cv2.putText(image, piece.kind, (u + 10, v), cv2.FONT_HERSHEY_SIMPLEX, 0.8, GREEN, 2)
        draw_text(image, [tracker.status, effector_line, click_help])

        show(window, image, state["scale"])
        if cv2.waitKey(30) & 0xFF == ord("q"):
            return


def main():
    parser = argparse.ArgumentParser(description="Board and effector tracking with optional wrist-camera height")
    parser.add_argument("--setup", action="store_true", help="click the grid corners and save the tag layout")
    parser.add_argument("--calibration", type=Path, help="overhead lens calibration .npz for --setup")
    parser.add_argument("--camera", type=int, default=cfg.CAMERA_INDEX, help="OpenCV camera index")
    parser.add_argument("--image", help="use a still image instead of the camera")
    parser.add_argument("--pieces", action="store_true", help="label red X and blue O targets in the overhead view")
    parser.add_argument("--tag-pose", action="store_true", help="show the jaw position and tilt from tag 4's corners")
    parser.add_argument("--wrist-camera", type=int, default=cfg.WRIST_CAMERA_INDEX,
                        help="OpenCV index for the wrist camera")
    parser.add_argument("--wrist-calibration", type=Path, help="enable dual-camera tracking with this .npz file")
    parser.add_argument("--wrist-offset-mm", type=float, help="camera centre minus TCP height with jaws pointing down")
    parser.add_argument("--pickup-pixel", type=int, nargs=2, metavar=("U", "V"),
                        help="enable orange tracking with this wrist pickup point at hover")
    parser.add_argument("--grasp-z-mm", type=float, help="configured jaw contact height above the board")
    parser.add_argument("--piece-top-mm", type=float, help="orange cylinder top height above the board")
    args = parser.parse_args()

    overhead_calibration = None
    if args.calibration is not None:
        if not args.setup:
            parser.error("--calibration is used with --setup")
        try:
            overhead_calibration = WristCalibration.load(args.calibration)
        except (OSError, ValueError, KeyError, TypeError) as error:
            parser.error("could not load overhead calibration: {}".format(error))

    if args.tag_pose and (args.setup or args.wrist_calibration is not None):
        parser.error("--tag-pose requires overhead tracking without marker-based wrist Z")

    if args.pickup_pixel is not None:
        if args.wrist_calibration is not None:
            parser.error("choose orange pickup tracking or wrist tag height")
        heights = (args.grasp_z_mm, args.piece_top_mm)
        if any(height is None or not math.isfinite(height) or height < 0 for height in heights):
            parser.error("--pickup-pixel requires nonnegative --grasp-z-mm and --piece-top-mm")
        if args.grasp_z_mm > args.piece_top_mm:
            parser.error("grasp Z must be at or below the top of the orange cylinder")
        if min(args.pickup_pixel) < 0:
            parser.error("pickup pixel coordinates must be nonnegative")
    elif args.grasp_z_mm is not None or (args.piece_top_mm is not None and not args.pieces):
        parser.error("grasp height requires --pickup-pixel; piece top height requires --pickup-pixel or --pieces")
    if args.pieces:
        if args.setup:
            parser.error("--pieces is used after board setup")
        if args.piece_top_mm is None:
            args.piece_top_mm = HANDLE_TOP_MM
        if not math.isfinite(args.piece_top_mm) or args.piece_top_mm < 0:
            parser.error("--piece-top-mm must be finite and nonnegative")
    if args.pickup_pixel is not None or args.wrist_calibration is not None:
        if args.image is not None or args.setup:
            parser.error("dual-camera tracking requires two live cameras and an existing board layout")
        if args.camera == args.wrist_camera:
            parser.error("overhead and wrist camera indices must differ")
    if args.wrist_calibration is None and args.wrist_offset_mm is not None:
        parser.error("--wrist-offset-mm requires --wrist-calibration")
    wrist_tracker = None
    if args.wrist_calibration is not None:
        if args.wrist_offset_mm is None or not math.isfinite(args.wrist_offset_mm):
            parser.error("--wrist-calibration requires a finite --wrist-offset-mm")
        try:
            calibration = WristCalibration.load(args.wrist_calibration)
        except (OSError, ValueError, KeyError, TypeError) as error:
            parser.error("could not load wrist calibration: {}".format(error))
        wrist_tracker = WristTracker(calibration, args.wrist_offset_mm)

    wrist_color = None
    if args.pickup_pixel is not None:
        try:
            wrist_color = load_wrist_color(args.wrist_camera)
        except (OSError, ValueError) as error:
            parser.error(str(error))

    frame_size = overhead_calibration.frame_size if overhead_calibration is not None else None
    source = FrameSource(args.camera, args.image, frame_size=frame_size)
    wrist_source = None
    try:
        if args.setup:
            run_setup(source, overhead_calibration)
        else:
            if wrist_tracker is not None:
                wrist_source = FrameSource(args.wrist_camera, frame_size=wrist_tracker.calibration.frame_size)
            elif args.pickup_pixel is not None:
                wrist_source = FrameSource(args.wrist_camera)
            run_tracking(source, wrist_source, wrist_tracker, pickup_pixel=args.pickup_pixel,
                         grasp_z_mm=args.grasp_z_mm, piece_top_mm=args.piece_top_mm,
                         identify_pieces=args.pieces, use_tag_pose=args.tag_pose, wrist_color=wrist_color)
    except ValueError as error:
        if wrist_source is None and overhead_calibration is None:
            raise
        raise SystemExit(str(error)) from error
    finally:
        if wrist_source is not None:
            wrist_source.close()
        source.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
