"""Camera window for the board: one-time setup, and live tracking with the effector cross.

    python vision/viewer.py --setup           click the 4 outer grid corners once
    python vision/viewer.py                   live tracking, finds the FireWire camera that sees the board
    python vision/viewer.py --camera 1        only FireWire index 1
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
from vision import board as board_geometry
from vision import cameras
from vision.camera import load_effector_calibration, point_below
from vision.markers import BOARD_TAG_IDS, board_tags_only, create_detector, detect_tags
from vision.pickup import orange_centers
from vision.tracker import BoardTracker
from vision.wrist import WristCalibration, WristTracker


# Large images are shrunk to this size for display only
DISPLAY_MAX_PX = 1000

# Drawing colours (OpenCV uses blue, green, red)
GREEN = (0, 255, 0)
RED = (0, 0, 255)
YELLOW = (0, 255, 255)
CYAN = (255, 255, 0)
PURPLE = (255, 0, 255)


class FrameSource:
    """Frames from a camera, or the same still image again and again. role "overhead" opens the
    FireWire overhead camera (camera_index None searches for the one that sees the board), role
    "wrist" opens the USB wrist camera with V4L2. See vision/cameras.py."""

    def __init__(self, camera_index, image_path=None, frame_size=None, role="overhead"):
        self.capture = None
        self.image = None
        self.description = "The overhead camera"
        if role == "wrist":
            self.description = "The wrist camera"

        if image_path is not None:
            self.image = cv2.imread(image_path)
            if self.image is None:
                raise SystemExit("Could not read image " + image_path)
            return

        try:
            if role == "overhead":
                self.capture, index, resolution = cameras.open_overhead(camera_index)
            elif role == "wrist":
                self.capture = cameras.open_wrist(camera_index)
            else:
                raise SystemExit("Unknown camera role " + str(role))
        except cameras.CameraError as exc:
            raise SystemExit(str(exc)) from exc
        if frame_size is not None:
            self.capture.set(cv2.CAP_PROP_FRAME_WIDTH, frame_size[0])
            self.capture.set(cv2.CAP_PROP_FRAME_HEIGHT, frame_size[1])

    def read(self):
        if self.image is not None:
            return self.image.copy()

        try:
            return cameras.read_frame(self.capture, self.description)
        except cameras.CameraError as exc:
            raise SystemExit(str(exc)) from exc

    def close(self):
        cameras.release(self.capture)
        self.capture = None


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


def draw_effector(image, tracker, *, use_wrist=False, height_mm=None):
    """Purple cross on the middle of the effector, and a status line about it."""

    if tracker.gripper_tag is None:
        return "Gripper tag not seen"

    if use_wrist and height_mm is None:
        return "Effector pose unavailable - wrist Z missing"

    effector = tracker.effector(height_mm=height_mm)
    if effector is None:
        return "Overhead XY unavailable"

    u = int(round(effector.pixel[0]))
    v = int(round(effector.pixel[1]))
    cv2.drawMarker(image, (u, v), PURPLE, cv2.MARKER_CROSS, 30, 3)

    arm_x, arm_y = board_geometry.board_to_arm(effector.board_x, effector.board_y)
    position = "board ({:.0f}, {:.0f}) mm, arm ({:.0f}, {:.0f}) mm, {:.0f} mm above paper".format(
        effector.board_x, effector.board_y, arm_x, arm_y, effector.height_mm)

    cell = board_geometry.cell_at_board(effector.board_x, effector.board_y)
    if cell is None:
        return "Effector outside the grid: " + position
    return "Effector over cell {},{}: {}".format(cell[0], cell[1], position)


def draw_text(image, lines):
    for index in range(len(lines)):
        cv2.putText(image, lines[index], (15, 35 + 32 * index), cv2.FONT_HERSHEY_SIMPLEX, 0.7, YELLOW, 2)


def tag_status(tags):
    """(visible board tag ids, missing board tag ids) for the tags found in a frame."""

    visible = []
    missing = []
    for tag_id in BOARD_TAG_IDS:
        if tag_id in tags:
            visible.append(tag_id)
        else:
            missing.append(tag_id)
    return visible, missing


def tag_status_lines(tags):
    """Text naming every visible tag, and a warning naming the missing board tags."""

    names = []
    for tag_id in sorted(tags):
        names.append(str(tag_id))
    if names:
        lines = ["Tags visible: " + " ".join(names)]
    else:
        lines = ["Tags visible: none"]
    visible, missing = tag_status(tags)
    if missing:
        missing_names = []
        for tag_id in missing:
            missing_names.append(str(tag_id))
        lines.append("WARNING: board tag(s) {} not visible".format(" ".join(missing_names)))
    return lines


def overlay_board(image, tags, tracker):
    """Draw the visible tags, the tag status at the bottom (the warning in red) and, when the
    tracker has a board fit, the grid. The tracker keeps its last good fit while tags are hidden,
    so the grid stays. Returns the tracker's status line for the text at the top."""

    draw_tags(image, tags)
    if tracker is not None and tracker.homography is not None:
        draw_grid(image, tracker.homography)
    lines = tag_status_lines(tags)
    bottom = image.shape[0] - 15
    for index in range(len(lines)):
        colour = GREEN
        if lines[index].startswith("WARNING"):
            colour = RED
        position = (15, bottom - 32 * (len(lines) - 1 - index))
        cv2.putText(image, lines[index], position, cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2)
    if tracker is None:
        return ["No board layout yet: run python -m vision.viewer --setup"]
    return [tracker.status]


def load_layout_or_none():
    """The saved board tag layout, or None (with a message) when --setup has not been run."""

    try:
        return board_geometry.load_layout()
    except FileNotFoundError as exc:
        print(str(exc))
        return None


def run_setup(source):
    """Click the 4 outer grid corners in any order; the tag positions on the sheet are then saved."""

    window = "Board setup"
    detector = create_detector()
    clicks = []
    state = {"scale": 1.0}

    def on_mouse(event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN or len(clicks) >= 4:
            return

        # Convert from the shrunk display back to full image pixels
        click = (x / state["scale"], y / state["scale"])
        clicks.append(click)
        print("Corner {} clicked at pixel ({:.0f}, {:.0f})".format(len(clicks), click[0], click[1]))

    # The grid of the previously saved layout, if there is one, is drawn as a guide
    previous = load_layout_or_none()
    tracker = None
    if previous is not None:
        tracker = BoardTracker(previous)

    cv2.namedWindow(window)
    cv2.setMouseCallback(window, on_mouse)

    print("Move the arm out of the camera view so all 4 board tags are visible.")
    print("Click the 4 outer corners of the 3x3 grid, in any order.")
    print("Keys (in the camera window): s = save, r = redo, q = quit")

    while True:
        frame = source.read()
        state["scale"] = display_scale(frame)
        tags = detect_tags(detector, frame)
        board_tags = board_tags_only(tags)
        if tracker is not None:
            tracker.update(frame)

        image = frame.copy()
        overlay_board(image, tags, tracker)
        for click in clicks:
            cv2.circle(image, (int(click[0]), int(click[1])), 6, RED, -1)

        visible = sorted(board_tags.keys())
        lines = []
        if tracker is not None and tracker.homography is not None:
            lines.append("Grid: previously saved layout")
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

            # Each printed tag is 50 mm, so a wrong click shows up as a wrong size
            if not board_geometry.check_tag_sizes(layout):
                print("Not saved. Press r and click the corners again, exactly on the line crossings.")
                continue

            board_geometry.save_layout(layout)
            return


def draw_pickup_alignment(frame, pickup_pixel, grasp_z_mm):
    targets = orange_centers(frame)
    aim = tuple(round(value) for value in pickup_pixel)
    cv2.drawMarker(frame, aim, PURPLE, cv2.MARKER_CROSS, 30, 2)
    status = "Orange pickup center unavailable"
    if targets:
        u, v = min(targets, key=lambda p: math.dist(p, pickup_pixel))
        center = (round(u), round(v))
        cv2.circle(frame, center, 8, GREEN, 2)
        cv2.line(frame, aim, center, GREEN, 2)
        status = "Orange minus pickup: du {:+.1f}, dv {:+.1f} px".format(u - aim[0], v - aim[1])
    lines = [status]
    if grasp_z_mm is not None:
        lines.append("Configured grasp Z: {:.1f} mm above board".format(grasp_z_mm))
    draw_text(frame, lines)


def run_tracking(source, wrist_source=None, wrist_tracker=None, *, pickup_pixel=None,
                 grasp_z_mm=None, piece_top_mm=None):
    """Track the board live. Click a point on the paper to print its board and arm position."""

    window = "Board tracking"
    effector_calibration = load_effector_calibration()
    if effector_calibration is None:
        print("Effector: TAG_TO_EFFECTOR_MM from the wrist tag (run scripts/teach_points.py to fit it).")
    else:
        print("Effector: fitted position from config/{}.".format(cfg.EFFECTOR_CALIBRATION_FILE))
    tracker = BoardTracker(load_layout_or_none(), effector_calibration)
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
            target = min(state["targets"], key=lambda p: math.dist(p, (u, v)))
            if math.dist(target, (u, v)) * state["scale"] <= 12:
                camera = tracker.camera()
                if camera is not None and piece_top_mm < abs(camera.position[2, 0]):
                    board_x, board_y = point_below(camera, *target, piece_top_mm)
                    arm_x, arm_y = board_geometry.board_to_arm(board_x, board_y)
                    print("Pickup arm X/Y ({:.1f}, {:.1f}) mm, grasp Z {:.1f} mm above board".format(
                        arm_x, arm_y, grasp_z_mm))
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
                draw_pickup_alignment(wrist_frame, pickup_pixel, grasp_z_mm)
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
        status_lines = overlay_board(image, tags, tracker)
        effector_line = draw_effector(image, tracker, use_wrist=wrist_tracker is not None, height_mm=height_mm)
        click_help = "Click: board position | q: quit"
        if pickup_pixel is not None:
            state["targets"] = orange_centers(frame)
            for u, v in state["targets"]:
                cv2.circle(image, (round(u), round(v)), 8, GREEN, 2)
            click_help = "Click orange center: pickup XY | q: quit"
        draw_text(image, status_lines + [effector_line, click_help])

        show(window, image, state["scale"])
        if cv2.waitKey(30) & 0xFF == ord("q"):
            return


def main():
    parser = argparse.ArgumentParser(description="Board and effector tracking with optional wrist-camera height")
    parser.add_argument("--setup", action="store_true", help="click the grid corners and save the tag layout")
    parser.add_argument("--camera", type=int, default=cfg.CAMERA_INDEX,
                        help="FireWire index of the overhead camera (default: search for the one that sees the board)")
    parser.add_argument("--image", help="use a still image instead of the camera")
    parser.add_argument("--wrist-camera", type=int, default=cfg.WRIST_CAMERA_INDEX,
                        help="OpenCV index for the wrist camera")
    parser.add_argument("--wrist-calibration", type=Path, help="enable dual-camera tracking with this .npz file")
    parser.add_argument("--wrist-offset-mm", type=float, help="camera centre minus TCP height with jaws pointing down")
    parser.add_argument("--pickup-pixel", type=int, nargs=2, metavar=("U", "V"),
                        help="enable orange tracking with this wrist pickup point at hover")
    parser.add_argument("--grasp-z-mm", type=float, help="configured jaw contact height above the board")
    parser.add_argument("--piece-top-mm", type=float, help="orange cylinder top height above the board")
    args = parser.parse_args()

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
    elif args.grasp_z_mm is not None or args.piece_top_mm is not None:
        parser.error("pickup heights require --pickup-pixel")
    if args.pickup_pixel is not None or args.wrist_calibration is not None:
        if args.image is not None or args.setup:
            parser.error("dual-camera tracking requires two live cameras and an existing board layout")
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

    source = FrameSource(args.camera, args.image)
    wrist_source = None
    try:
        if args.setup:
            run_setup(source)
        else:
            if wrist_tracker is not None:
                wrist_source = FrameSource(args.wrist_camera, frame_size=wrist_tracker.calibration.frame_size,
                                           role="wrist")
            elif args.pickup_pixel is not None:
                wrist_source = FrameSource(args.wrist_camera, role="wrist")
            run_tracking(source, wrist_source, wrist_tracker, pickup_pixel=args.pickup_pixel,
                         grasp_z_mm=args.grasp_z_mm, piece_top_mm=args.piece_top_mm)
    except ValueError as error:
        if wrist_source is None:
            raise
        raise SystemExit(str(error)) from error
    finally:
        if wrist_source is not None:
            wrist_source.close()
        source.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
