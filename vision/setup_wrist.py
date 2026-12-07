"""Preview and align the wrist camera without an overhead camera."""

import argparse
from dataclasses import replace
import math
from pathlib import Path

import cv2

from config import vision_config as cfg
from config.motion_config import GRASP_Z_MM, HANDLE_TOP_MM
from vision.rim_depth import RimDepthCheck
from vision.viewer import FrameSource, display_scale, draw_pickup_alignment, draw_text, show
from vision.wrist import WristCalibration
from vision.wrist_profile import PROFILE_PATH, WristProfile, load_wrist_color, load_wrist_profile, save_wrist_profile


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, help="OpenCV wrist camera index (saved index by default)")
    parser.add_argument("--pickup-pixel", type=int, nargs=2, metavar=("U", "V"),
                        help="previous pickup pixel in native camera coordinates")
    parser.add_argument("--handle-radius-px", type=float, help="previous orange top radius at hover")
    parser.add_argument("--calibration", type=Path, help="wrist lens calibration .npz for visual Z checks")
    parser.add_argument("--camera-above-tcp-mm", type=float,
                        help=f"lens height minus grip point height (saved value or "
                             f"{cfg.WRIST_CAMERA_ABOVE_TCP_MM:g} mm by default)")
    parser.add_argument("--target-z-mm", type=float, help="desired jaw grip height above the table")
    parser.add_argument("--taught-grasp", action="store_true", help="compare against the saved rim size at grasp")
    parser.add_argument("--piece-top-mm", type=float, default=HANDLE_TOP_MM, help="cylinder top height above the table")
    args = parser.parse_args()
    if args.handle_radius_px is not None and not (
        math.isfinite(args.handle_radius_px) and args.handle_radius_px >= cfg.PICKUP_MIN_RADIUS_PX
    ):
        parser.error("--handle-radius-px must be at least {} pixels".format(cfg.PICKUP_MIN_RADIUS_PX))

    try:
        profile = load_wrist_profile()
    except (OSError, ValueError) as exc:
        print(f"Could not load wrist profile: {exc}", flush=True)
        profile = None
    camera = args.camera
    if camera is None:
        camera = profile.camera if profile is not None else cfg.WRIST_CAMERA_INDEX
    try:
        color = load_wrist_color(camera)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    saved = profile if profile is not None and profile.camera == camera else None
    offset = args.camera_above_tcp_mm
    if offset is None:
        offset = saved.camera_above_tcp_mm if saved is not None else cfg.WRIST_CAMERA_ABOVE_TCP_MM
    if not math.isfinite(offset):
        parser.error("--camera-above-tcp-mm must be finite")
    depth_check = None
    if args.calibration is not None or args.target_z_mm is not None or args.taught_grasp:
        target_z = GRASP_Z_MM if args.target_z_mm is None else args.target_z_mm
        if args.calibration is None or not all(math.isfinite(value) and value >= 0
                                               for value in (target_z, args.piece_top_mm)):
            parser.error("Z checks require --calibration and nonnegative target Z and piece top heights")
        if args.taught_grasp and args.target_z_mm is not None:
            parser.error("Use either --taught-grasp or --target-z-mm.")
        taught_radius = None
        if args.taught_grasp:
            if saved is None or saved.grasp_radius_px is None:
                parser.error("Teach the verified grip position with G before using --taught-grasp.")
            taught_radius = saved.grasp_radius_px
        try:
            calibration = WristCalibration.load(args.calibration)
            depth_check = RimDepthCheck(calibration, offset, args.piece_top_mm, target_z, taught_radius, color=color)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            parser.error(f"Could not set up wrist Z check: {exc}")

    pickup_pixel = tuple(args.pickup_pixel) if args.pickup_pixel is not None else None
    radius_px = args.handle_radius_px
    if saved is not None:
        if pickup_pixel is None:
            pickup_pixel = saved.pickup
        if radius_px is None:
            radius_px = saved.radius

    window = "Wrist camera setup"
    requested_size = saved.frame_size if saved is not None else None
    if depth_check is not None:
        requested_size = depth_check.calibration.frame_size
    source = FrameSource(camera, frame_size=requested_size, wrist=True)
    scale = 1.0
    depth_status = "z: check height | g: save verified grasp rim" if depth_check is not None else ""

    def select_pickup(event, x, y, flags, param):
        nonlocal pickup_pixel, radius_px
        if event == cv2.EVENT_LBUTTONDOWN:
            pickup_pixel = (int(x / scale), int(y / scale))
            print("Pickup point set. Use --pickup-pixel {} {}".format(*pickup_pixel), flush=True)
        elif event == cv2.EVENT_RBUTTONDOWN and pickup_pixel is not None:
            measured = math.dist(pickup_pixel, (x / scale, y / scale))
            if measured >= cfg.PICKUP_MIN_RADIUS_PX:
                radius_px = measured
                print("Handle radius {:.1f} px. Press S to save.".format(radius_px), flush=True)

    try:
        cv2.namedWindow(window)
        cv2.setMouseCallback(window, select_pickup)
        print("At hover with centered jaws: left-click the orange top center, right-click its rim, then press S.")
        while True:
            frame = source.read()
            height, width = frame.shape[:2]
            frame_size = (width, height)
            if saved is not None and frame_size != saved.frame_size:
                print("Wrist resolution changed. Set the pickup point and rim again.", flush=True)
                pickup_pixel = tuple(args.pickup_pixel) if args.pickup_pixel is not None else None
                radius_px = args.handle_radius_px
                saved = None
            aim = pickup_pixel if pickup_pixel is not None else (width // 2, height // 2)
            if not (0 <= aim[0] < width and 0 <= aim[1] < height):
                raise SystemExit("Pickup pixel is outside the {}x{} camera frame".format(width, height))
            if radius_px is not None and radius_px > min(width, height) / 2:
                raise SystemExit("Handle radius is too large for the wrist frame.")

            scale = display_scale(frame)
            label = "Left click center | Right click rim"
            if radius_px is not None:
                label = "Pickup ({}, {}) | Radius {:.1f} px".format(*aim, radius_px)
            image = frame.copy()
            min_pixels = saved.coarse_min_pixels if saved is not None else cfg.PICKUP_COARSE_MIN_PIXELS
            draw_pickup_alignment(image, aim, grasp_z_mm=None, radius_px=radius_px, wrist_color=color,
                                  min_pixels=min_pixels)
            draw_text(image, ["", "{}x{} | {} | s: save | q: quit".format(width, height, label), depth_status])
            show(window, image, scale)
            key = cv2.waitKey(30) & 0xFF
            if key == ord("z") and depth_check is not None:
                try:
                    measured_z, delta_mm = depth_check.correction(frame, radius_px)
                    depth_status = f"Estimated Z {measured_z:.1f} mm | correction {delta_mm:+.1f} mm"
                except ValueError as exc:
                    depth_status = str(exc)
                print(depth_status, flush=True)
            if key == ord("g") and depth_check is not None:
                if (profile is None or profile.settings != (camera, pickup_pixel, radius_px)
                        or profile.frame_size != frame_size):
                    depth_status = "Save wrist settings with S before teaching the grasp rim."
                else:
                    try:
                        grasp_radius = depth_check.measure_radius(frame, radius_px)
                        current = replace(profile, grasp_radius_px=grasp_radius)
                        save_wrist_profile(current)
                    except (OSError, ValueError) as exc:
                        depth_status = str(exc)
                    else:
                        profile = current
                        depth_check = replace(depth_check, taught_radius_px=grasp_radius)
                        depth_status = f"Saved grasp rim {grasp_radius:.1f} px. Press Z to compare."
                print(depth_status, flush=True)
            if key == ord("s"):
                if pickup_pixel is None:
                    print("Click the center to set the pickup point first.", flush=True)
                    continue
                step = profile.step_mm if profile is not None else 0.5
                current = WristProfile(camera, pickup_pixel, radius_px, frame_size, step,
                                       camera_above_tcp_mm=offset)
                if profile is not None:
                    if current.settings == profile.settings and frame_size == profile.frame_size:
                        current = replace(profile, camera_above_tcp_mm=offset)
                    else:
                        current = replace(current, coarse_min_pixels=profile.coarse_min_pixels)
                        if (current.settings[:2] == profile.settings[:2] and frame_size == profile.frame_size
                                and profile.alignment is not None and profile.alignment.pickup_centroid is not None):
                            current = replace(current, alignment=profile.alignment, grasp_radius_px=profile.grasp_radius_px,
                                              lower_alignment=profile.lower_alignment)
                try:
                    save_wrist_profile(current)
                except (OSError, ValueError) as exc:
                    print(f"Could not save wrist camera settings: {exc}", flush=True)
                else:
                    profile = current
                    print(f"Saved wrist camera settings to {PROFILE_PATH}.", flush=True)
                    if current.alignment is None:
                        print("Teach three hover positions in Robot Arm Control to save alignment.", flush=True)
            if key in (ord("q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                return
    finally:
        source.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
