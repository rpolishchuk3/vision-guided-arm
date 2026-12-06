"""Preview and align the wrist camera without an overhead camera."""

import argparse
import math

import cv2

from config import vision_config as cfg
from vision.viewer import FrameSource, display_scale, draw_pickup_alignment, draw_text, show


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=cfg.WRIST_CAMERA_INDEX, help="OpenCV wrist camera index")
    parser.add_argument("--pickup-pixel", type=int, nargs=2, metavar=("U", "V"),
                        help="previous pickup pixel in native camera coordinates")
    parser.add_argument("--handle-radius-px", type=float, help="previous orange top radius at hover")
    args = parser.parse_args()
    if args.handle_radius_px is not None and not (
        math.isfinite(args.handle_radius_px) and args.handle_radius_px >= cfg.PICKUP_MIN_RADIUS_PX
    ):
        parser.error("--handle-radius-px must be at least {} pixels".format(cfg.PICKUP_MIN_RADIUS_PX))

    window = "Wrist camera setup"
    source = FrameSource(args.camera)
    pickup_pixel = args.pickup_pixel
    radius_px = args.handle_radius_px
    scale = 1.0

    def select_pickup(event, x, y, flags, param):
        nonlocal pickup_pixel, radius_px
        if event == cv2.EVENT_LBUTTONDOWN:
            pickup_pixel = (int(x / scale), int(y / scale))
            print("Pickup point set. Use --pickup-pixel {} {}".format(*pickup_pixel), flush=True)
        elif event == cv2.EVENT_RBUTTONDOWN and pickup_pixel is not None:
            measured = math.dist(pickup_pixel, (x / scale, y / scale))
            if measured >= cfg.PICKUP_MIN_RADIUS_PX:
                radius_px = measured
                print("Handle radius set. Enter {:.1f} in Handle radius (px).".format(radius_px), flush=True)

    try:
        cv2.namedWindow(window)
        cv2.setMouseCallback(window, select_pickup)
        print("At hover with centered jaws: left-click the orange top center, then right-click its rim.")
        while True:
            frame = source.read()
            height, width = frame.shape[:2]
            aim = pickup_pixel if pickup_pixel is not None else (width // 2, height // 2)
            if not (0 <= aim[0] < width and 0 <= aim[1] < height):
                raise SystemExit("Pickup pixel is outside the {}x{} camera frame".format(width, height))
            if radius_px is not None and radius_px > min(width, height) / 2:
                raise SystemExit("Handle radius is too large for the wrist frame.")

            scale = display_scale(frame)
            draw_pickup_alignment(frame, aim, grasp_z_mm=None, radius_px=radius_px)
            label = "Left click center | Right click rim"
            if radius_px is not None:
                label = "Pickup ({}, {}) | Radius {:.1f} px".format(*aim, radius_px)
            draw_text(frame, ["", "{}x{} | {} | q: quit".format(width, height, label)])
            show(window, frame, scale)
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                return
    finally:
        source.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
