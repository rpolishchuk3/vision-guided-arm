"""Preview and align the wrist camera without an overhead camera."""

import argparse
import math

import cv2

from config import vision_config as cfg
from vision.pickup import orange_centers
from vision.viewer import FrameSource, GREEN, PURPLE, display_scale, draw_text, show


def draw_pickup_alignment(frame, pickup_pixel):
    targets = orange_centers(frame)
    cv2.drawMarker(frame, pickup_pixel, PURPLE, cv2.MARKER_CROSS, 30, 2)
    if len(targets) == 1:
        u, v = targets[0]
        point = (round(u), round(v))
        cv2.circle(frame, point, 8, GREEN, 2)
        cv2.line(frame, pickup_pixel, point, GREEN, 2)
        return "Pickup error: {:.1f} px".format(math.dist((u, v), pickup_pixel))
    return "{} orange targets detected. Keep exactly one in view.".format(len(targets))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=cfg.WRIST_CAMERA_INDEX, help="OpenCV wrist camera index")
    parser.add_argument("--pickup-pixel", type=int, nargs=2, metavar=("U", "V"),
                        help="previous pickup pixel in native camera coordinates")
    args = parser.parse_args()

    window = "Wrist camera setup"
    source = FrameSource(args.camera, None)
    pickup_pixel = None if args.pickup_pixel is None else tuple(args.pickup_pixel)
    scale = 1.0

    def select_pickup(event, x, y, flags, param):
        nonlocal pickup_pixel
        if event == cv2.EVENT_LBUTTONDOWN:
            pickup_pixel = (int(x / scale), int(y / scale))
            print("Pickup point set. Use --pickup-pixel {} {}".format(*pickup_pixel), flush=True)

    try:
        cv2.namedWindow(window)
        cv2.setMouseCallback(window, select_pickup)
        print("At pickup hover with the jaws centered over the cylinder, click its orange center.")
        while True:
            frame = source.read()
            height, width = frame.shape[:2]
            aim = pickup_pixel if pickup_pixel is not None else (width // 2, height // 2)
            if not (0 <= aim[0] < width and 0 <= aim[1] < height):
                raise SystemExit("Pickup pixel is outside the {}x{} camera frame".format(width, height))

            scale = display_scale(frame)
            status = draw_pickup_alignment(frame, aim)
            label = "Click to set pickup point" if pickup_pixel is None else "Pickup point ({}, {})".format(*aim)
            draw_text(frame, [status, "{}x{} | {} | q: quit".format(width, height, label)])
            show(window, frame, scale)
            key = cv2.waitKey(30) & 0xFF
            if key in (ord("q"), 27) or cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                return
    finally:
        source.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
