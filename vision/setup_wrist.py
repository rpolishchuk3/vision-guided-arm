"""Preview and align the wrist camera without an overhead camera."""

import argparse

import cv2

from config import vision_config as cfg
from vision.viewer import FrameSource, display_scale, draw_pickup_alignment, draw_text, show


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=cfg.WRIST_CAMERA_INDEX, help="V4L2 index of the USB wrist camera")
    parser.add_argument("--pickup-pixel", type=int, nargs=2, metavar=("U", "V"),
                        help="previous pickup pixel in native camera coordinates")
    args = parser.parse_args()

    window = "Wrist camera setup"
    source = FrameSource(args.camera, role="wrist")
    pickup_pixel = args.pickup_pixel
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
            draw_pickup_alignment(frame, aim, grasp_z_mm=None)
            label = "Click to set pickup point" if pickup_pixel is None else "Pickup point ({}, {})".format(*aim)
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
