"""Calibrate wrist camera intrinsics from checkerboard photos."""

import argparse
from pathlib import Path

import cv2
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path, help="directory of calibration photos")
    parser.add_argument("output", type=Path, help="output .npz file")
    parser.add_argument("--cols", type=int, required=True, help="inner checkerboard corners across")
    parser.add_argument("--rows", type=int, required=True, help="inner checkerboard corners down")
    args = parser.parse_args()
    if min(args.cols, args.rows) < 3:
        parser.error("checkerboard must have at least 3 inner corners along each edge")
    if args.output.suffix.lower() != ".npz" or not args.images.is_dir():
        parser.error("provide an existing photo directory and an output filename ending in .npz")

    pattern = (args.cols, args.rows)
    # Unit square spacing is sufficient because only the intrinsics are saved.
    grid = np.zeros((args.cols * args.rows, 3), np.float32)
    grid[:, :2] = np.mgrid[:args.cols, :args.rows].T.reshape(-1, 2)
    corners_by_view = []
    frame_size = None
    for path in sorted(args.images.iterdir()):
        if path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".bmp"}:
            continue
        gray = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            parser.error("could not read {}".format(path))
        found, corners = cv2.findChessboardCornersSB(gray, pattern)
        if not found:
            print("Checkerboard not found in {}".format(path.name))
            continue
        size = (gray.shape[1], gray.shape[0])
        if frame_size is not None and size != frame_size:
            parser.error("all accepted photos must have the same resolution")
        frame_size = size
        corners_by_view.append(corners)

    if len(corners_by_view) < 8:
        parser.error("found checkerboards in {} photos, need at least 8".format(len(corners_by_view)))
    error, matrix, distortion, _, _ = cv2.calibrateCamera(
        [grid] * len(corners_by_view), corners_by_view, frame_size, None, None)
    with args.output.open("wb") as output:
        np.savez(output, matrix=matrix, distortion=distortion, frame_size=frame_size)
    print("Saved {} using {} views (RMS reprojection error {:.2f} px)".format(
        args.output, len(corners_by_view), error))


if __name__ == "__main__":
    main()
