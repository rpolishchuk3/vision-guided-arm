# CLAUDE.md

Context for working in this repository. Read it before changing anything.

## Project

CMPUT 312 (Intro to Robotics, University of Alberta) final project: "Vision-Guided Robotic
Manipulation with Adaptive Calibration and Visual Servoing". A low-cost 6-DOF arm picks and places
objects using camera feedback. The showcase is a full autonomous tic-tac-toe game against a human.
Team: Vlad, Ruslan, Robert. Time is short: a working demo comes first, polish second.

## Hardware

`esp32/servo_config.py` is the source of truth. The README is partly outdated (it still describes
a gripper camera, MG996 servos everywhere and a C++ firmware, none of which is current).

- diymore ROT3U aluminium arm. Base and shoulder are MS24 servos. Elbow, wrist pitch, wrist roll
  and gripper are MG996R. Motor IDs 1 to 6 are on PCA9685 channels 0, 2, 4, 6, 8, 10.
- ESP32-S3 mini running MicroPython (`esp32/serial_bridge.py`), PCA9685 over I2C (SDA GPIO8,
  SCL GPIO9), separate servo power supply.
- ONE fixed overhead camera on a tripod looking down at the board (eye-to-hand). There is no
  gripper camera.
- Board: printed 3x3 grid, 60 mm cells, ArUco DICT_4X4_50 tags 0 to 3 at the corners. Tag 4 is on
  top of the wrist to track the gripper.
- Pieces: a red X and a blue O, 3D printed. Each has an ORANGE cylinder handle sticking up, and the
  gripper grabs that cylinder. On the X the cylinder is at the centre. On the O the cylinder sits
  on an orange bar across the ring's hole, so the O has an orientation.
- Measured: cylinder top 20 mm above the table, cylinder bottom 8 mm (top of the X body and the O
  bar), cylinder diameter 13 mm, O bar width 14 mm, X body 8 mm thick, wrist tag black square 18 mm,
  camera lens 466.7 mm above the table, TOOL_MM 105.
- Reach: the board rows are at 80, 140 and 200 mm from the base axis. Straight down (pitch -90)
  only reaches the middle row. The near row needs the elbow folded to its 2600 us limit and up to
  22 degrees of tilt. The far row is near full extension. The planner tilts as needed.
- Known hardware issues: the PCA9685 OE pin was floating, SDA/SCL idled at 2.3 V instead of 3.3 V,
  and the board had acid flux on it. Random servo motion or `OSError ENODEV` means suspect hardware
  before software, and say so.

## Code map

- `robot/client.py`: non-blocking serial client for the ESP32 bridge. Call `poll()` regularly.
- `robot/kinematics.py`: FK/IK for joints S1 to S5 using calibrated joints, plus the table
  clearance path check. Arm frame: x forward, y left, z up, mm. Pitch -90 means pointing down.
- `robot/joint_calibration.py`, `config/joint_calibration.json`: PWM to angle curves.
- `config/geometry_config.py`: link lengths, reference PWM, joint directions.
- `config/vision_config.py`: camera, tag and board settings. Several values are PLACEHOLDERs,
  including `BOARD_CENTER_ARM_MM`, `TAG_TO_EFFECTOR_MM`, `GRIPPER_TAG_MM`.
- `gui/robot_control.py` (run with `python -m gui.robot_control`): joint sliders, Cartesian IK, park.
- `tools/servo-calibration/calibration_gui.py`: records joint angle calibration points.
- `robot/gripper.py`: gripper calibration (open, touching, firm) saved in `config/gripper_calibration.json`.
- `robot/arm.py`: blocking `Arm` wrapper around the client for scripts: enable, `move_joints`,
  `move_to`, `grip`, `release`, `park`.
- `robot/pick_place.py`: plans a whole pick-and-place before moving. Vertical descents from a hover
  point, pitch as close to -90 as reachable, transit height kept over the board.
- `scripts/pick_place_demo.py`: runs one pick-and-place with per-step confirmation (`--dry-run` offline).
- `config/motion_config.py`: all pick-and-place and gripper tunables.
- `vision/`: `markers.py` (ArUco), `board.py` (homography, cells, board_to_arm), `camera.py`
  (camera model, height-aware projection, effector from the wrist tag), `tracker.py` (live
  tracking), `viewer.py` (setup and tracking windows).

## Priorities

1. Gripper calibration (open, touching the cylinder, firm grip) plus `grip()`/`release()`.
2. Open-loop pick-and-place with IK and synchronized moves.
3. Board-to-arm calibration: fit a 2D rotation plus translation from wrist tag measurements.
4. Piece detection: orange handle in HSV, height-corrected board position, X vs O by colour,
   O bar angle from central moments to choose wrist roll.
5. Closed-loop correction (50% of the error per step, stop under 5 mm or after 5 iterations),
   then optionally uncalibrated visual servoing with a Broyden-updated image Jacobian.
6. Game: board state from the camera, detect the human's move after about 1 s of stillness,
   minimax with alpha-beta, one main entry point.

## How to work

- NEVER run anything that moves the arm without asking first. A person must support the arm and
  clear its path. Prefer code the team runs themselves. Offline tests and simulations are fine.
- Work on a git branch with small commits. Extend working modules rather than rewriting them.
- Keep the existing tests passing and add tests for new pure logic (detection maths, calibration
  fit, minimax). Run tests with: `python -B -m unittest discover -s tests -v`
- Every tunable number goes in `config/` with a comment, never inside the logic.
- The lab machine runs Windows. The ESP32 port is usually COM10. Upload firmware with
  `python scripts/upload_esp32.py`.
- `tests/test_vision.py` needs OpenCV 4.7 or newer (it uses `cv2.aruco.generateImageMarker`).

## Code style (required)

- As readable as possible. Full if statements and loops, no compact one-liners.
- No throwaway unpacking like `_, _ = ...`. Write explicit maths, for example
  `math.sqrt(dx**2 + dy**2)` instead of `math.hypot`.
- Comments say specifically what the line does and why, briefly. No terse shorthand.
- No decorative comment banners made of dashes or equals signs. Write
  `# Step 2: find the handle centroid` instead.
- Never use semicolons or em/en dashes in comments. Use periods, commas or new sentences.
