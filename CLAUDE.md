# CLAUDE.md

Context for working in this repository. Read it before changing anything.

## Project

CMPUT 312 (Intro to Robotics, University of Alberta) final project: "Vision-Guided Robotic
Manipulation with Adaptive Calibration and Visual Servoing". A low-cost 6-DOF arm picks and places
objects using camera feedback. The showcase is a full autonomous tic-tac-toe game against a human.
Team: Vlad, Ruslan, Robert. Time is short: a working demo comes first, polish second.

## Hardware

`esp32/servo_config.py` is the source of truth. The README is partly outdated (it still describes
MG996 servos everywhere and a C++ firmware, neither of which is current).

- diymore ROT3U aluminium arm. Base and shoulder are MS24 servos. Elbow, wrist pitch, wrist roll
  and gripper are MG996R. Motor IDs 1 to 6 are on PCA9685 channels 0, 2, 4, 6, 8, 10.
- ESP32-S3 mini running MicroPython (`esp32/serial_bridge.py`), PCA9685 over I2C (SDA GPIO8,
  SCL GPIO9), separate servo power supply.
- A fixed overhead camera on a tripod looking down at the board (eye-to-hand), plus a USB camera
  on the wrist (eye-in-hand) for final alignment over a handle and for wrist height.
  `WRIST_CAMERA_INDEX` is 1 for now, the real lab index is still to be confirmed.
- Board: printed 3x3 grid at about 96.7 percent, so 58 mm cells (`CELL_MM`) and 48 mm board tag
  squares, ArUco DICT_4X4_50 tags 0 to 3 at the corners. `config/board_layout.json` was made
  with 58 mm cells, and loading a layout warns if its cell size differs. Tag 4 is on
  top of the wrist to track the gripper. Optional tag 5 (`WRIST_TAG_ID`, 20 mm `WRIST_TAG_MM`)
  lies flat near the work area for the wrist camera.
- Pieces: a red X and a blue O, 3D printed. Each has an ORANGE cylinder handle sticking up, and the
  gripper grabs that cylinder. On the X the cylinder is at the centre. On the O the cylinder sits
  on an orange bar across the ring's hole, so the O has an orientation.
- Measured: cylinder top 20 mm above the table, cylinder bottom 8 mm (top of the X body and the O
  bar), cylinder diameter 13 mm, O bar width 14 mm, X body 8 mm thick, wrist tag black square 18 mm,
  camera lens 466.7 mm above the table. Links, axis to axis: base height 116 (table to shoulder
  axis), upper arm 104, forearm 100, shoulder offset 0, TOOL_MM 166 (S4 pitch axis to grip point).
- Measured grasp (jaws at 2000 on an X): the pads press the lower part of the cylinder, contact
  centre about 12 mm above the table, fingertips on the X top at about 8 mm. So the grip point is
  12 mm up (grasp at GRASP_Z_MM 13), GRIP_POINT_TO_FINGERTIP_MM 4, TAG_TO_EFFECTOR_MM 159.
- Joint references (`REFERENCE_PWM`), from a straight-up pose: base 1400 aims at the board centre
  (+x), shoulder horizontal at 430 (its calibration's 180 degree point, 1400 measured vertical),
  elbow straight at 1500, wrist in line with the forearm at 1500, roll zero 2031.
- Calibrated pulses (us):
  - Gripper (motor 6), increasing pulse closes: wide open 1200, release and approach 1800,
    touching the 13 mm cylinder 1950, firm grip 2000, fully closed empty 2100. These calibration
    pulses are stored in `config/gripper_calibration.json`. Firmware limits are 1200 to 2100,
    the calibrated range (robert's 400 to 2600 test limits were not merged).
  - Wrist roll (motor 5): at most 1500, so the kinematic roll range is about -131 to -45.5
    degrees. Straight-down poses keep the current roll.
  - Park: base 2400, shoulder 900, elbow 2000, wrist pitch 2200, wrist roll 1500, gripper 1800.
- Board centre is 139 mm from the base axis (rows at 81, 139, 197). Typed "1 1" is (139, 0) and
  "0 0" is (197, 58). The planner tilts as needed and raises the release when the piece hangs
  tilted. With the board this close, 130 mm above cell (2, 1) is out of reach (teach approach
  120 mm) and the calibration poses stop at rows 1.8 (fit) and 1.65 (check) to keep S4 inside
  its calibration. The planner notes below were made with the 150 mm centre.
- First real run (pick 1 1): the tip landed about 180 mm out instead of 140 and scraped the board.
  The corrected references explain the sideways part only. A later `--hover-only` run with a
  40 mm offset was still too low (the arm had to be held up) and the gripper visibly tilted.
  With an 80 mm offset the real grip point stopped at 38 to 39 mm in a `--hover-only` run, so the
  old model overestimated the grip point height. The 100 mm `DESCENT_SAFETY_OFFSET_MM` from
  those runs remains in place pending physical validation of the new geometry and joint angles.
- Planner state with the merged code (offline dry run, no correction saved): with the 100 mm
  offset only the middle row plans, (1,1) with a -66 degree pitch and the grasp at 116.5 mm.
  The far and near rows fail with "No reachable descent ... up to 25 degrees of tilt". At 40 mm
  and at 0 the middle-column cells plan, but S4 goes up to about 180 us past its last measured
  calibration point (2420) and the near row also takes S3 past 2400 and comes within 90 mm of
  the base axis.
- Taught points (8: `data/teach_points/`) against the model: 92.6 mm RMS with the old 113 mm
  tool, 45.6 mm with the merged geometry (mostly the grip point too high, +28.5 mm on average,
  and 34 mm sideways). The base is about 11 degrees off (azimuth error +9 to +15 degrees at
  every point, fitted S1 offset -11.0 +- 1.2). The model pitch is about 21 degrees off the tag
  tilt. With the merged geometry the park grip point is at (2, 225, 21) mm.
- Known hardware issues: the PCA9685 OE pin was floating, SDA/SCL idled at 2.3 V instead of 3.3 V,
  and the board had acid flux on it. Random servo motion or `OSError ENODEV` means suspect hardware
  before software, and say so.

## Code map

- `robot/client.py`: non-blocking serial client for the ESP32 bridge. Call `poll()` regularly.
  It decodes every frame on a line (the bridge sometimes glues two together), and `Arm` checks a
  move that ends on the wrong pulses against a fresh pose before aborting.
- `vision/cameras.py`: the overhead camera opens only with CAP_FIREWIRE. The search skips 2 s of
  dark warm-up frames, then keeps the index (0 to 3) showing the most board tags, index 0 when none
  shows any. The wrist camera opens with CAP_V4L2. Captures are released at exit. Only one
  program can hold the FireWire camera. `python -m vision.cameras [--wrist N]` shows the image.
- The viewers (`vision/viewer.py` live, `--setup`, `--image`, and `vision.cameras`) always show
  the image with 0 to 4 tags, list the visible tags, warn about missing ones and keep the last
  good grid. Only goto_point, teach_points and calibrate_kinematics need all four tags, and only
  before they move the arm.
- `scripts/goto_point.py`: go to a typed cell or point, or a clicked board point, by a staged
  path, then correct with the overhead camera (half the error per step, height weighted 0.3,
  stop under 5 mm or after 6 corrections). The wrist roll is never commanded (S5 is sent with its
  current pulse as start and target). A click is the point on the paper (z = 0) with the target
  height added above it. Only the newest click made while "Target:" waits is used, and every
  click prints its cell and arm point and is drawn on the image. The grip point is the averaged
  tag 4 centre plus a fixed arm-frame offset fitted from `data/teach_points/`: (-14.1, -19.7,
  -162.7) mm, 7.3 mm held out (the tag tilt is too biased to use). `--train` writes
  `config/goto_correction.json` (command minus target per cell at 60 and 90 mm), `--simulate`
  runs offline. Logic in `robot/goto.py` and `robot/goto_session.py`, settings in
  `config/goto_config.py`, converged moves logged in `data/goto_points/`.
- `robot/kinematics.py`: FK/IK for joints S1 to S5 using calibrated joints, plus the table
  clearance path check. Arm frame: x forward, y left, z up, mm. Pitch -90 means pointing down.
- `robot/joint_calibration.py`, `config/joint_calibration.json`: PWM to angle curves.
- `config/geometry_config.py`: link lengths, reference PWM, joint directions.
- `config/vision_config.py`: camera, tag and board settings. Several values are PLACEHOLDERs,
  including `BOARD_CENTER_ARM_MM`, `TAG_TO_EFFECTOR_MM`, `GRIPPER_TAG_MM`.
- `gui/robot_control.py` (run with `python -m gui.robot_control`): joint sliders, Cartesian IK, park.
- `tools/servo-calibration/calibration_gui.py`: records joint angle calibration points.
- `robot/gripper.py`: gripper calibration (release, touching, firm, plus wide open and fully
  closed for reference) saved in `config/gripper_calibration.json`.
- `robot/arm.py`: blocking `Arm` wrapper around the client for scripts: enable, `move_joints`,
  `move_to`, `grip`, `release`, `park`.
- `robot/pick_place.py`: plans a whole pick-and-place before moving. Vertical descents from a hover
  point, pitch as close to -90 as reachable. Every other move is a staged transit: straight up to
  `TRAVEL_Z_MM` (150, lower if it does not fit), across around the base axis, straight down, in
  10 mm Cartesian steps with IK at each, because one joint-space move dips in the middle. The
  gripper tilts gradually toward a pitch that keeps every joint inside its measured calibration.
  Every waypoint prints the planned upper arm and forearm angles from horizontal and the gripper
  angle from vertical (`level_text`), to check with a phone level. `plan_park_return` brings the
  arm back to the park pulses the same way before the firmware park. A start above
  `TRAVEL_Z_MM` that cannot travel at its own height (the arm straight up, grip point 388 mm) is
  lowered first (`lower_start`): straight down when reachable, otherwise one checked joint move
  to the highest reachable travel height above the board centre.
- `scripts/pick_place_demo.py`: runs one pick-and-place with per-step confirmation (`--dry-run`
  offline, `--hover-only` visits the hover points and never descends).
- `config/motion_config.py`: all pick-and-place and gripper tunables.
- `scripts/teach_points.py`: the first calibration step. The person jogs the grip point with keys
  (`robot/jog.py`: 10/5/1 mm steps in x, y, z and pitch, each checked by IK, the table check
  and a joint-jump limit, space holds) in a camera window, and teaches a cell by typing it and
  the ruler height when the grip point is over its centre dot. Points are saved to
  `data/teach_points/`. The maths is in `robot/teach_fit.py`: S1 to S4 offsets and shoulder
  sag (optionally elbow sag and a board shift) fitted so FK of the pulses lands on the true
  points, with held-out errors, and the camera effector offset in the tag's axes. Both are
  offered for saving: `config/kinematic_correction.json` and `config/effector_calibration.json`.
  `--fit-only DATAFILE` re-fits offline. `Arm.start_move` and `Arm.move_finished` let it keep
  reading keys during a move. The two saved runs were taught with a 60 mm layout and a 150 mm
  centre. `load_teach_run` converts such runs on loading (true points from today's cells and
  placement, camera rebuilt for 58 mm cells, tag poses solved again). The files stay raw.
- `scripts/calibrate_kinematics.py`: camera calibration of the kinematics from the wrist tag.
  `--list-poses` plans offline, `--fit-only DATAFILE` re-fits saved data, the live run moves the
  arm after one confirmation. Poses are 100 to 130 mm high, reached by staged transits. It holds
  and asks when a pose measures much lower than predicted or the grip point below 50 mm.
  Settings in `config/calibration_config.py`. The maths is in `robot/kinematic_fit.py` (tag
  position and tilt prediction, Levenberg-Marquardt fit of S1 to S4 offsets, upper arm and
  forearm lengths, shoulder and elbow sag and a board shift, with priors), the poses in
  `robot/calibration_poses.py`. The tag tilt (from the same solvePnP, `gripper_tag_pose`) gives
  the gripper pitch directly. Sag is modelled in `robot/kinematics.py` as a shoulder and elbow
  droop proportional to the horizontal reach from the joint to the wrist.
  Raw data goes to `data/kinematic_calibration/`. The fit is saved to
  `config/kinematic_correction.json` (`robot/kinematic_correction.py`), which `ArmKinematics`
  applies when given it: the demo, `Arm.connect` and the Cartesian GUI pass it,
  `offline_kinematics()` and the tests do not unless asked. The correction stores the board
  centre it was fitted with, and the demo warns until `BOARD_CENTER_ARM_MM` matches it.
- Known limits of the tag fit: the measured 159 mm tag-to-TCP distance and 166 mm tool put the tag
  7 mm toward the TCP from S4 if all three points lie on the tool axis. Verify the tag's signed
  offset and any lateral offset physically. Wrist-angle errors move the tag little and can shift
  the grip point substantially. The calibration poses
  are high, so elbow sag looks like an elbow offset there and is barely determined. In
  simulation with offsets, link errors and sag the fit leaves about 3 to 4 mm at the cells.
  Re-run the calibration with lower poses once the first correction is trusted, check with
  `--hover-only`, and close the rest with the closed-loop correction.
- `vision/`: `markers.py` (ArUco), `board.py` (homography, cells, board_to_arm), `camera.py`
  (camera model, height-aware projection, effector from the wrist tag), `tracker.py` (live
  tracking), `viewer.py` (setup and tracking windows, with an optional wrist window),
  `pickup.py` (orange handle centres).
- Wrist camera (teammate implementation): `vision/wrist.py` (wrist camera pose and height from a
  board tag or tag 5), `vision/calibrate_wrist.py` (checkerboard intrinsics),
  `vision/setup_wrist.py` (preview, click to record the pickup pixel), `gui/wrist_servo.py`
  (Wrist alignment panel in the robot GUI: teach three jogs, then Align XY). The tracker's
  `effector(height_mm=h)` intersects the tag ray at the wrist camera's height, and `effector()`
  without it gives the smoothed tag-pose estimate.
- Effector from the wrist tag: an offset in the tag's own axes turned by the tag's full
  solvePnP rotation (`EffectorCalibration`, default TAG_TO_EFFECTOR_MM along the gripper), so a
  tilted gripper no longer puts the cross 50 mm off. The 18 mm tag's tilt is noisy (about 1 to
  2 degrees per frame, 3 to 6 mm at the effector, and sometimes the mirrored tilt), so the
  solution beyond `MAX_GRIPPER_TILT_DEG` is rejected and the tracker averages a few frames.
  A heading-only mode hangs the effector straight below the tag. teach_points fits both and
  picks the one with the smaller held-out error.

## Priorities

1. Gripper calibration (open, touching the cylinder, firm grip) plus `grip()`/`release()`.
2. Open-loop pick-and-place with IK and synchronized moves.
3. Board-to-arm calibration: fit a 2D rotation plus translation from wrist tag measurements.
4. Piece detection: orange handle in HSV, height-corrected board position, X vs O by colour,
   central moments to tell the elongated O blob from the round X blob.
5. Closed-loop correction (50% of the error per step, stop under 5 mm or after 5 iterations),
   then optionally uncalibrated visual servoing with a Broyden-updated image Jacobian.
6. Game: board state from the camera, detect the human's move after about 1 s of stillness,
   minimax with alpha-beta, one main entry point.

## How to work

- NEVER run anything that moves the arm without asking first. A person must support the arm and
  clear its path. Prefer code the team runs themselves. Offline tests and simulations are fine.
- Work on a git branch with small commits. Extend working modules rather than rewriting them.
- Never add Co-Authored-By, "Generated with Claude Code" or any other Claude attribution to
  commits or pull requests.
- Keep the existing tests passing and add tests for new pure logic (detection maths, calibration
  fit, minimax). Run tests with: `python -B -m unittest discover -s tests -v`
- Every tunable number goes in `config/` with a comment, never inside the logic.

## Lab machine setup

- Linux. The ESP32 is on `/dev/ttyACM0`. Older scripts and the GUI still default to COM10, so
  pass `--port /dev/ttyACM0` or pick the port in the GUI.
- System Python has no pip (PEP 668). Activate the venv first: `source .venv/bin/activate`. It was
  made with `--system-site-packages` and has mpremote and pyserial. It is git-ignored.
- Upload firmware with `python scripts/upload_esp32.py --port /dev/ttyACM0`.
- OpenCV is 4.6 and must not be upgraded. `tests/test_vision.py` falls back to
  `cv2.aruco.drawMarker` when `generateImageMarker` (4.7+) is missing.

## Code style (required)

- As readable as possible. Full if statements and loops, no compact one-liners.
- No throwaway unpacking like `_, _ = ...`. Write explicit maths, for example
  `math.sqrt(dx**2 + dy**2)` instead of `math.hypot`.
- Comments say specifically what the line does and why, briefly. No terse shorthand.
- No decorative comment banners made of dashes or equals signs. Write
  `# Step 2: find the handle centroid` instead.
- Never use semicolons or em/en dashes in comments. Use periods, commas or new sentences.
