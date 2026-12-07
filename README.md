# Vision-Guided Robotic Manipulation with Adaptive Calibration and Visual Servoing

A low-cost 6-DOF robot arm that uses two cameras to find objects, pick them up, and place them accurately, correcting its own positioning errors with visual feedback. The pipeline is task-independent: only the task logic changes between applications. Our showcase application is **tic-tac-toe against a human**.

> CMPUT 312 (Introduction to Robotics) final project, University of Alberta, Fall 2026
> Team: Vlad, Ruslan, Robert
>
> **Status:** in development. Sections marked *(planned)* describe the intended design.

---

## Table of contents

- [Overview](#overview)
- [Hardware](#hardware)
- [Wiring](#wiring)
- [Software architecture](#software-architecture)
- [Repository structure](#repository-structure)
- [Getting started](#getting-started)
- [Usage](#usage)
- [Serial protocol](#serial-protocol)
- [How it works](#how-it-works)
- [Calibration](#calibration)
- [Evaluation](#evaluation)
- [Known challenges](#known-challenges)
- [Roadmap](#roadmap)
- [Safety](#safety)
- [Team](#team)

---

## Overview

The servos provide no measured joint positions. Robot Arm Control estimates the arm pose from commanded PWM and the joint calibration. The two cameras measure the remaining alignment error.

1. The **overhead FireWire camera** tracks the board and identifies the red X and blue O. Tag 4 gives the overhead loop an approximate gripper position for moving toward the chosen piece.
2. The **wrist camera** takes over when it finds one stable orange target and centers the jaws on the cylinder. The operator then commands the descent, grip, and lift.

See the [current control flow](#how-it-works) or follow the [setup and test checklist](docs/two-camera-pickup-test.txt). Autonomous tic-tac-toe is planned.

| | |
|---|---|
| **Open-loop goal** | within 2 cm using inverse kinematics alone |
| **Closed-loop goal** | under 5 mm with visual servoing |
| **Showcase** | full autonomous tic-tac-toe game against a human |

---

## Hardware

| Component | Details |
|---|---|
| Robot arm | diymore ROT3U aluminium 6-DOF arm kit |
| Servos | 6 × MG996 (5 joints + gripper): 9.4–11 kg·cm stall torque, 0.14–0.17 s per 60°, no position feedback |
| Microcontroller | ESP32-S3 mini |
| Servo driver | PCA9685 16-channel 12-bit PWM board (I2C) |
| Servo power | Separate 6 V supply (10 A or more recommended; each MG996 can draw up to 2.5 A when stalled) |
| Overhead camera | FireWire camera on a fixed mount, looking down at the arm and board |
| Gripper camera | Small USB camera mounted on the end effector |
| Computer | Laptop running Python |
| Task objects | Tic-tac-toe board with 4 ArUco markers, X and O pieces |

### Joints

| Channel | Joint | Role |
|---|---|---|
| 0 | Base | Rotates the whole arm left and right |
| 1 | Shoulder | Raises and lowers the arm |
| 2 | Elbow | Extends and retracts the reach |
| 3 | Wrist pitch | Keeps the gripper pointing straight down |
| 4 | Wrist roll | Rotates the gripper to line up with a piece |
| 5 | Gripper | Opens and closes the claw |

> For the current MicroPython arm, check the wiring against [servo_config.py](esp32/servo_config.py).

---

## Wiring

| From | To |
|---|---|
| ESP32 **3V3** | PCA9685 **VCC** (logic power only) |
| ESP32 **GND** | PCA9685 **GND** |
| ESP32 **GPIO 8** | PCA9685 **SDA** |
| ESP32 **GPIO 9** | PCA9685 **SCL** |
| 6 V supply **+** | PCA9685 screw terminal **V+** |
| 6 V supply **−** | PCA9685 screw terminal **GND** |
| Servos | PCA9685 channels 0–5 (brown → GND, red → V+, orange → PWM) |
| ESP32 USB-C | Laptop (upload, serial commands) |

**Never power the servos from the ESP32.** A laptop USB port supplies well under 1 A; servo current spikes will reset the controller or damage the port. All grounds must be shared.

---

## Software architecture

The diagram outlines the planned vision and game pipeline.

```
 Side camera ──┐                                  ┌── Gripper camera
               ▼                                  ▼
          ┌─────────────────── vision.py ───────────────────┐
          │ ArUco homography · piece detection · tip offset │
          └───────────────────────┬─────────────────────────┘
                                  ▼
 game.py (minimax) ◄──────── main.py (pipeline + servo loop)
                                  │
                                  ▼
          ┌──────────────────── arm.py ─────────────────────┐
          │ kinematics · pulse calibration · serial link    │
          └───────────────────────┬─────────────────────────┘
                                  ▼  USB serial: "P p0 p1 p2 p3 p4 p5"
                        ESP32-S3 firmware (C++)
                                  ▼  I2C
                         PCA9685 → 6 × MG996
```

All decision-making runs in Python on the laptop. The ESP32 only receives six pulse widths and applies them, so the firmware rarely needs to change.

---

## Repository structure

| Path | Current responsibility |
|---|---|
| `config/` | Geometry, reference PWM values, and shared measured joint calibration. |
| `esp32/` | MicroPython servo configuration, driver, serial bridge, and optional PWM calibration CLI. |
| `robot/` | Shared desktop serial client, angle conversion, and analytical kinematics. |
| `gui/` | Main robot control GUI and Cartesian control. |
| `tools/servo-calibration/` | Standalone servo calibration GUI and instructions. |
| `tests/` | Kinematics and simulated serial tests. |
| `scripts/` | MicroPython deployment to the ESP32. |

### Planned vision and game pipeline

```
robot-arm/
├── firmware/                  # ESP32-S3 PlatformIO project
│   ├── platformio.ini
│   └── src/main.cpp           # reads pulse commands over USB, drives the PCA9685
│
├── config.py                  # all constants: serial port, servo channels, pulse limits,
│                              # link lengths, camera IDs, HSV ranges, tolerances
├── arm.py                     # serial link, angle-to-pulse calibration, FK/IK, move_to(), grip()
├── vision.py                  # side camera: ArUco, homography, board and pieces
│                              # gripper camera: offset to target for visual servoing
├── game.py                    # tic-tac-toe board state, win check, minimax
├── main.py                    # entry point: modes, pipeline, visual servoing loop
│
├── calibration/               # generated calibration data
│   ├── side_camera.npz
│   ├── tip_camera.npz
│   └── servos.json
│
├── requirements.txt
└── README.md
```

| File | Responsibility |
|---|---|
| `config.py` | Plain Python constants with comments. Change numbers here, not in the logic. |
| `arm.py` | The only module that talks to the ESP32. Exposes `move_to(x, y, z)`, `grip()`, `release()`, `home()`. |
| `vision.py` | Camera capture, lens undistortion, ArUco detection, homography, HSV piece detection, gripper-camera offset. |
| `game.py` | Pure logic, no hardware. Testable on its own. |
| `main.py` | Command-line modes and the full pick-and-place pipeline. |

---

## Getting started

### MicroPython deployment

Run from the repository root with Python 3.10 or newer. The ESP32 needs MicroPython.

```powershell
python -m pip install pyserial mpremote
```

Disconnect both desktop apps and close the serial monitor before deployment. Support the arm and clear its travel because entering the MicroPython REPL can interrupt the running controller. Run **Upload to ESP32** in VS Code with **Ctrl+Shift+B**, or run:

```powershell
python scripts/upload_esp32.py
python scripts/upload_esp32.py --port COM7
```

The default port is COM10. The script copies Python files from `esp32/` into `/robot_arm/` and skips identical files when the board supports SHA-256 hashing. The board's root startup files and other existing files stay in place. The script finishes without starting the bridge.

### Planned PlatformIO setup

#### Requirements

- Python 3.10 or newer
- [VS Code](https://code.visualstudio.com/) with the [PlatformIO IDE](https://platformio.org/install/ide?install=vscode) extension
- The hardware listed above

#### 1. Flash the firmware

1. Open the `firmware/` folder in VS Code with PlatformIO.
2. Connect the ESP32-S3 over USB-C.
3. Click **Upload** (→) in the PlatformIO status bar.
   - If the port is not found: hold **BOOT**, tap **RESET**, release **BOOT**, and upload again.
4. Open the serial monitor (plug icon). You should see `PCA9685 ready`.

#### 2. Set up Python

```bash
git clone <repo-url>
cd robot-arm
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt`:

```
opencv-contrib-python
numpy
pyserial
```

#### 3. Configure

Edit `config.py`:

- `SERIAL_PORT`: for example `/dev/cu.usbmodem1101` on macOS or `COM5` on Windows
- `SIDE_CAMERA_ID`, `TIP_CAMERA_ID`: OpenCV camera indices
- Servo channels and pulse limits for your arm
- Link lengths measured with a ruler (cm)

---

## Usage

### Desktop applications

Run the main app from the repository root:

```powershell
python -m gui.robot_control
```

Robot Arm Control defaults to `/dev/ttyACM0` on Linux. Select a different port in **Serial port** if needed. Click **Connect**, then use the joint sliders in PWM or calibrated degrees. Enable each joint at a pulse close to its physical position. Use the [standalone calibration app](tools/servo-calibration/README.md) to edit measured points. Both apps use `config/joint_calibration.json`. Reconnect the main app after saving new points.

### Park the arm

**Park & Disable PWM** requires the ESP32 to report the same park pulses as the desktop configuration. Enable all six motors using pulses close to their physical positions and wait for the arm to settle. The desktop checks modeled table clearance along the synchronized path. The ESP32 checks that the starting pulses and destination still match before moving, then waits one second at the park pose and disables PWM. Check the physical clearance around the arm and support it where it will rest after PWM is disabled. **Hold / cancel motion** and **Disable all PWM** can interrupt the movement or the wait.

The button is available with a serial bridge that advertises parking support. The MS24 servos may still hold torque after PWM is disabled. Servo power remains connected.

### Cartesian control

The origin is on the table below S1, with +Z up and +X along the straight horizontal arm. The right-hand rule defines +Y. TCP coordinates are in millimeters. Angles use the kinematic reference and are in degrees. Pitch is S2 + S3 + S4 in the plane defined by the base. Roll is S5, positive counterclockwise as viewed from the front of the gripper. The tool length runs from the wrist pitch axis to the grip point between the jaws. The FK result includes the S1–S4 axis points and TCP, including the 10.3 mm sideways offset. S5 roll does not move the TCP in this model.

Cartesian targets and estimates use the experimental row-based Z compensation in `config/geometry_config.py`. It interpolates by arm-frame X and holds the closest measured value beyond the outer rows. Measurements were made in the center column at pitch −75°, roll −88.4°, and S6 at 1564 µs. Set `Z_COMPENSATION_ENABLED = False` to disable it. Repeat Hover and Lower Teach after changing this setting or its table.

1. Connect to load the board's PWM limits. With known, settled commands on S1–S5, the GUI displays the estimated current pose.
2. Enter X, Y, Z and pitch in the individual fields, or paste `{"x":139,"y":-30,"z":60,"pitch":-75,"roll":null}` into **Paste pose (JSON)**. Leave the roll field blank, omit `"roll"`, or use `null` to preserve the current commanded roll when available. Click **Calculate IK** to load the fields and preview a solution. You can also press Enter in the paste field. The solver evaluates valid elbow and base branches and prefers the least joint travel from the current pose.
3. With a bridge that supports synchronized motion, click **Move to Target** to send the validated move. Recalculate after changing the target fields or starting pose. S6 is unaffected. **Hold / cancel motion** and **Disable all PWM** remain available during the move.

The path check uses calibrated angles and the synchronized PWM profile to check a 10 mm table clearance for the modeled link centerlines and TCP. It does not model arm thickness, self-collisions, workpieces, or other obstacles. The path is an interpolation in joint PWM space. The TCP can follow a curved path. Coordinates and angles are estimates derived from commanded pulses.

### Software tests

```powershell
python -B -m unittest discover -s tests -v
```

### Orange pickup alignment

Run the overhead viewer with the FireWire camera's OpenCV index. This labels the red X and blue O from the body colors around each orange pickup feature. Click the center of the piece you want to pick up and use the printed **arm X/Y** to approach at your taught hover height. The viewer assumes the orange top is 20 mm above the board unless you pass `--piece-top-mm`.

```bash
python3 -m vision.viewer --camera 0 --pieces
```

To set up the wrist camera by itself, connect its USB cable to the laptop and run this from the repository root. Try `--camera 0` if the wrist camera is the only camera connected.

```powershell
python -m vision.setup_wrist --camera 1
```

Use standalone wrist setup to measure a radius for the optional Z check. With the jaws physically centered over a cylinder, left-click the center of its orange top, right-click the top rim, and press **S** to save. Robot Arm Control teaches its own XY pickup reference from the live orange centroid.

**Preview wrist** shows the detected centroid, taught pickup reference, pixel correction, orange component area, valid frame count, and maximum deviation from the median. The XY and Z rim statuses are separate. A clipped patch can guide coarse moves of up to 0.5 mm. Teach and final XY require the entire orange patch. A yellow marker indicates a clipped or unstable centroid, and green indicates a stable full patch.

#### Experimental wrist cylinder fitting

With the gripper settled at **S6 1100 µs**, open **Preview wrist** and click **Draw gripper mask**. Click around the first jaw on the frozen camera image. Use **Add polygon** to close it and draw any separate jaw or gripper region. Leave the opening between the jaws outside the mask. **Save mask** stores the polygons for this camera and native resolution in the local `config/wrist_gripper_mask.json` file.

Enable **Experimental fit** and choose **ellipse** or **circle**. The exclusion mask is purple, and the supported rim and its geometric center are green. The status gives the supported arc, median rim residual, and overlap with the orange pixels outside the mask. At Hover Z 60 mm, **circle** starts with a nominal radius of 62.5 px and fits within 57–68 px at the native camera resolution. If multiple centers remain plausible, the status lists each distinct candidate's center, radius, residual, and visible IoU. **Show orange mask** switches the background to the HSV segmentation. Teach and robot motion continue to use the regular detector.

Click **Save raw frames** while the arm is settled to save the recent native PNG frames with the mask, HSV range, and selected model in `output/wrist_ellipse/`. Replay the path printed in Preview. Use `--model circle` to try the circle fit on an older capture.

```bash
python -m vision.wrist_ellipse output/wrist_ellipse/capture-... --model circle
```

Turn on **Show orange mask** to inspect the filtered pixels. **Min orange pixels** controls the minimum component area after cleanup and defaults to 200 at the native camera resolution. Click **Save minimum** to keep the value in the wrist profile. XY uses one qualifying orange component and requires at least three consecutive observations with centers staying within 3 px of their median.

To calibrate for your handle and lighting, click **Sample orange** and click a uniformly colored patch inside the top, away from the rim and glare. Keep the handle still while the preview settles. The preview samples recent frames, saves the resulting HSV range for that camera in `config/wrist_color.json`, and shows the cleaned mask. Teach and wrist alignment use the same range. **Reset orange** restores the default color filter for that camera.

**Servo the arm to the orange center.** Close standalone setup to free the camera, then launch `python -m gui.robot_control`. **Wrist alignment** loads the saved camera index and optional **Z rim radius (px)**.

1. Click **Preview wrist** in Robot Arm Control. At your verified working hover, physically center the open jaws over the handle and click **Teach**. The median centroid from this first reading becomes the pickup reference. Keep the entire orange patch in the frame throughout Teach.
2. Jog in X using **Jog +X** or **Jog −X**, wait for the arm to settle, and click **Teach** again. Then jog in Y using **Jog +Y** or **Jog −Y**, wait, and click **Teach** a third time. **Step (mm)** starts at 0.5 mm. If a jog produces too little movement for teaching, take another jog in the same direction while the orange top stays in view. Leave the piece in place through all three samples.
3. At the taught hover Z and orientation, bring one orange target into the wrist view and click **Align XY**. The controller reuses the taught pickup pixel across the board and rotates the XY mapping with the base. Each correction is limited to **Step (mm)**. Hover allows up to 35 corrections and 60 mm total travel, while Lower allows up to 8 corrections and 15 mm. After the controller reports a move done, the GUI waits 500 ms before sampling. It skips 8 frames before each series and waits for two consecutive series whose centroids agree within 5 px at Hover or 3 px at Lower. At the 6-second timeout, a still-reliable handle allows one fresh 6-second measurement attempt while holding the same pose. The alignment tolerances are 10 px at Hover and 4 px at Lower. Both require a second reading after a 1.5 second pause. **Serial log** shows the settling readings, requested and actual PWM corrections, and the predicted residual for fine moves. **Hold / cancel motion** stops the sequence.

For a fine correction, Align XY compares the nominal move and neighboring servo ticks using the predicted remaining pixel error. It limits travel to the full estimated correction and **Step (mm)**. If no usable PWM step improves the estimate, the GUI reports **XY precision limit reached**.

After the third successful **Teach**, Robot Arm Control saves the pickup centroid, hover pose, alignment mapping, camera settings, step size, and minimum orange pixel count to the local, Git-ignored file `config/wrist_profile.json`. Profiles taught using the rim require one new centroid Teach. Re-teach if the camera mount, resolution, working hover, or arm calibration changes. **Reset** starts a new teaching session. The saved profile is replaced after all three new readings succeed.

Teach also records the visible orange silhouette with the jaws centered. To add it to an existing profile, select **Hover** or **Lower**, return to that Teach pose with the open jaws physically centered on the handle, and click **Capture Teach view**. The GUI checks that the observed centroid agrees with the saved reference within 3 px before saving the silhouette. This capture preserves the other height and the existing XY calibration.

To teach the lower reference, select **Lower** under **XY reference**. At a fixed height where the open jaws clear the handle, physically center the jaws and repeat the three **Teach** readings. This records the pickup pixel and XY mapping at that Z, pitch, and roll.

Once both references are saved, click **Align XY** at hover and wait for alignment to finish. Use Cartesian control to lower to the taught lower Z while holding X, Y, pitch, and roll. Wait for the arm to settle, then click **Align XY** again. The button and wrist preview use the saved reference that matches the current height and orientation. Select **Hover** for overhead approaches.

When **Align XY** or a wrist jog at the taught hover needs to reverse S1, the controller sends small S1-only steps until the wrist camera confirms centroid motion. The same check runs when S1's last direction is unknown. Wait for the Teach jog to finish before recording the next reading. The Teach Jacobian uses motion measured after take-up. Backlash steps count separately from the normal alignment iterations and consume the same total XY travel budget.

### Two-camera approach and handoff

With the arm settled and the S1–S6 pulses known, enter the overhead camera index and click **Inspect Overhead Pose**. Show the board tags and Tag 4 in the same frame. The window compares the tag center ray using FK, tag PnP using the same approximate 150–162 mm axial distance, and the legacy PnP result using 99 mm. The ray uses the compensated closed-gripper FK height to locate the tag, then shifts along the gripper axis for the current S6 pulse. It assumes the tag center lies in the arm plane and adds the 10.3 mm jaw offset once. The inspection uses no wrist Teach and sends no motion commands.

Enter a measured **Tag height above board (mm)**, **Actual gripper pitch (deg)**, or both, then click **Apply overrides** to compare with the calculated result from that same frame. Each result shows Tag 4 center X/Y in the arm frame before applying the offsets.

The **empirical open Hover** row is available with S6 at 1100 µs and the estimated pose within 1 mm or 1° of Z 60 mm, pitch −75°, and roll −88.4°. This row uses pitch −85.3°, a 145 mm axial distance, and a tag height interpolated from the center-column measurements by FK X. It holds the endpoint height outside X 81–197 mm and uses the same height for every Y. The manual overrides are still available for comparison.

At that open Hover, set distinct overhead and wrist camera indices, choose the piece type, and click **Approach XY**. It saves the piece position before moving and uses the empirical Tag 4 ray for up to 15 validated corrections. A partly occluded handle with substantially less visible area is excluded from the overhead drift check.

The wrist camera checks before the first move and after every correction, without Wrist Teach. It requires a stable, fully visible orange component and holds position while confirming a candidate. A single confirmed board piece needs no cell identification from the wrist camera. The overhead view rechecks additional on-board candidates before handoff. When several pieces are confirmed, wrist body color must identify the selected type, and multiple pieces of the same type still block handoff. A confirmed wrist target ends the run at the current Hover. If the overhead estimate reaches 5 mm first, the run reports **Wrist target not acquired**. **Hold / cancel motion** stops the run.

**Pick & Lift** runs a pickup in center cell **1,1**. Save Hover Teach at Z 60 mm and Lower Teach at Z 35 mm using pitch −75°, roll −88.4°, and S6 open at 1100 µs. Select the piece type and start from the settled open Hover pose. The button runs **Approach XY**, aligns at Hover and at Lower, descends to Z 11 mm, closes S6 to 1600 µs, and lifts to Z 60 mm. Lower Align can also finish at its PWM precision limit with a stable residual of 5 px or less. **Hold / cancel motion** cancels the whole run. The final status confirms the commanded gripper pulse and lift height.

**Pick & Lift** and **Approach and align** start wrist alignment when the measured handle center is stable and within `APPROACH_HANDOFF_MAX_ERROR_PX` of Hover Teach. The default is 125 px at the native camera resolution. Reaching the overhead limit before handoff ends the run at Hover.

During overhead approach, Hover Align and Lower Align, the controller checks the handle outline and compares its area with the last clear view at that height. Near the taught pickup pixel, a close match to the saved silhouette uses the same mask centroid as Teach and accommodates the normal overlap from the jaws. Other views require the geometric checks. A recovered rim center is converted into the Teach pixel reference only when a stable rim-to-centroid offset was measured at Teach. Preview uses the same checks and reports unreliable centers without an XY error.

A modest increase in wrist error triggers a stationary recheck. The first confirmed increase allows another correction, the second halves it, and the third stops the run. An improvement over 3 px resets the count. An increase of 15 px or more or loss of a tracked handle stops the run. **Serial log** shows the orange area, center quality, occlusion, error change, and consecutive increase count.

The overhead loop estimates tag 4's position and orientation from its four corners and rotates the tag-to-grip offset to find the jaws. The current estimate is 99 mm from the tag face to the grip point. The overhead height check uses the current FK height until `APPROACH_HOVER_HEIGHT_REFERENCE` is measured again for this model. Check the jaw position and tilt against a stationary pose before a powered test.

```bash
python3 -m vision.viewer --camera 0 --pieces --tag-pose
```

After verifying physical clearance, start at the same hover Z, pitch, and roll used during wrist Teach. The GUI checks tag poses against the expected hover height and wrist direction, with a 25-degree tilt limit. If tag 4 briefly drops out, the arm holds position and checks fresh frames before continuing. If two poses still fit the image and give different jaw positions, or if all estimates disagree with hover, the approach stops. Close the previews before starting the robot GUI's two-camera approach.

1. Under **Wrist alignment**, enter the FireWire camera index and select **X** or **O**. If several pieces of the selected type are visible, enter the target's zero-based **Cell r,c**, such as `1,1` for the center.
2. Start with the gripper slightly to one side so the overhead view can see the selected piece. Click **Approach and align** with only the intended orange target in the pickup area. Each overhead correction holds the taught hover height and orientation. If the piece is already under the gripper, use **Align XY** directly.
3. The overhead camera saves the piece's approximate arm X/Y for the run. It measures the gripper tag after each move and guides the arm toward that saved position, even if the piece passes out of sight. The GUI checks the wrist camera at each settled pose. Handoff requires the arm estimate to be within 15 mm of the saved target and the stable wrist centroid to meet the Hover Teach pixel threshold. Keep only the intended orange handle in the pickup area. **Hold / cancel motion** stops either stage.
4. Once aligned, use the wrist Z check if desired, then use Cartesian Control for descent and S6 to grasp. The approach and handoff complete at hover.

Use this mode for X and O pieces with orange pickup cylinders. The overhead camera uses the board tags for workspace coordinates and marks orange candidates. Click a marked center to print its approximate arm X/Y. The wrist camera reports the difference between the nearest orange center and the pickup crosshair in camera pixels. Grasp Z is a configured height above the board.

```powershell
python -m vision.viewer --camera 0 --wrist-camera 1 --pickup-pixel 0 0 --piece-top-mm 15 --grasp-z-mm 12
```

Replace the example heights with the measured top of the orange cylinder and the height where the jaws should grip. If entering grasp Z in the Cartesian GUI, add the board surface height above the table.

To set the crosshair, manually center the jaws over a piece at the intended hover height, with the same wrist orientation and camera resolution you will use for pickup. Click the cylinder center in the wrist window and save the printed `--pickup-pixel U V` values for the next run. Use the same hover height for alignment. Keep the intended piece nearest the crosshair and tune `PICKUP_HSV_LOW` and `PICKUP_HSV_HIGH` in `config/vision_config.py` if lighting affects detection.

The viewer displays the alignment. Use the Cartesian controls to position the arm and descend after aligning.

### Checking grasp Z from the orange rim

After **Align XY**, the wrist preview can estimate the actual grip height and report the remaining correction to an entered Z. Use the same wrist camera, focus, and resolution as the lens calibration. With the camera looking straight down, measure the vertical distance from the grip point between the jaws to the camera lens center. Use a positive value if the lens is above the grip point.

In Robot Arm Control, set **Lens above grip (mm)** under **Wrist alignment** and click **Save**. The default is 95 mm. The wrist preview uses the saved value for that camera. Changing this offset leaves the XY Teach calibration available.

```bash
python3 -m vision.setup_wrist --calibration wrist_camera.npz --target-z-mm 13
```

Use `--camera-above-tcp-mm` to override the saved offset and `--piece-top-mm` if the orange top is at a different height from the configured 20 mm above the table. While the arm is stopped and the full rim is visible and in focus, press **Z** in the preview. A negative correction means lower the jaws. The preview estimates the correction from the 13 mm physical rim diameter. Verify it against a measured height before relying on it, then use Cartesian Control for any corrective move.

To use a verified grasp as the Z reference, keep the calibrated preview open with `--calibration wrist_camera.npz`. At the physically verified grasp height, with the arm stopped and the orange top visible, press **G** to save its rim radius. On later runs, use `python3 -m vision.setup_wrist --calibration wrist_camera.npz --taught-grasp` and press **Z** to compare the live rim with the taught rim. Keep the same lens calibration, focus, resolution, and wrist orientation. The preview reports the correction in millimeters and leaves the movement to Cartesian Control.

### Optional marker-based wrist Z

The vision viewer combines the **overhead camera's gripper-tag image** with the **wrist camera's height above the board**. It uses the wrist height to correct the overhead X/Y estimate for perspective. The Z display is measured from the paper to the tool center point (TCP). To express it in the arm's table-based frame, add the height of the paper above the table.

1. Mount the overhead camera above the board and keep gripper tag 4 visible from above. Verify `CAMERA_HEIGHT_MM` and `TAG_TO_EFFECTOR_MM` in `config/vision_config.py`. If the printed board layout has changed, run `python -m vision.viewer --setup --camera 0` once.
2. Mount a USB camera rigidly on the wrist, aimed down so a board tag stays visible during approach. If the board's corner tags leave the frame, place an ArUco `DICT_4X4_50` tag **ID 5** flat on the same plane as the paper near the work area. Measure the black square and set `WRIST_TAG_MM` to match it (default 20 mm). The wrist can also use any of the board's corner tags, sized by `BOARD_TAG_MM`.
3. Take at least eight unscaled checkerboard photos with the wrist camera at the resolution and focus you will use for tracking. Vary the angle, distance and location in the frame. Calibrate using the number of **inner** corners in your checkerboard. The example uses 9 by 6.

```powershell
python -m pip install opencv-contrib-python
python -m vision.calibrate_wrist wrist_photos wrist_camera.npz --cols 9 --rows 6
```

4. With the jaws pointing straight down, measure the vertical difference between the wrist camera lens center and the TCP in millimeters. Pass a positive value if the camera is above the TCP. Replace the example offset of 45 with your measurement and adjust the two camera indices as needed.

```powershell
python -m vision.viewer --camera 0 --wrist-camera 1 --wrist-calibration wrist_camera.npz --wrist-offset-mm 45
```

Check wrist Z at measured TCP heights with the jaws pointing down. The viewer needs a valid wrist tag and a visible overhead gripper tag for a combined pose. The camera frames are read in sequence, so check the pose while the arm is stationary. This viewer displays measurements only.

### Planned application CLI

```bash
python main.py servo-test     # move individual servos to find pulse limits and centre positions
python main.py calibrate      # checkerboard lens calibration for both cameras
python main.py play           # play tic-tac-toe against a human
```

*(planned)* Additional tasks reuse the same pipeline with different task logic:

```bash
python main.py sort           # stretch goal: colour sorting
```

---

## Serial protocol

The current MicroPython bridge and desktop client use short USB serial frames at 115200 baud. See [the bridge](esp32/serial_bridge.py) and [the client](robot/client.py).

### Planned PlatformIO protocol

Text lines over USB serial at 115200 baud, ending with `\n`.

| Command | Meaning |
|---|---|
| `P p0 p1 p2 p3 p4 p5` | Set all six servo pulse widths in microseconds, channels 0–5 |
| `S ch pulse` | Set a single channel (used by `servo-test`) |

The firmware clamps every pulse to a safe range and ignores malformed lines. Example:

```
P 1500 1500 1500 1500 1500 1200
```

---

## How it works

The implemented workflow starts at a physically verified hover and uses **Approach and align** in Robot Arm Control.

1. **Select the piece.** Choose X or O, and select a board cell if several pieces share that label. The overhead camera uses the board markers to locate the piece in arm coordinates.
2. **Approach at hover.** The four corners of tag 4 give its position and orientation. The software rotates the measured tag-to-grip offset to estimate the jaw position. It commands a bounded X/Y correction and reads the cameras again once the arm settles. IK uses Robert's joint calibration to turn each correction into servo commands at the taught Z, pitch, and roll.
3. **Hand off to the wrist.** Once the wrist camera finds one stable orange target, it takes over from the overhead camera. A partly visible orange patch guides coarse corrections. A stable rim gives the cylinder center for fine alignment. The GUI reports alignment when the rim center is within three pixels of the taught pickup point.
4. **Check Z and grasp.** The optional wrist Z preview compares the full rim against a known grasp height or a saved grasp rim and reports a correction in millimeters. Use Cartesian Control to descend and lift, and S6 to close the jaws. Placement is also controlled by the operator.

Use **Align XY** directly if the piece is already under the jaws. Establish wrist Teach near the intended pickup area and keep only one orange target in the wrist frame. The pickup pixel, handle radius, taught hover pose, and alignment mapping reload from the local `config/wrist_profile.json`.

### Tic-tac-toe mapping (planned)

| Pipeline | Tic-tac-toe |
|---|---|
| Input | Human's move (a board change that stays stable for 1 s) |
| Task logic | Minimax with alpha-beta pruning |
| Objects | X and O pieces |
| Goal positions | Board cells |

---

## Calibration

1. **Servo calibration** is available in the [standalone app](tools/servo-calibration/README.md). It saves measured PWM and angle pairs to `config/joint_calibration.json`. The ESP32 servo limits are configured in `esp32/servo_config.py`.
2. **Wrist lens calibration** uses `python -m vision.calibrate_wrist` to fit the camera from checkerboard photos and save a reusable `.npz` file for the [rim-based Z check](#checking-grasp-z-from-the-orange-rim).
3. **Board calibration** starts with `python -m vision.viewer --setup` to record the printed grid and tags. The overhead tracker refreshes the mapping when it sees the markers. If the board moves relative to the robot base, verify its placement in `config/vision_config.py`.

---

## Evaluation

| Metric | How we measure it | Target |
|---|---|---|
| Positioning accuracy | 10 placements per cell, offset from cell centre, with vs. without servoing | < 1 cm (goal: < 5 mm) |
| Pick-and-place success | Grasped and released in the correct cell, over 50 attempts | > 90% |
| Board recalibration | Correct target positions after shifting or rotating the board | 9 of 10 tests |
| Execution time | From human move detected to piece released | < 15 s |
| Reliability | Full games completed without touching the robot | 4 of 5 games |

Results will be added here once testing is complete.

---

## Known challenges

| Challenge | Approach | Backup plan |
|---|---|---|
| No joint feedback, gear backlash | Approach targets from the same direction; correct with the gripper camera | Read each servo's internal potentiometer with the ESP32's analog inputs |
| Shoulder near its torque limit | Torque budget per joint, limited working radius, slow accelerations | Spring assist, or a 20 kg·cm servo |
| Camera-to-arm calibration error | Lens calibration, ArUco homography, piece-height correction | Fixed camera mount and a stored pose per cell |
| Unstable visual servoing | Settle before measuring, 50% gain, stop condition | Open-loop placement with a per-cell correction table |

---

## Roadmap

- [ ] **Week 1 (Nov 10–16):** assemble and wire the arm, servo calibration, mount cameras. *Milestone: every joint moves on command.*
- [ ] **Week 2 (Nov 17–23):** forward and inverse kinematics, test on 9 marked points, pick-and-place routine. *Milestone: repeatable open-loop pick-and-place.*
- [ ] **Week 3 (Nov 24–30):** ArUco homography, piece detection, visual servoing loop, minimax. *Milestone: closed-loop placement under 1 cm.*
- [ ] **Week 4 (Dec 1–7):** full games, tuning, evaluation data, demo. *Milestone: 5 test games, demo ready.*

### Stretch goals

- [ ] Move execution under 10 s
- [ ] Reliable detection under different lighting
- [ ] Detect failed grasps and retry automatically
- [ ] Colour sorting using the same pipeline

---

## Safety

- Test new code with servo horns detached or with a narrow pulse range first.
- Centre each servo (1500 µs) before attaching its horn.
- Keep hands clear of the arm while a program is running; unplug the 6 V supply to stop it immediately.
- If a servo becomes too hot to touch, stop and reduce the load or reach.

---

## Team

| Name | Focus |
|---|---|
| Vlad | |
| Ruslan | |
| Robert | |

Course: CMPUT 312, University of Alberta.
