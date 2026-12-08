# Physical Tic-Tac-Toe with Teach & Replay

Close earlier Robot Arm Control windows and any standalone viewer using the overhead camera. From the repository root, run:

```bash
python3 -m gui.robot_control
```

The main window is **Physical Tic-Tac-Toe**. Click **Advanced…** to show **Robot arm control** and **Teach & Replay**. Launch with `--advanced` to open Robot arm control first. The first load migrates the pose file to version 4 and saves a byte-for-byte backup of a version 3 file as `data/teach_replay/poses.json.v3.bak`. The 21 existing PWM positions carry over. **Observation Pose** is the 22nd entry and starts untaught.

## Teach Observation Pose

1. Connect the arm in the GUI and start the overhead camera. The default camera index is `300`. If you need a different serial port or camera index, select it in **Advanced…** before connecting.
2. Use the existing manual PWM controls to position the arm clear of the board and Feeding Point under supervision. In the overhead preview, verify that all four board tags, every cell, and the whole feeding area are visible. Make sure the stationary arm leaves space for the player to place an O and load a cross.
3. Wait for all joints to settle. In the **Observation Pose** row of **Teach & Replay**, click **Teach / Overwrite**. The row should show the saved S1–S5 pulses in microseconds. Keep the existing **Safe Transit** and **Feeding Hover** configurations for their existing routes.

## Validate the new routes

1. With the arm stationary at a known, clear pose and all six channels reporting PWM, click **Dry Run to Pose** in the **Observation Pose** row. It checks the path from the current reported PWM via Safe Transit when needed.
2. Click **Validate game routes**. Require **9/9** from Observation Pose. Each check covers departure via Safe Transit, the existing pickup and placement movements, and return via Safe Transit to Observation Pose. Resolve any rejection before starting the game. For a detailed sequence for one cell, choose the bottom **Destination / board** cell and click **Dry Run game route for selected cell**. The dry runs send no motion commands.
3. Physically check the new links under supervision. From a verified Observation Pose, use **Replay…** in **Safe Transit**. Then use **Replay…** in **Observation Pose** from Safe Transit. Confirm clearance for each replay and keep **Stop** accessible. The model checks joint limits, table clearance, and transit height. Observe the real clearance of the arm, cables, gripper, and surroundings.
4. Compare physical and camera cell indices before the first game. With the arm stationary at Observation Pose, move a single blue O through all nine cells. In the advanced **Observed** line, confirm that each cell matches its taught row and column, using zero-based coordinates. Check a red X on the board and at the Feeding Point separately. Then clear the board.

## Teach a fixed Feeding Point

1. Choose one repeatable position for a single X outside the board. The overhead camera should see the entire feeding area and all four board tags from Observation Pose. Keep the board and camera fixed once they are aligned.
2. Use the existing PWM controls to position the gripper over the X, then save **Feeding Hover**. Move to pickup height and save **Feeding Grasp**. Use the same physical cross orientation when loading new pieces. The previously saved cell and transit positions are already available.
3. In the selected destination cell, verify the taught **Hover** and **Grasp** positions. **Grasp** is the placement height for an X in game mode. Check that the path between Safe Transit, Feeding Point, and the chosen cell is clear. **Validate feeding routes** reports checks for all nine possible destinations, including missing poses or rejected paths.

## Set up automatic detection

1. With the arm stationary and clear of the camera view, click **Start camera**. The default overhead index is `300`. Close other overhead camera viewers if they are using the device.
2. Remove the X and hands from the feeding area, then click **Set empty feeding ROI…**. Drag a rectangle around the whole position an X will occupy, leaving a visible margin on every side. Keep the rectangle outside the board. Click **Save empty ROI**. This saves an image reference and the rectangle in `data/teach_replay/feeding_roi.json`, independently of the PWM file.
3. Observe **Empty** with the area clear, then place one red X with its orange handle and remove your hand. After consecutive clear frames the panel should show **Piece detected**. No placement should start without a request and your clearance confirmation. If the camera or ROI cannot give a reliable result, choose **Confirm piece manually** for an individual `Place X` test.

## Play a full game

1. In **Physical Tic-Tac-Toe**, connect the robot and camera. Clear the physical board and click **Start Game**. Confirm the cleared work area when prompted. The arm moves to Observation Pose after the initial path and nine game routes pass validation. The camera must then confirm a stable empty board and a visible Feeding Point before the game starts.
2. The robot plays X first. The highlighted cell is the planned destination. When prompted, place one red X at the Feeding Point, clear your hands and any objects from the work zone, then click **Confirm work zone clear**. The app runs one pickup and placement. After the arm returns to Observation Pose and settles, the camera verifies the new X before updating the digital board.
3. On **Your turn**, place one blue O in an empty cell and remove your hand. Existing pieces stay in their cells. Correct the physical board if the app reports an invalid move. Repeat the feeding and clearance steps for each X turn. The arm waits at Observation Pose between moves and at the end. The app displays the result and highlights a winning line.
4. Click **New Game** to play again. Clear the physical board by hand. The app retains the taught positions and calibrations.
5. If **Stop**, a lost connection, or a placement mismatch interrupts play, inspect the actual arm position, gripper, board, and feeding area. Recover under supervision from the reported, known position and verify a safe path before selecting **New Game**. If the Feeding Point says **Waiting for empty**, remove the previous cross and wait for **Empty** before reloading.

The separate committed board drives the game. A new O must be a single legal change and the entire post-placement board must equal the expected board for an X to count. Both checks use consecutive fresh observations at Observation Pose. The first transfer from a newly taught pose should be supervised. A camera image alone cannot establish that the work zone is clear.

## Manual diagnostic placement

1. Start from a known clear hover or Safe Transit. Select an empty, taught destination in **Place X / New Game**, keep **Confirm each step** enabled, and run **Dry Run**. This checks the route from the current reported PWM when connected. The separate all-routes report starts at the saved Safe Transit PWM and uses the offline model.
2. For the first isolated placement, use **Confirm piece manually**, click **Place X**, load one X, and click **Confirm X present**. For a camera-assisted test, clear that checkbox and wait for **Ready**. In both cases verify the destination is empty, move your hands clear, and click **Confirm work zone clear**. Use **Confirm step** for the shown commands and keep **Stop** accessible.
3. After the arm returns to Safe Transit, record **Picked** and **Placed**. Camera-assisted placement also requires a fresh, stable view with the X in the expected cell. If the run fails or stops, inspect the arm, feeding position, and board before issuing a new request.

Board-to-board transfers remain under **Board transfer diagnostics**. Open **Serial log** in **Robot arm control** or read `data/teach_replay/runs.jsonl` for game IDs, previous and observed boards, route and PWM completion, visually verified placements, results, and interruptions.
