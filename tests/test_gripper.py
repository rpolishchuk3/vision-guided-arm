from pathlib import Path
import runpy
import sys
import tempfile
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import motion_config as cfg
from robot.gripper import (CALIBRATION_PATH, GripperCalibration, closing_direction, load_gripper_calibration,
                           save_gripper_calibration, suggest_firm)


SERVO_CONFIG = runpy.run_path(str(Path(__file__).resolve().parents[1] / "esp32" / "servo_config.py"))

# Firmware limits of motor 6 in esp32/servo_config.py
LIMITS = (SERVO_CONFIG["SERVOS"][6]["min_us"], SERVO_CONFIG["SERVOS"][6]["max_us"])


class GripperTests(unittest.TestCase):
    def test_closing_direction_follows_the_open_and_touching_pulses(self):
        self.assertEqual(closing_direction(1600, 1900), 1)
        self.assertEqual(closing_direction(2100, 1800), -1)
        with self.assertRaises(ValueError):
            closing_direction(1800, 1800)

    def test_firm_suggestion_goes_past_touching_in_the_closing_direction(self):
        pulse, clamped = suggest_firm(1600, 1900, LIMITS)
        self.assertEqual(pulse, 1900 + cfg.FIRM_PAST_TOUCH_US)
        self.assertFalse(clamped)

        pulse, clamped = suggest_firm(2100, 1800, LIMITS)
        self.assertEqual(pulse, 1800 - cfg.FIRM_PAST_TOUCH_US)
        self.assertFalse(clamped)

    def test_firm_suggestion_stops_at_the_firmware_limit(self):
        pulse, clamped = suggest_firm(1700, LIMITS[1] - 10, LIMITS)
        self.assertEqual(pulse, LIMITS[1])
        self.assertTrue(clamped)

        pulse, clamped = suggest_firm(2000, LIMITS[0] + 10, LIMITS)
        self.assertEqual(pulse, LIMITS[0])
        self.assertTrue(clamped)

    def test_hold_backs_off_from_firm_but_never_past_touching(self):
        calibration = GripperCalibration(1600, 1900, 1940)
        self.assertEqual(calibration.hold_us, 1940 - cfg.GRIP_HOLD_BACKOFF_US)

        reversed_calibration = GripperCalibration(2100, 1800, 1760)
        self.assertEqual(reversed_calibration.hold_us, 1760 + cfg.GRIP_HOLD_BACKOFF_US)

        # Firm only a few microseconds past touching: the hold pulse stays at touching
        tight = GripperCalibration(1600, 1900, 1905)
        self.assertEqual(tight.hold_us, 1900)

    def test_validation_rejects_bad_orders_and_out_of_limit_pulses(self):
        GripperCalibration(1600, 1900, 1940).validate(LIMITS)
        with self.assertRaisesRegex(ValueError, "past the touching"):
            GripperCalibration(1600, 1900, 1880).validate(LIMITS)
        with self.assertRaisesRegex(ValueError, "past the touching"):
            GripperCalibration(1600, 1900, 1900).validate(LIMITS)
        with self.assertRaisesRegex(ValueError, "servo_config.py"):
            GripperCalibration(LIMITS[0] - 100, 1900, 1940).validate(LIMITS)
        with self.assertRaisesRegex(ValueError, "differ"):
            GripperCalibration(1900, 1900, 1940).validate(LIMITS)

    def test_reference_pulses_must_be_at_the_ends_of_the_travel(self):
        GripperCalibration(1800, 1950, 2000, 1200, 2100).validate(LIMITS)
        with self.assertRaisesRegex(ValueError, "wide open"):
            GripperCalibration(1800, 1950, 2000, 1850, 2100).validate(LIMITS)
        with self.assertRaisesRegex(ValueError, "fully closed"):
            GripperCalibration(1800, 1950, 2000, 1200, 1990).validate(LIMITS)

    def test_saved_calibration_matches_servo_config_and_its_limits(self):
        # servo_config.py keeps copies of the release and grip pulses, which must not drift apart
        saved = load_gripper_calibration(CALIBRATION_PATH)
        self.assertIsNotNone(saved)
        saved.validate(LIMITS)
        self.assertEqual(SERVO_CONFIG["GRIPPER_OPEN_US"], saved.release_us)
        self.assertEqual(SERVO_CONFIG["GRIPPER_CLOSED_US"], saved.firm_us)
        self.assertEqual(SERVO_CONFIG["PARK_POSITION"][6], saved.release_us)

    def test_save_and_load_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "gripper.json"
            self.assertIsNone(load_gripper_calibration(path))

            calibration = GripperCalibration(2100, 1800, 1760, None, 1700)
            save_gripper_calibration(calibration, LIMITS, path)
            self.assertEqual(load_gripper_calibration(path), calibration)

            # An invalid calibration is refused and the saved file is left alone
            with self.assertRaises(ValueError):
                save_gripper_calibration(GripperCalibration(2100, 1800, 1850), LIMITS, path)
            self.assertEqual(load_gripper_calibration(path), calibration)


if __name__ == "__main__":
    unittest.main()
