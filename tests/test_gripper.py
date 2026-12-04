from pathlib import Path
import sys
import tempfile
import unittest


sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from config import motion_config as cfg
from robot.gripper import (GripperCalibration, closing_direction, load_gripper_calibration,
                           save_gripper_calibration, suggest_firm)


# Firmware limits of motor 6 in esp32/servo_config.py
LIMITS = (1500, 2150)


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
        pulse, clamped = suggest_firm(1700, 2140, LIMITS)
        self.assertEqual(pulse, 2150)
        self.assertTrue(clamped)

        pulse, clamped = suggest_firm(2000, 1510, LIMITS)
        self.assertEqual(pulse, 1500)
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
            GripperCalibration(1400, 1900, 1940).validate(LIMITS)
        with self.assertRaisesRegex(ValueError, "differ"):
            GripperCalibration(1900, 1900, 1940).validate(LIMITS)

    def test_save_and_load_round_trip(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "gripper.json"
            self.assertIsNone(load_gripper_calibration(path))

            calibration = GripperCalibration(2100, 1800, 1760)
            save_gripper_calibration(calibration, LIMITS, path)
            self.assertEqual(load_gripper_calibration(path), calibration)

            # An invalid calibration is refused and the saved file is left alone
            with self.assertRaises(ValueError):
                save_gripper_calibration(GripperCalibration(2100, 1800, 1850), LIMITS, path)
            self.assertEqual(load_gripper_calibration(path), calibration)


if __name__ == "__main__":
    unittest.main()
