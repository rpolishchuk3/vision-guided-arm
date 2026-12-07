import builtins
import json
import math
from collections import deque
from pathlib import Path
import runpy
from types import SimpleNamespace
import unittest


ESP32 = Path(__file__).resolve().parents[1] / 'esp32'
CONFIG = runpy.run_path(str(ESP32 / 'servo_config.py'))
BRIDGE = compile((ESP32 / 'serial_bridge.py').read_bytes(), 'serial_bridge.py', 'exec')
# Wrist roll (S5) stays inside its 500-1500 us firmware range
START = (1500, 497, 1500, 1500, 1400)
TARGET = (1800, 760, 1220, 1700, 1310)
PARK = tuple(CONFIG['PARK_POSITION'][motor] for motor in range(1, 7))


class EndSimulation(Exception):
    pass


def simulate(commands, start=START):
    now = 0
    line_queue = deque(sorted(commands))
    chars = deque()
    frames, writes, disabled = [], [], []
    settings = {i: dict(s, speed=170 + i * 50, accel=800 + i * 95)
                for i, s in CONFIG['SERVOS'].items()}

    class MockArm:
        def __init__(self):
            self.current = dict(enumerate((*start, 1900), 1))

        def limits(self, i):
            return settings[i]['min_us'], settings[i]['max_us']

        def settings(self, i):
            return settings[i]

        def _write_pulse(self, i, pulse):
            writes.append((now, i, pulse))
            self.current[i] = pulse

        def stop(self, i):
            disabled.append((now, i))
            self.current[i] = None

        def stop_all(self):
            for i in settings:
                self.stop(i)

    def poll(_timeout):
        while line_queue and line_queue[0][0] <= now:
            chars.extend(line_queue.popleft()[1] + '\n')
        return bool(chars)

    def sleep(ms):
        nonlocal now
        now += ms
        if now >= 12000:
            raise EndSimulation

    modules = {
        'sys': SimpleNamespace(stdin=SimpleNamespace(read=lambda _n: chars.popleft()),
                               stdout=SimpleNamespace(write=lambda data: frames.append((now, json.loads(data[1:]))))),
        'time': SimpleNamespace(ticks_ms=lambda: now, ticks_diff=lambda a, b: a - b,
                                ticks_add=lambda a, b: a + b, sleep_ms=sleep),
        'select': SimpleNamespace(poll=lambda: SimpleNamespace(poll=poll, register=lambda *_: None), POLLIN=1),
        'servo_driver': SimpleNamespace(ServoController=MockArm),
        'servo_config': SimpleNamespace(**CONFIG),
    }

    def mocked_import(name, *args):
        return modules[name] if name in modules else builtins.__import__(name, *args)

    try:
        exec(BRIDGE, {'__builtins__': {**vars(builtins), '__import__': mocked_import}})
    except EndSimulation:
        pass
    # The bridge's finally block disables all channels when ending this simulation.
    return frames, writes, disabled[:-6], settings


def sync_command(start=START, target=TARGET):
    return 'sync ' + ' '.join(map(str, (*start, *target)))


def park_command(start=(*START, 1900), target=PARK):
    return 'park ' + ' '.join(map(str, (*start, *target)))


class BridgeTests(unittest.TestCase):
    def test_common_progress_respects_each_joint_and_leaves_gripper_alone(self):
        frames, writes, disabled, settings = simulate([(40, sync_command())])
        self.assertIn((40, ['cap', 'sync']), frames)
        duration = max(math.ceil(1000 * max(1.875 * abs(b - a) / settings[i]['speed'],
                                            math.sqrt(5.773503 * abs(b - a) / settings[i]['accel']), 0.1))
                       for i, (a, b) in enumerate(zip(START, TARGET), 1))
        settled = [t for t, f in frames if f[0] == 's' and not f[3]]
        self.assertEqual(len(set(settled)), 1)
        self.assertLessEqual(40 + duration, settled[0])
        self.assertIn((settled[0], ['sync', 'done']), frames)
        self.assertFalse(disabled)
        current = dict(enumerate(START, 1))
        for t, i, pulse in writes:
            progress = min(1, (t - 40) / duration)
            eased = progress**3 * (10 + progress * (-15 + 6 * progress))
            self.assertEqual(pulse, round(START[i - 1] + (TARGET[i - 1] - START[i - 1]) * eased))
            current[i] = pulse
        self.assertEqual(tuple(current.values()), TARGET)

    def test_preflight_rejects_every_axis_atomically(self):
        for requested, targets, actual, reason, motor in (
            (START, TARGET, (*START[:3], None, START[4]), 'init', 4),
            (START, (419, *TARGET[1:]), START, 'limits', 1),
            ((1490, *START[1:]), TARGET, START, 'start', 1),
        ):
            with self.subTest(reason=reason):
                frames, writes, disabled, _ = simulate([(40, sync_command(requested, targets))], actual)
                self.assertIn((40, ['sync', reason, motor]), frames)
                self.assertFalse(writes)
                self.assertFalse(disabled)

    def test_hold_and_stop_interrupt_synchronized_motion(self):
        for command, event in (('hold', 'held'), ('stop', 'stopped')):
            with self.subTest(command=command):
                frames, writes, disabled, _ = simulate([(40, sync_command()), (280, command)])
                self.assertIn((280, ['sync', event]), frames)
                self.assertFalse(any(f == ['sync', 'done'] for _, f in frames))
                self.assertTrue(writes and all(t < 280 for t, _, _ in writes))
                self.assertEqual(len(disabled), 6 if command == 'stop' else 0)

    def test_existing_motion_and_parking(self):
        start = (1600, *START[1:], 1900)
        frames, writes, disabled, _ = simulate([(60, 'move 1 1600'), (80, sync_command()),
                                                (2400, park_command(start))])
        self.assertIn((80, ['sync', 'busy']), frames)
        self.assertTrue(any(f == ['s', 1, 1600, False] for _, f in frames))
        self.assertTrue(any(f == ['pk', *PARK] for _, f in frames))
        settled = [t for t, f in frames if t > 2400 and f[0] == 's' and f[2] is not None and not f[3]]
        self.assertEqual(len(set(settled)), 1)
        settling = next(t for t, f in frames if f == ['park', 'settling'])
        done = next(t for t, f in frames if f == ['park', 'done'])
        self.assertEqual(done - settling, 1000)
        self.assertEqual({motor: pulse for t, motor, pulse in writes if t >= 2400},
                         dict(enumerate(PARK, 1)))
        self.assertEqual(disabled, [(done, i) for i in range(1, 7)])

    def test_park_requires_checked_start_and_destination(self):
        for command, reply in (
            ('park', ['park', 'preflight']),
            (park_command(target=(2400, 900, 2000, 2200, 1500, 1800)), ['park', 'preflight']),
            (park_command(start=(1600, *START[1:], 1900)), ['park', 'start', 1]),
        ):
            with self.subTest(command=command):
                frames, writes, disabled, _ = simulate([(60, command)])
                self.assertTrue(any(frame == reply for _, frame in frames))
                self.assertFalse(writes)
                self.assertFalse(disabled)


if __name__ == '__main__':
    unittest.main()
