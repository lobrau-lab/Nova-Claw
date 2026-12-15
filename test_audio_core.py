import unittest
from threading import Event

import numpy as np

from audio.capture import record
from audio.dsp import RingDelay, peak, rms, soft_limiter, to_stereo


class AudioCoreTests(unittest.TestCase):
    def test_mono_and_single_channel_become_stereo(self):
        self.assertEqual(to_stereo(np.array([1, 2])).shape, (2, 2))
        self.assertEqual(to_stereo(np.array([[1], [2]])).shape, (2, 2))

    def test_empty_and_peak_metrics(self):
        self.assertEqual(rms(np.array([])), 0.0)
        self.assertEqual(peak(np.array([])), 0.0)
        self.assertAlmostEqual(rms(np.ones(4)), 1.0)
        self.assertEqual(peak(np.array([-2.0, 0.5])), 2.0)

    def test_limiter_bounds_output(self):
        output = soft_limiter(np.array([-10.0, 0.0, 10.0]))
        self.assertLessEqual(peak(output), 0.95)

    def test_ring_delay_is_bounded(self):
        delay = RingDelay(2, channels=1)
        self.assertEqual(delay.push_pop([1])[0], 0)
        self.assertEqual(delay.push_pop([2])[0], 0)
        self.assertEqual(delay.push_pop([3])[0], 1)

    def test_capture_validates_before_optional_dependency(self):
        with self.assertRaises(ValueError):
            record(0)
        with self.assertRaises(ValueError):
            record(301)
        stop = Event()
        stop.set()
        stopped = record(1, stop_event=stop)
        self.assertEqual(stopped.shape, (0, 1))
        self.assertEqual(stopped.size, 0)


if __name__ == "__main__":
    unittest.main()
