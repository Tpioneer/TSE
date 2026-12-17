"""Exercise the 8 ms adapter without loading weights or downloading files."""
import unittest

from benchmark_candidates import BLOCK, Stream8, native, run
import numpy as np


class Stream8Test(unittest.TestCase):
    @staticmethod
    def delay(hop):
        previous = np.zeros(hop, dtype=np.float32)

        def step(x):
            nonlocal previous
            y, previous = previous, x.copy()
            return y
        return step

    def test_tail_and_startup(self):
        for hop in (160, 256):
            for n in range(1537):
                x = np.arange(1, n + 1, dtype=np.float32)
                y, _, first, costs, _ = run(hop, self.delay(hop), x)
                np.testing.assert_array_equal(y, x)
                self.assertEqual(len(costs), max(0, n // BLOCK - 3))
                self.assertEqual(first is None, n < 512)

    def test_maximum_future_dependency(self):
        # Make each output sample depend on the newest visible input sample.
        for hop in (160, 256):
            def step(x):
                return np.full_like(x, x[-1])

            x = np.arange(6400, dtype=np.float32)
            y = run(hop, step, x)[0]
            np.testing.assert_array_equal(y, native(hop, step, x))
            self.assertEqual(np.max(y - x), 2 * hop - 1)
            self.assertLessEqual(np.max(y[127::128] - x[127::128]), 384)

    def test_closed_stream(self):
        for hop in (160, 256):
            stream = Stream8(hop, self.delay(hop))
            block = np.zeros(BLOCK, dtype=np.float32)
            with self.assertRaises(ValueError):
                stream.push(block[:-1])
            stream.flush(block[:0])
            with self.assertRaises(ValueError):
                stream.push(block)
            with self.assertRaises(ValueError):
                stream.flush(block[:0])


if __name__ == "__main__":
    unittest.main()
