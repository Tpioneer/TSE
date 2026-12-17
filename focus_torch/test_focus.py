"""Run on a machine with the converted pinned Focus weights and local fixtures."""
import unittest

import torch

from benchmark_candidates import ASSETS
from .data import Mixtures
from .model import Focus, prepare_sample
from .train import objective


class TestFocus(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(42)
        cls.net = Focus(ASSETS / "focus1.pt")

    def test_invalid_enrollment(self):
        with self.assertRaises(ValueError):
            prepare_sample(torch.zeros(1, 80000))

    def test_batch_and_continuation(self):
        with torch.no_grad():
            x, v = torch.randn(2, 3, 256), torch.randn(2, 192)
            for bank in [None, dict(keys=torch.randn(2, 2112, 47), values=torch.randn(2, 132, 47, 16))]:
                y, end = self.net(x, v, bank)
                head, state = self.net(x[:, :1], v, bank)
                rest, st = self.net(x[:, 1:], v, bank, state)
                self.assertTrue(torch.equal(torch.cat([head, rest], 1), y))
                self.assertTrue(torch.equal(st, end))
                for i in range(2):
                    b = None if bank is None else {k: a[i:i+1] for k, a in bank.items()}
                    single, _ = self.net(x[i:i+1], v[i:i+1], b)
                    torch.testing.assert_close(single[0], y[i], atol=3e-5, rtol=1e-4)

    def test_backward_across_two_hops(self):
        x = torch.randn(1, 2, 256, requires_grad=True)
        y, _ = self.net(x, torch.randn(1, 192))
        y[:, 1].square().mean().backward()
        self.assertGreater(x.grad[:, 0].norm().item(), 0)
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_absence(self):
        data = Mixtures(ASSETS / "focus_data/train.jsonl", 32, 1.)
        x, t, e, v = data[0, 5]
        self.assertEqual(t.count_nonzero().item(), 0)
        self.assertEqual(e.numel(), 80000)
        self.assertEqual(v.numel(), 192)
        y = x[None].requires_grad_()
        loss = objective(y, t[None], 4)
        loss.backward()
        self.assertTrue(torch.isfinite(y.grad).all())
        self.assertGreater(y.grad.norm().item(), 0)


if __name__ == "__main__":
    unittest.main()
