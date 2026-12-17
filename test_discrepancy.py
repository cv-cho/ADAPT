import unittest

import torch

from demo import synthetic_pair
from discrepancy import align, fit_pair, innovation, interior, reliability


class DiscrepancyTests(unittest.TestCase):
    def test_sampling_direction(self):
        neighbor = torch.zeros(1, 1, 21, 27)
        neighbor[0, 0, 7, 15] = 1
        aligned = align(neighbor, torch.tensor([3.0, -2.0]))
        self.assertAlmostEqual(aligned[0, 0, 9, 12].item(), 1.0, places=5)

    def test_signed_correction_and_unsigned_weight(self):
        residual = torch.tensor([-0.4, 0.0, 0.4], requires_grad=True)
        delta = innovation(residual)
        weights = reliability(delta)
        self.assertFalse(delta.requires_grad)
        self.assertLess(delta[0].item(), 0)
        torch.testing.assert_close(delta, -delta.flip(0))
        torch.testing.assert_close(weights, weights.flip(0))
        self.assertLess(weights[0].item(), weights[1].item())
        self.assertEqual(weights[1].item(), 1.0)
        self.assertLess((residual - delta).abs().max().item(), 0.1)

    def test_pair(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)
        target, neighbor = synthetic_pair()
        result = fit_pair(target, neighbor)
        torch.testing.assert_close(
            result.shift_xy, torch.tensor([4.0, -3.0]), atol=0.5, rtol=0
        )
        self.assertTrue(torch.isfinite(result.filtered).all())
        self.assertFalse(torch.equal(target, result.filtered))
        self.assertLess(result.innovation[53, 43].item(), 0)
        self.assertGreater(result.innovation[72, 85].item(), 0)
        for y, x in [(53, 43), (72, 85)]:
            self.assertLess(result.reliability[y, x].item(), 0.1)
        self.assertGreater(interior(result.reliability).median().item(), 0.9)


if __name__ == "__main__":
    unittest.main()
