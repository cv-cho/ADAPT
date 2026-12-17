import unittest

import torch
from torch import nn

from adapt import Config, restore
from adapt.geometry import integrate, pull, valid_masks
from adapt.objective import innovation, registration, restoration, weighted_mse


class GeometryTests(unittest.TestCase):
    def test_pull_and_geometric_validity(self):
        image = torch.zeros(1, 1, 9, 13)
        image[0, 0, 4, 7] = 1
        flow = torch.zeros(1, 9, 13, 2)
        flow[..., 0], flow[..., 1] = 2, -1
        self.assertAlmostEqual(pull(image, flow)[0, 0, 5, 5].item(), 1, places=5)
        valid, reverse = valid_masks(torch.ones_like(image, dtype=torch.bool), flow, -flow)
        self.assertFalse(valid[..., -2:].any())
        self.assertFalse(reverse[..., :2].any())
        self.assertEqual(valid.sum().item(), 8 * 11)

    def test_reverse_integrates_negative_velocity(self):
        velocity = torch.zeros(1, 17, 17, 2)
        velocity[..., 0] = torch.linspace(-1, 1, 17)
        forward, reverse = integrate(velocity), integrate(-velocity)
        self.assertFalse(torch.allclose(reverse, -forward))
        composition = forward + pull(reverse.movedim(-1, 1), forward).movedim(1, -1)
        self.assertLess(composition[:, 2:-2, 2:-2].abs().max().item(), 0.002)


class ObjectiveTests(unittest.TestCase):
    def test_shared_scale_and_detached_innovation(self):
        residual = torch.tensor([[-10., -1., 0.], [1., 10., 50.]], requires_grad=True)
        valid = torch.ones_like(residual, dtype=torch.bool)
        valid[1, 2] = False
        delta, weight, tau = innovation(residual, valid, 2.0)
        self.assertAlmostEqual(tau.item(), 3 / 0.67448975, places=5)
        self.assertFalse(delta.requires_grad or weight.requires_grad)
        self.assertLess(delta[0, 0].item(), 0)
        torch.testing.assert_close(delta[0, 0], -delta[1, 1])
        torch.testing.assert_close(weight[0, 0], weight[1, 1])
        self.assertEqual(weight[1, 2].item(), 0)

    def test_pairwise_normalization(self):
        error = torch.tensor([[1., 1.], [3., 0.]])
        weight = torch.tensor([[1., 1.], [1., 0.]])
        self.assertEqual(weighted_mse(error, weight).item(), 5)
        with self.assertRaises(ValueError):
            weighted_mse(error, torch.zeros_like(weight))

    def test_reverse_transport_and_independent_switches(self):
        pair = torch.zeros(2, 1, 9, 9)
        pair[1, 0, 4, 6] = 1
        velocity = torch.zeros(1, 9, 9, 2)
        velocity[..., 0] = 2
        region = torch.ones_like(pair[:1], dtype=torch.bool)

        def evaluate(correction, weighting):
            return registration(
                pair, pair[1:], velocity, region, gamma=0.05,
                correction=correction, weighting=weighting,
            )

        full = evaluate(True, True)
        mask_only = evaluate(False, True)
        correction_only = evaluate(True, False)
        self.assertLess(full.loss.item(), 1e-9)
        self.assertGreater(mask_only.loss.item(), 0.01)
        torch.testing.assert_close(full.loss, correction_only.loss)
        torch.testing.assert_close(full.weight, mask_only.weight)
        self.assertAlmostEqual(full.delta[0, 0, 4, 4].item(), 1, places=5)
        self.assertEqual(correction_only.weight[0, 0, 4, 4].item(), 1)

    def test_all_prediction_terms_use_the_same_mask(self):
        target = torch.tensor([[[[1., 0.]]]])
        support = torch.tensor([[[[0., 3.]]]], requires_grad=True)
        weight = torch.tensor([[[[1., 0.]]]], requires_grad=True)
        model = nn.Conv2d(1, 1, 1, bias=False)
        nn.init.constant_(model.weight, 2)
        _, loss = restoration(model, target, support, weight)
        self.assertAlmostEqual(loss.item(), 4 + 0.1 + 0.4, places=5)
        loss.backward()
        self.assertIsNone(support.grad)
        self.assertIsNone(weight.grad)
        self.assertIsNotNone(model.weight.grad)


class SolverTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def test_selected_state_matches_fixed_replay(self):
        images = torch.rand(3, 12, 16, generator=torch.Generator().manual_seed(13))
        inputs = (images[0], images[1:], torch.tensor([-1, 1]))
        result = restore(*inputs, config=Config(steps=27, window=3))
        fixed = restore(*inputs, config=Config(steps=result.selected, adaptive=False))
        self.assertEqual(fixed.selected, fixed.trace[-1].updates)
        self.assertEqual(result.forward.shape, (2, 12, 16, 2))
        torch.testing.assert_close(result.image, fixed.image)
        torch.testing.assert_close(result.forward, fixed.forward)
        torch.testing.assert_close(result.weight, fixed.weight)
        end = result.selected
        score = sum(r.registration + r.restoration for r in result.trace[end - 2:end + 1]) / 3
        self.assertAlmostEqual(score, result.trace[end].score)

    def test_plateau_preserves_earliest_eligible_state(self):
        image = torch.zeros(12, 12)
        result = restore(image, image[None], torch.tensor([1]), config=Config(steps=40, patience=2))
        self.assertEqual(result.selected, 20)
        self.assertEqual(result.trace[-1].updates, 22)
        self.assertTrue(torch.isfinite(result.image).all())

    def test_invalid_supports(self):
        image = torch.zeros(12, 12)
        with self.assertRaises(ValueError):
            restore(image, image[None], torch.tensor([0]))
        with self.assertRaises(ValueError):
            restore(image, torch.full_like(image[None], float("nan")), torch.tensor([1]))


if __name__ == "__main__":
    unittest.main()
