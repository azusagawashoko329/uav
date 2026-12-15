"""CPU tests for alignment, triplet boundaries and the coefficient gradient."""
import unittest
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from model.temporal_patch import aggregate, local_mask, match, offset
from scripts.da_temporal_train import (analytic, center_batches, expand_weights, logits_to_weights,
                                       responses, train_layout)


class TemporalTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)

    def test_derivative(self):
        for n, taps, alpha in [(1,12,.5), (4,12,.5), (4,12,0.), (4,4,0.)]:
            theta = torch.full((n,), -0.4054651081, dtype=torch.double, requires_grad=True)
            d = torch.rand(5, taps, 256, dtype=torch.double, requires_grad=True)
            fwd = torch.randint(0, 256, (4, 256))
            bwd = torch.randint(0, 256, (4, 256))
            diff = offset(d, fwd, bwd)
            def objective(t):
                return aggregate(d + expand_weights(logits_to_weights(t), taps) * diff, alpha).mean()
            fused = d + expand_weights(logits_to_weights(theta), taps) * diff
            by_hand = analytic(theta, fused, diff, alpha)
            auto, grad = torch.autograd.grad(objective(theta), (theta, d))
            torch.testing.assert_close(auto, by_hand)
            self.assertTrue((grad.sum((1,2)) > 0).all())
            torch.testing.assert_close(grad.sum(), torch.tensor(1., dtype=grad.dtype))
            for i, eps in enumerate(torch.eye(n, dtype=torch.double)*1e-6):
                fd = (objective(theta+eps) - objective(theta-eps)) / 2e-6
                torch.testing.assert_close(auto[i], fd, atol=1e-8, rtol=1e-5)

    def test_one_center(self):
        for taps, alpha in [(4, 0.), (12, 0.), (12, .5)]:
            d = torch.rand(3, taps, 256, requires_grad=True)
            c = torch.tensor([1])
            links = [(torch.tensor([i]), torch.randint(256, (1,256))) for i in (0,2)]
            base, delta = responses(d, c, links)
            w = expand_weights(torch.tensor([.1,.2,.3,.4]), taps)
            grad, = torch.autograd.grad(aggregate(base + w*delta, alpha).sum(), d)
            mass = grad.reshape(3,4,-1).sum(2) * 4
            lam = torch.tensor([.1,.2,.3,.4])
            torch.testing.assert_close(mass, torch.stack([lam/2, 1-lam, lam/2]))

    def test_training_vs_evaluation(self):
        z = F.normalize(torch.rand(8,256,16), dim=-1)
        d = torch.rand(8,12,256)
        m = local_mask('cpu')
        f, b = match(z, m)
        c = torch.arange(8)
        self.assertFalse(m[torch.arange(256), f].any())
        links = []
        for index in [(c-1).clamp_min(0), (c+1).clamp_max(7)]:
            ids = torch.bmm(z,z[index].transpose(1,2)).masked_fill(m,-torch.inf).argmax(2)
            links.append((index,ids))
        base, delta = responses(d, c, links)
        torch.testing.assert_close(base, d)
        torch.testing.assert_close(delta, offset(d, f, b))
        torch.testing.assert_close(aggregate(d), aggregate(d + delta*0))

    def test_center_batches(self):
        p = [Path(v)/f'{n}.jpg' for v in ['a','b'] for n in range(73)]
        _, t = train_layout(p)
        np.testing.assert_array_equal(t[72:74], [[71,72,72],[73,73,74]])
        a = center_batches(len(p),torch.Generator().manual_seed(42))
        self.assertEqual(a.shape,(2,2,32))
        self.assertEqual(np.unique(a).size,128)
        self.assertTrue(((t[a] // 73) == (a[...,None] // 73)).all())


if __name__ == '__main__':
    unittest.main()
