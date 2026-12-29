"""CPU checks for training-only speculative objectives."""

import math
import sys
import unittest
from pathlib import Path

import torch
from torch import nn
from torch.testing import assert_close

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.draft_losses_2026 import (
    eal_greedy_surrogate_loss,
    prefix_survival_weights,
    vat_aux_head_loss,
    wtv_sampling_loss,
)


class DraftLossTests(unittest.TestCase):
    def test_exclusive_weights(self):
        p = torch.tensor([[.8, .5, .2], [.2, .5, .2], [0., 1., 1.]],
                         requires_grad=True)
        weights = prefix_survival_weights(p)
        self.assertFalse(weights.requires_grad)
        assert_close(weights, torch.tensor([[1., .8, .4], [1., .2, .1], [1., 0., 0.]]))
        self.assertTrue((weights[:, 1:] <= weights[:, :-1]).all())
        self.assertTrue((weights[1, 1:] < weights[0, 1:]).all())
        prefix_survival_weights(p, detach=False).sum().backward()
        assert_close(p.grad, torch.tensor([[1.5, .8, 0.], [1.5, .2, 0.], [2., 0., 0.]]))

    def test_greedy_length_and_gradient(self):
        x = torch.zeros(2, 3, 2, requires_grad=True)
        ids = torch.tensor([[0, 1, 0], [1, 0, 1]])
        loss = eal_greedy_surrogate_loss(x, ids)
        self.assertAlmostEqual(loss.detach().item(), -(.5 + .25 + .125))
        loss.backward()
        selected = x.grad.gather(-1, ids.unsqueeze(-1)).squeeze(-1)
        assert_close(selected, torch.tensor([[-7., -3., -1.]]).expand(2, 3) / 32)

    def test_sampling_overlap(self):
        x = torch.tensor([[.75, .25], [.5, .5]]).log().mul(2).requires_grad_()
        y = torch.tensor([[.25, .75], [.25, .75]]).log().mul(2).requires_grad_()
        loss = wtv_sampling_loss(x, y, temperature=2)
        self.assertAlmostEqual(loss.detach().item(), -(.5 + .5 * .75), places=6)
        loss.backward()
        self.assertIsNone(y.grad)
        self.assertTrue(torch.isfinite(x.grad).all())
        self.assertGreater(x.grad[0, 0], 0)
        self.assertEqual(wtv_sampling_loss(x, x).detach().item(), -2)

    def test_numerical_gradients(self):
        x = torch.tensor([[.2, -.3], [.6, .9]], dtype=torch.double, requires_grad=True)
        ids = torch.tensor([1, 0])
        verifier = -x.detach()
        self.assertTrue(torch.autograd.gradcheck(
            lambda z: eal_greedy_surrogate_loss(z, ids, .7), (x,)))
        self.assertTrue(torch.autograd.gradcheck(
            lambda z: wtv_sampling_loss(z, verifier, .7), (x,)))

    def test_auxiliary_survival_and_export(self):
        draft = nn.Linear(3, 3, bias=False)
        nn.init.eye_(draft.weight)
        before = {k: v.clone() for k, v in draft.state_dict().items()}
        head = nn.Linear(3, 1, bias=False)
        nn.init.ones_(head.weight)
        hidden = draft(torch.eye(3))
        loss = vat_aux_head_loss(head, hidden, torch.tensor([2, 1, 3]),
                                 torch.tensor([2, 0, 3]))
        # Last match is unreachable. Labels must be [1, 0, 0].
        self.assertAlmostEqual(loss.detach().item(), math.log1p(math.e) - 1 / 3, places=6)
        loss.backward()
        assert_close(head.weight.grad,
                     (torch.ones(1, 3).sigmoid() - torch.tensor([[1., 0., 0.]])) / 3)
        self.assertTrue(torch.isfinite(draft.weight.grad).all())
        self.assertGreater(draft.weight.grad.abs().sum(), 0)
        assert_close(draft.state_dict(), before)
        exported = nn.Linear(3, 3, bias=False)
        exported.load_state_dict(draft.state_dict(), strict=True)
        assert_close(exported(torch.eye(3)), hidden)

    def test_extreme_logits(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            x = torch.tensor([[10000., -10000.], [-10000., 10000.], [10000., -10000.]],
                             dtype=dtype, requires_grad=True)
            greedy = eal_greedy_surrogate_loss(x, torch.zeros(3, dtype=torch.long), .01)
            sampling = wtv_sampling_loss(x, x[:1].expand_as(x), .01)
            for loss in (greedy, sampling):
                self.assertEqual(loss.detach().item(), -1)
                self.assertTrue(torch.isfinite(torch.autograd.grad(loss, x)[0]).all())

    def test_invalid_inputs(self):
        x = torch.ones(3, 2)
        ids = torch.zeros(3, dtype=torch.long)
        for t in (0, -1, math.nan, math.inf):
            with self.assertRaises(ValueError):
                wtv_sampling_loss(x, x, t)
            with self.assertRaises(ValueError):
                eal_greedy_surrogate_loss(x, ids, t)
        with self.assertRaises(ValueError):
            prefix_survival_weights(torch.empty(0))
        with self.assertRaises(ValueError):
            wtv_sampling_loss(x, x[:1])
        with self.assertRaises(ValueError):
            eal_greedy_surrogate_loss(x, ids[:1])
        with self.assertRaises(ValueError):
            vat_aux_head_loss(nn.Linear(2, 2), x, ids, ids)


if __name__ == "__main__":
    unittest.main()
