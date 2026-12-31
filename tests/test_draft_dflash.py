"""Run with py -3.10 -B tests/test_draft_dflash.py."""
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from draft_dflash import DFlashBlockDrafter, parallel_loss


def tiny(k=4, rank=16):
    return DFlashBlockDrafter(8, 64, hidden=32, n_layers=2, block_size=k,
                              head_rank=rank, heads=4)


class TestDFlash(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        torch.random.default_generator.manual_seed(123)
        self.taps = torch.randn(2, 3, 3, 8)
        self.tokens = torch.randint(64, (2, 3, 9))

    def test_alignment_and_isolation(self):
        for k in (4, 8):
            model = tiny(k)
            for live in (False, True):
                inputs = self.tokens[..., :k + int(live)]
                logits = model(self.taps, inputs, live)
                self.assertEqual(logits.shape, (6, k, 64))
                anchor = inputs[..., int(live)]
                torch.testing.assert_close(logits, model(self.taps, anchor))
                changed = inputs.clone()
                changed[..., int(live) + 1:] = 999  # Must never reach embedding.
                changed[:, 1:] = 0
                taps = self.taps.clone()
                taps[:, 1:] *= -1
                other = model(taps, changed, live)
                torch.testing.assert_close(logits[::3], other[::3])
                self.assertFalse(torch.allclose(logits, model(self.taps, (anchor + 1) % 64)))

    def test_bidirectional_and_tap_gradients(self):
        model = tiny(8)
        taps = self.taps.requires_grad_()
        logits = model(taps, self.tokens[..., 0])
        for pos, opposite in [(0, -1), (-1, 0)]:
            slots, context = torch.autograd.grad(logits[0, pos, 0], (model.slots, taps),
                                                 retain_graph=True)
            self.assertGreater(slots[opposite].norm().item(), 0)
            self.assertTrue((context[0, 0].norm(dim=-1) > 0).all())
            self.assertEqual(context.flatten(0, 1)[1:].count_nonzero().item(), 0)

    def test_combined_loss_backward(self):
        model = tiny()
        logits = model(self.taps, self.tokens)
        scores, ids = torch.randn(2, 3, 4, 64).topk(5)
        loss = parallel_loss(logits, self.tokens[..., 1:5], ids=ids, scores=scores,
                             kl_weight=.7, kl_temp=1.5, fredraft=True, eal_weight=.1)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        for name, p in model.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)

    def test_sizes(self):
        full = tiny(rank=None)
        small = tiny()
        self.assertEqual(full(self.taps, self.tokens).shape, (6, 4, 64))
        sizes = small.sizes()
        self.assertEqual(full.sizes()['params'] - sizes['params'], 64 * 16 - 16 * 32)
        self.assertEqual(sizes['fp16'], 2 * sizes['params'])
        self.assertLess(sizes['mxfp4'], sizes['fp16'])

    def test_memorize(self):
        model = tiny()
        inputs = self.tokens[..., 0]
        targets = self.tokens[..., 1:5]

        def objective():
            return parallel_loss(model(self.taps, inputs), targets)

        initial = objective().detach().item()
        for _ in range(40):
            model.zero_grad(set_to_none=True)
            objective().backward()
            with torch.no_grad():
                for p in model.parameters():
                    p.add_(p.grad, alpha=-0.3)
        self.assertLess(objective().detach().item(), initial * .5)


if __name__ == "__main__":
    unittest.main()
