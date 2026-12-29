"""CPU checks for the standalone Neon blocks. No data downloads required."""
import math
import unittest

import torch
import torch.nn.functional as F

if __package__:
    from .neon_blocks import (BlockPEER, DualModeSuffixKNNPointer, FactorizedEmbedding,
                              GatedDeltaNetLayer, MHCResidual)
else:
    from neon_blocks import (BlockPEER, DualModeSuffixKNNPointer, FactorizedEmbedding,
                             GatedDeltaNetLayer, MHCResidual)


def setUpModule():
    original = torch.get_num_threads()
    unittest.addModuleCleanup(torch.set_num_threads, original)
    torch.set_num_threads(2)


def recurrent(layer, x, ids=None):
    """Literal token-by-token delta rule, independent of the chunk algebra."""
    b, t, d = x.shape
    heads = layer.heads
    size = d // heads
    q, k, v = layer.qkv(x).view(b, t, 3, heads, size).unbind(2)
    q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
    decay, beta = layer.gates(x).chunk(2, -1)
    state = x.new_zeros(b, heads, size, size)
    outputs = []
    for i in range(t):
        if ids is not None:
            state = state.masked_fill(ids[:, i, None, None, None] == 1, 0)
        state = state * torch.sigmoid(-decay[:, i, :, None, None])
        key = k[:, i, :, None, :]
        error = v[:, i, :, None, :] - key @ state
        state = state + beta[:, i, :, None, None].sigmoid() * (key.mT @ error)
        outputs.append((q[:, i, :, None, :] @ state).reshape(b, d))
    return layer.proj(torch.stack(outputs, dim=1))


class NeonTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(177)

    def test_factorization_and_untied_head(self):
        emb = FactorizedEmbedding(128, 8, 24)
        head = torch.nn.Linear(24, 128, bias=False)
        self.assertEqual(sum(p.numel() for p in emb.parameters()), 128 * 8 + 8 * 24)
        self.assertEqual(emb.weight.shape, (128, 8))
        self.assertIsNot(emb.weight, head.weight)
        ids = torch.randint(0, 128, (3, 5))
        torch.testing.assert_close(emb(ids), (emb.weight @ emb.proj.weight.T)[ids])

    @torch.no_grad()
    def test_strict_causality(self):
        # Change only the suffix, including the first unavailable token and EOS.
        ids = torch.randint(2, 32, (2, 21))
        ids[0, [0, 7, 16]] = 1
        h = torch.randn(2, 21, 12)
        logits = torch.randn(2, 21, 32)
        emb = FactorizedEmbedding(32, 6, 12)
        pointer = DualModeSuffixKNNPointer(12, 8, 4)
        delta = GatedDeltaNetLayer(12, 3, 8)
        peer = BlockPEER(12, 8, 4, 2, 2)
        mhc = MHCResidual(12)

        def run(ids, h, logits):
            streams = h.unsqueeze(2) * torch.arange(1, 5)[:, None]
            return dict(embedding=emb(ids), pointer=pointer(logits, h, ids, block_size=6),
                        delta=delta(h, ids), peer=peer(h), mhc=mhc(streams, mhc.read(streams)))

        original = run(ids, h, logits)
        for cut in range(1, ids.size(1)):
            changed = ids.clone()
            changed[:, cut:] = 1
            changed[0, cut] = (ids[0, cut] + 1) % 32
            other_h, other_logits = h.clone(), logits.clone()
            other_h[:, cut:] *= -3
            other_logits[:, cut:] += torch.randn_like(logits[:, cut:])
            for name, result in run(changed, other_h, other_logits).items():
                with self.subTest(module=name, cut=cut):
                    torch.testing.assert_close(result[:, :cut], original[name][:, :cut], atol=0, rtol=0)

    @torch.no_grad()
    def test_pointer_against_literal_suffix_and_copy(self):
        # Multiple competing matches, duplicate values, adjacent EOS and a tail
        # shorter than top-k. Zero hidden states isolate the discrete bonuses.
        ids = torch.tensor([[2, 3, 4, 5, 6, 4, 5, 8, 3, 4, 5, 9, 2, 3, 4, 5, 1, 1, 4, 5]])
        h = torch.zeros(1, ids.size(1), 8)
        logits = torch.randn(1, ids.size(1), 12)
        ptr = DualModeSuffixKNNPointer(8, 4, topk=4)
        ptr.gate.bias.zero_()
        ptr.suffix_gate.bias.zero_()
        ptr.log_recency.zero_()
        actual = ptr(logits, h, ids, block_size=3).exp()[0]
        start = 0
        row = ids[0].tolist()
        for t, token in enumerate(row):
            if token == 1:
                start = t
            distributions = [logits[0, t].softmax(-1)]
            for shift in (1, 0):
                candidates = []
                for j in range(start, t + 1 - shift):
                    matches = sum(row[j-n+1:j+1] == row[t-n+1:t+1]
                                  for n in range(1, min(4, j-start+1) + 1))
                    score = math.log(2) * (shift * matches - math.log1p(t - j))
                    candidates.append((score, row[j + shift]))
                if candidates:
                    best = sorted(candidates, reverse=True)[:ptr.topk]
                    weights = torch.tensor([score for score, _ in best]).softmax(0)
                    mass = torch.zeros(12)
                    for (_, target), weight in zip(best, weights):
                        mass[target] += weight
                    distributions.append(mass)
            torch.testing.assert_close(actual[t], torch.stack(distributions).mean(0))

    def test_pointer_target_only_matches_full_values_and_gradients(self):
        ids = torch.randint(2, 13, (2, 83))
        ids[0, [0, 1, 3, 17]] = 1
        h = torch.randn(2, 83, 16, requires_grad=True)
        logits = torch.randn(2, 83, 19, requires_grad=True)
        targets = torch.randint(0, 19, ids.shape)
        ptr = DualModeSuffixKNNPointer(16)
        full = ptr.log_probs(logits, h, ids, block_size=83)
        torch.testing.assert_close(full.logsumexp(-1), torch.zeros_like(h[..., 0]), atol=1e-6, rtol=0)
        gathered = full.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        direct = ptr.log_probs(logits, h, ids, targets, block_size=13)
        torch.testing.assert_close(direct, gathered)
        inputs = (logits, h, *ptr.parameters())
        for a, b in zip(torch.autograd.grad(-direct.mean(), inputs),
                        torch.autograd.grad(-gathered.mean(), inputs)):
            self.assertTrue(a.isfinite().all())
            torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)

    def test_delta_matches_recurrence(self):
        for chunk, length in [(1, 5), (8, 19), (64, 128), (64, 137)]:
            with self.subTest(chunk=chunk, length=length):
                layer = GatedDeltaNetLayer(16, 2, chunk)
                x = torch.randn(2, length, 16)
                ids = torch.randint(2, 23, (2, length))
                ids[0, [0, chunk - 1, chunk, length - 2]] = 1
                for tokens in (ids, None):
                    torch.testing.assert_close(layer(x, tokens), recurrent(layer, x, tokens),
                                               atol=2e-6, rtol=1e-5)

    def test_delta_recurrent_gradients(self):
        layer = GatedDeltaNetLayer(12, 3, 5).double()
        x = torch.randn(2, 13, 12, dtype=torch.float64, requires_grad=True)
        ids = torch.randint(1, 5, (2, 13))
        params = (x, *layer.parameters())
        a = torch.autograd.grad(layer(x, ids).square().sum(), params)
        b = torch.autograd.grad(recurrent(layer, x, ids).square().sum(), params)
        for actual, expected in zip(a, b):
            torch.testing.assert_close(actual, expected, atol=1e-10, rtol=1e-9)

    @torch.no_grad()
    def test_eos_discards_old_document(self):
        ids = torch.randint(2, 32, (2, 39))
        ids[:, 13] = 1
        x = torch.randn(2, 39, 16)
        logits = torch.randn(2, 39, 32)
        ptr = DualModeSuffixKNNPointer(16)
        delta = GatedDeltaNetLayer(16, 4, 8)
        torch.testing.assert_close(ptr(logits, x, ids)[:, 13:],
                                   ptr(logits[:, 13:], x[:, 13:], ids[:, 13:]))
        torch.testing.assert_close(delta(x, ids)[:, 13:], delta(x[:, 13:], ids[:, 13:]))

    @torch.no_grad()
    def test_peer_exact_product_routing_and_expert_outputs(self):
        layer = BlockPEER(16)
        x = torch.randn(1, 3, 16)
        out, idx = layer(x, return_indices=True)
        self.assertEqual(layer.experts.shape, (4096, 2, 16, 8))
        self.assertEqual(idx.shape, (1, 3, 4, 4))
        q = F.rms_norm(layer.query(x).view(3, 4, 2, 32), (32,), eps=1e-6)
        left, right = (q.unsqueeze(-2) * layer.keys).sum(-1).unbind(2)
        scores = (left[..., :, None] + right[..., None, :]).flatten(-2)
        values, expected = scores.topk(4, dim=-1)
        torch.testing.assert_close(idx[0], expected)
        weights = values.softmax(-1)
        ref = torch.zeros_like(out)
        for t in range(3):
            for head in range(4):
                for rank in range(4):
                    up, down = layer.experts[expected[t, head, rank]]
                    hidden = F.relu(x[0, t] @ up).square()
                    ref[0, t] += weights[t, head, rank] * (hidden @ down.T)
        torch.testing.assert_close(out, ref)

    def test_peer_balancing_is_explicit(self):
        layer = BlockPEER(8, num_keys=4, heads=1, topk=2)
        x = torch.randn(1, 1, 8).expand(1, 7, 8)
        _, indices = layer(x, return_indices=True)
        self.assertTrue((layer.bias == 0).all())
        layer.update_bias(indices, rate=100)
        self.assertTrue((layer.bias[indices] == -100).all())
        new, _ = layer.route(x)
        self.assertTrue((layer.bias[new] == 100).all())

    def test_peer_tiled_backward(self):
        layer = BlockPEER(8, num_keys=4, heads=2, topk=2)
        x = torch.randn(1, 259, 8, requires_grad=True)
        params = (x, *layer.parameters())
        tiled = layer(x)
        separate = torch.cat([layer(chunk) for chunk in x.split(130, dim=1)], 1)
        torch.testing.assert_close(tiled, separate)
        for a, b in zip(torch.autograd.grad(tiled.square().mean(), params),
                        torch.autograd.grad(separate.square().mean(), params)):
            torch.testing.assert_close(a, b)

    def test_mhc_is_doubly_stochastic(self):
        layer = MHCResidual(16)
        self.assertTrue((layer.mixing_matrix().diag() > 0.95).all())
        with torch.no_grad():
            layer.mix_logits.normal_(std=0.5)
        matrix = layer.mixing_matrix()
        self.assertTrue((matrix > 0).all())
        for axis in (0, 1):
            torch.testing.assert_close(matrix.sum(axis), torch.ones(4))
        x = torch.randn(2, 11, 4, 16)
        torch.testing.assert_close(layer(x).sum(2), x.sum(2))

    def test_train_128_then_eval_512(self):
        emb = FactorizedEmbedding(48, 8, 16)
        delta = GatedDeltaNetLayer(16, 2)
        peer = BlockPEER(16, num_keys=8, expert_dim=4, heads=2, topk=2)
        mhc = MHCResidual(16)
        head = torch.nn.Linear(16, 48, bias=False)
        ptr = DualModeSuffixKNNPointer(16)
        modules = torch.nn.ModuleList([emb, delta, peer, mhc, head, ptr])
        ids = torch.randint(2, 48, (2, 513))

        def run(tokens, targets=None):
            h = emb(tokens)
            streams = h.unsqueeze(2).expand(-1, -1, 4, -1)
            streams = mhc(streams, delta(mhc.read(streams), tokens))
            h = mhc.read(streams)
            h = h + peer(h)
            return ptr(head(h), h, tokens, targets)

        optimizer = torch.optim.SGD(modules.parameters(), lr=0.01)
        loss = -run(ids[:, :128], ids[:, 1:129]).mean()
        self.assertTrue(loss.isfinite())
        loss.backward()
        for name, param in modules.named_parameters():
            self.assertIsNotNone(param.grad, name)
            self.assertTrue(param.grad.isfinite().all(), name)
        optimizer.step()
        modules.eval()
        with torch.no_grad():
            prefix = run(ids[:, :128])
            long = run(ids[:, :512])
            self.assertTrue(long.isfinite().all())
            torch.testing.assert_close(prefix, long[:, :128], atol=2e-6, rtol=2e-6)
            changed = ids[:, :512].clone()
            changed[:, 321:] = 1
            torch.testing.assert_close(run(changed)[:, :321], long[:, :321], atol=0, rtol=0)

    @torch.no_grad()
    def test_16k_single_document(self):
        ids = torch.randint(2, 32, (1, 16384))
        x = torch.randn(1, 16384, 16)
        logits = torch.randn(1, 16384, 32)
        delta = GatedDeltaNetLayer(16, 2).eval()
        ptr = DualModeSuffixKNNPointer(16).eval()
        h = delta(x, ids)
        logp = ptr(logits, h, ids)
        self.assertTrue(h.isfinite().all() and logp.isfinite().all())
        torch.testing.assert_close(logp.logsumexp(-1), torch.zeros(1, 16384), atol=1e-6, rtol=0)
        prefix = ptr(logits[:, :129], delta(x[:, :129], ids[:, :129]), ids[:, :129])
        torch.testing.assert_close(logp[:, :129], prefix, atol=2e-6, rtol=2e-6)


if __name__ == "__main__":
    unittest.main()
