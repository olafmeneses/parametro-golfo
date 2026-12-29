"""Offline CPU checks for the immutable corpus prior and paired Cauce scorer."""
import json
import math
import tempfile
import unittest
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import save_file

from . import ngram_prior as ng
from .modeling import CauceNext, CauceNextConfig


def setUpModule():
    global original_threads
    original_threads = torch.get_num_threads()
    torch.set_num_threads(2)


def tearDownModule():
    torch.set_num_threads(original_threads)


class TableTests(unittest.TestCase):
    def test_exact_counts_all_orders_against_independent_reference(self):
        rng = np.random.default_rng(42)
        rows = rng.choice([0, 1, 2, 3, 128, 130, 16383], (360, 12)).tolist() * 3
        rows += [[16383]*5, [16383]*5, [8, 9], [9, 8, 1, 1, 8]]
        expected = defaultdict(Counter)
        for row in rows:
            history = []
            for x, y in zip(row, row[1:]):
                history = [] if x == 1 else history + [x]
                for n in range(1, min(len(history), 4)+1):
                    expected[tuple(history[-n:])][y] += 1
        table = ng.build_causal_ngram_table(iter(rows), max_order=5, topk=3)
        self.assertEqual(table.trained_rows, len(rows))
        self.assertTrue((table.keys[1:] > table.keys[:-1]).all())
        actual = {}
        for i, key in enumerate(table.keys.tolist()):
            history = []
            while key != 1:
                history.insert(0, key % 16384)
                key //= 16384
            a, b = table.offsets[i:i+2].tolist()
            actual[tuple(history)] = (int(table.totals[i]), int(table.distinct[i]),
                                      list(zip(table.ids[a:b].tolist(), table.counts[a:b].tolist())))
        reference = {}
        for history, counts in expected.items():
            kept = sorted(((-c, y) for y, c in counts.items() if c >= 2))
            if kept:
                k = 1 if len(history) == 4 else 3
                reference[history] = (sum(counts.values()), len(counts),
                                      [(y, -c) for c, y in kept[:k]])
        self.assertEqual(actual, reference)

    def test_completed_prefix_only_no_row_seams_or_eos_histories(self):
        def stream():
            for _ in range(2):
                yield [2, 3, 1, 4, 5]
            raise AssertionError("Future row read")

        table = ng.build_causal_ngram_table(islice(stream(), 2))
        self.assertEqual(table.trained_rows, 2)
        self.assertEqual(table.ids.tolist(), [3, 1, 5, 1])
        self.assertEqual(table.counts.tolist(), [2]*4)
        bigram, trigram, fourgram = table.lookup(torch.tensor([[2, 3, 1, 4, 5]]))
        self.assertEqual(bigram[1].sum(-1).tolist(), [[1, 1, 0, 1, 0]])
        self.assertEqual(trigram[1].sum(-1).tolist(), [[0, 1, 0, 0, 0]])
        self.assertFalse(fourgram[1].any())

    def test_future_substitution_reset_and_call_independence(self):
        rows = torch.tensor([[2, 3, 4, 5, 6], [8, 9, 4, 5, 7]]*2)
        table = ng.build_causal_ngram_table(rows, max_order=5)
        before = {k: v.clone() for k, v in table.state_dict().items()}
        x = torch.tensor([[2, 3, 4, 5, 1, 4, 5], [8, 9, 4, 5, 1, 4, 5]])
        full = table.lookup(x)
        changed = x.clone()
        changed[:, 4:] = 0
        for a, b, c, d in zip(full, table.lookup(changed), table.lookup(x.flip(0)),
                              table.lookup(x[:, 4:])):
            for value, alt, rev, fresh in zip(a, b, c, d):
                self.assertTrue(value[:, :4].equal(alt[:, :4]))
                self.assertTrue(value.equal(rev.flip(0)))
                self.assertTrue(value[:, 4:].equal(fresh))
        self.assertEqual(full[-1][0][:, 3].tolist(), [[6], [7]])
        for name, value in table.state_dict().items():
            self.assertTrue(value.equal(before[name]))

    def test_top_eight_discount_ties_and_single_proposal(self):
        rows = [[2, 3, 4, 5, t] for t in reversed(range(6, 16)) for _ in range(2)]
        rows += [[2, 3, 4, 5, 15], [2, 3, 4, 5, 16], [6, 7, 8, 9, 10]]
        table = ng.build_causal_ngram_table(rows, max_order=5)
        proposals = table.lookup(torch.tensor([[2, 3, 4, 5], [6, 7, 8, 9]]))
        for ids, prob in proposals[:-1]:
            self.assertEqual(ids[0, -1].tolist(), [15, 6, 7, 8, 9, 10, 11, 12])
            mass = torch.tensor([2.25] + [1.25]*7)
            torch.testing.assert_close(prob[0, -1], mass / mass.sum())
            self.assertTrue((prob >= 0).all())
            self.assertTrue((prob.sum(-1) <= 1 + 1e-6).all())
        self.assertEqual(proposals[-1][0][0, -1].tolist(), [15])
        self.assertEqual(proposals[-1][1][:, -1].tolist(), [[1.], [0.]])
        single = ng.build_causal_ngram_table([[2, 3, 4, 5, 6]], max_order=5, min_count=1)
        self.assertEqual(single.ids.numel(), 4 + 3 + 2)  # Order five still requires two occurrences.

    def test_roundtrip_exact_and_deterministic_cap(self):
        rows = [[i, i+1, 2, 3, 4] for i in range(2, 202)] * 2 + [[200, 201]]*10
        with tempfile.TemporaryDirectory() as tmp:
            for budget in (4096, 4096+24*7, ng.MAX_BYTES):
                table = ng.build_causal_ngram_table(rows, max_order=5, topk=3, max_bytes=budget)
                path = Path(tmp)/"prior.safetensors"
                table.save(path)
                self.assertLessEqual(path.stat().st_size, budget)
                restored = ng.CausalNGramTable.load(path)
                self.assertEqual((restored.trained_rows, restored.max_order, restored.topk,
                                  restored.min_count), (len(rows), 5, 3, 2))
                for key, value in table.state_dict().items():
                    other = restored.state_dict()[key]
                    self.assertEqual(value.dtype, other.dtype)
                    self.assertTrue(value.equal(other))
                if budget == 4096:
                    self.assertEqual(len(table.keys), 0)
                elif budget < ng.MAX_BYTES:
                    self.assertIn(16384+200, table.keys.tolist())
                    self.assertIn(16384+2, table.keys.tolist())
                    self.assertLessEqual(len(table.keys), 7)
                query = torch.tensor([[200, 201, 2, 3]])
                torch.testing.assert_close(table.lookup(query), restored.lookup(query), rtol=0, atol=0)

    def test_invalid_prefix_and_policy(self):
        for rows in ([[0, -1]], [[16384, 1]], [[1.5, 2]], [[3]]):
            with self.assertRaises(ValueError):
                ng.build_causal_ngram_table(rows)
        for kw in (dict(max_order=6), dict(min_count=0), dict(topk=0), dict(max_bytes=1)):
            with self.assertRaises(ValueError):
                ng.build_causal_ngram_table([], **kw)


class GateTests(unittest.TestCase):
    def test_cascade_matches_manual_mixture_and_sparse_gradients(self):
        torch.manual_seed(31)
        gate = ng.CausalNGramGate(6, 5)
        with torch.no_grad():
            gate.linear.weight.normal_(0, .3)
            gate.linear.bias.zero_()
        table = ng.build_causal_ngram_table([[2, 3, 4, 5, 0], [3, 4, 5, 6]]*2, 5)
        x = torch.tensor([[2, 3, 4, 5, 1, 4, 5, 7]])
        y = torch.tensor([[3, 4, 5, 0, 2, 0, 6, 5]])
        proposals = table.lookup(x)
        hidden = torch.randn(1, 8, 6, requires_grad=True)
        logits = torch.randn(1, 8, 9, requires_grad=True)
        base = logits.log_softmax(-1)
        dense = gate(hidden, base, proposals)
        self.assertTrue(torch.isfinite(dense).all())
        torch.testing.assert_close(dense.exp().sum(-1), torch.ones_like(x).float())
        self.assertTrue(dense[:, [4, 7]].equal(base[:, [4, 7]]))
        manual = base.exp()
        for g, (ids, prob) in zip(gate.linear(hidden).sigmoid().unbind(-1), proposals):
            q = torch.zeros_like(base).scatter_add_(-1, ids, prob)
            g = (g * prob.sum(-1).gt(0)).unsqueeze(-1)
            manual = (1-g)*manual + g*q
        torch.testing.assert_close(dense.exp(), manual)

        def select(lp):
            return lp.gather(-1, y[..., None]).squeeze(-1)

        sparse = gate(hidden, select(base), proposals, targets=y)
        torch.testing.assert_close(sparse, select(dense))
        params = (hidden, logits, *gate.parameters())
        grad = torch.autograd.grad(sparse.sum(), params, retain_graph=True)
        torch.testing.assert_close(grad, torch.autograd.grad(select(dense).sum(), params))
        for g in grad:
            self.assertTrue(torch.isfinite(g).all())
            self.assertGreater(g.abs().sum().item(), 0)

    def test_empty_snapshot_and_extreme_gate_logits(self):
        gate = ng.CausalNGramGate(2)
        x = torch.tensor([[5, 6, 7]])
        h = torch.zeros(1, 3, 2)
        base = torch.zeros(1, 3, 8).log_softmax(-1)
        empty = ng.build_causal_ngram_table([])
        self.assertTrue(gate(h, base, empty.lookup(x)).equal(base))
        table = ng.build_causal_ngram_table([[5, 6, 7, 2]]*2)
        with torch.no_grad():
            gate.linear.bias.fill_(1000.)
        mixed = gate(h, base, table.lookup(x))
        self.assertTrue(mixed.isfinite().all())
        torch.testing.assert_close(mixed.exp().sum(-1), torch.ones(1, 3))
        self.assertEqual(mixed[0, -1].argmax().item(), 2)
        self.assertLess(6 * sum(p.numel() for p in ng.CausalNGramGate(512, 5).parameters())
                        * 1_000_000_000, 3e17 * .0001)


class ProxyTests(unittest.TestCase):
    @torch.inference_mode()
    def test_paired_bits_match_independent_unpadded_documents(self):
        torch.manual_seed(8)
        rows = torch.tensor([[2, 3, 1, 4, 5, 6, 1, 1], [1, 4, 5, 6, 2, 3, 4, 1]])
        table = ng.build_causal_ngram_table(rows.repeat(2, 1))
        gate = ng.CausalNGramGate(64)
        gate.linear.weight.normal_(0, .1)
        for kwargs in (dict(suffix_gate=True), dict(pointer="dual_knn")):
            model = CauceNext(CauceNextConfig(width=64, layers=1, ffn=64,
                                             vocab_size=16, **kwargs)).eval()
            expected = torch.zeros(2, 2, dtype=torch.float64)
            for i, docs in enumerate(([[2, 3, 1], [1, 4, 5, 6, 1], [1, 1]], [rows[1].tolist()])):
                for doc in docs:
                    x = torch.tensor([doc[:-1]])
                    y = torch.tensor([doc[1:]])
                    lp = model(x).logits
                    h = model.features(x)[0]
                    mixed = gate(h, lp, table.lookup(x))
                    for j, scores in enumerate((lp, mixed)):
                        expected[i, j] -= scores.gather(-1, y[..., None]).double().sum()/math.log(2)
            actual = ng._paired_bits(model, gate, table, rows, batch_size=3)
            torch.testing.assert_close(actual, expected, rtol=1e-6, atol=1e-6)
            self.assertFalse(model.pointer._forward_pre_hooks)

    def test_offline_checkpoint_reload_weights_and_paired_delta(self):
        torch.manual_seed(22)
        table = ng.build_causal_ngram_table([[2, 3, 4, 5]]*2)
        model = CauceNext(CauceNextConfig(width=64, layers=1, ffn=64, vocab_size=16)).eval()
        rows = torch.tensor([[2, 3, 4, 5]*250+[i] for i in range(4)])
        langs = torch.arange(4)
        with tempfile.TemporaryDirectory() as tmp, patch.object(ng, "PROXY", (100000, 100004)):
            path = Path(tmp)
            model.save_pretrained(path)
            (path/"proxy_eval.json").write_text(json.dumps({"trained_rows": 2}))
            initial = ng.eval_ngram_boost(path, table, rows)
            self.assertEqual(initial["gate"], "fixed_sigmoid_minus4")
            gate = ng.CausalNGramGate(64)
            with torch.no_grad():
                gate.linear.bias.fill_(-1.)
            save_file(gate.state_dict(), path/"ngram_gate.safetensors")
            result = ng.eval_ngram_boost(path, table, (rows, langs))
            self.assertEqual(result["tokens"], 4000)
            self.assertEqual(result["gate"], "checkpoint")
            delta = result["delta_bits_per_token"]
            self.assertAlmostEqual(delta, result["base_bits_per_token"]-result["mixed_bits_per_token"])
            es, ca, gl, eu = result["delta_by_language"].values()
            self.assertAlmostEqual(delta, .4*es + .2*(ca+gl+eu))
            self.assertGreater(delta, initial["delta_bits_per_token"])

    def test_rejects_stale_snapshot_overlap_and_incomplete_window(self):
        table = ng.build_causal_ngram_table([[2, 3]])
        with tempfile.TemporaryDirectory() as tmp:
            info = Path(tmp)/"proxy_eval.json"
            for trained in (2, 100001):
                info.write_text(json.dumps({"trained_rows": trained}))
                cursor = 1 if trained == 2 else trained
                with patch.object(table, "trained_rows", cursor), self.assertRaisesRegex(ValueError, "prefix"):
                    ng.eval_ngram_boost(tmp, table, [])
            info.write_text(json.dumps({"trained_rows": 1}))
            with self.assertRaisesRegex(ValueError, "complete"):
                ng.eval_ngram_boost(tmp, table, [[1, 2, 3]])


if __name__ == "__main__":
    unittest.main()
