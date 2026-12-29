"""Offline regression tests. Run with python -m unittest experimentos.test_experimentos -v."""
import hashlib
import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from functools import partial
from pathlib import Path
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

if __package__:
    from . import perf, train
    from .budget import LIMIT, budget
    from .modeling import TOKENIZER_SHA, CauceNext, CauceNextConfig, addresses, suffix_matches
    from .optim import Optim, ema_alpha, polar, tiled_polar
else:
    import perf
    import train
    from budget import LIMIT, budget
    from modeling import TOKENIZER_SHA, CauceNext, CauceNextConfig, addresses, suffix_matches
    from optim import Optim, ema_alpha, polar, tiled_polar


def setUpModule():
    global original_threads
    original_threads = torch.get_num_threads()
    torch.set_num_threads(2)


def tearDownModule():
    torch.set_num_threads(original_threads)


def tiny(**overrides):
    torch.manual_seed(101)
    return CauceNext(CauceNextConfig(**(dict(width=64, layers=2, ffn=128) | overrides)))


class PerfTests(unittest.TestCase):
    def test_chunk_ce_and_gradients(self):
        torch.manual_seed(101)
        logits = torch.randn(2, 7, 32, dtype=torch.bfloat16, requires_grad=True)
        y = torch.randint(0, 32, (2, 8))[:, 1:]
        expected = F.cross_entropy(logits.flatten(0, 1).float(), y.flatten(), reduction="none")
        actual = perf.chunk_ce(logits, y, chunk=5)
        weights = torch.randn_like(expected)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(torch.autograd.grad(actual, logits, weights),
                                   torch.autograd.grad(expected, logits, weights), rtol=0, atol=0)
        with self.assertRaises(ValueError):
            perf.chunk_ce(logits, y[:, :-1])

    def test_chunked_token_nll_and_weighted_objective(self):
        net = tiny(vocab_size=32, moe="shared_topk")
        ids = torch.tensor([[1, 3, 5, 3, 1, 7, 7], [5, 4, 1, 1, 4, 5, 3]])
        x, y = ids[:, :-1], ids[:, 1:]
        weights = torch.tensor([[4/7], [2.]])
        params = (net.head.weight, net.pointer.weight, net.gate.weight, net.layers[1].router.weight)
        ce_fn = partial(perf.chunk_ce, chunk=5)
        nll, balance = net.token_nll(x, y)
        chunked, _ = net.token_nll(x, y, ce_fn=ce_fn)
        torch.testing.assert_close(chunked, nll, rtol=0, atol=0)
        expected = (nll * weights).mean() + .001*balance
        actual = net.objective(x, y, weights, ce_fn=ce_fn)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        torch.testing.assert_close(torch.autograd.grad(actual, params), torch.autograd.grad(expected, params),
                                   rtol=0, atol=0)

    def test_inductor_cache_respects_override(self):
        key = "TORCHINDUCTOR_CACHE_DIR"
        with patch.dict(os.environ):
            os.environ.pop(key, None)
            perf.configure_inductor_cache()
            self.assertEqual(Path(os.environ[key]), perf.ROOT/"resultados/cache/perf_inductor")
            os.environ[key] = "/custom/cache"
            perf.configure_inductor_cache()
            self.assertEqual(os.environ[key], "/custom/cache")

    def test_chunk_ce_option(self):
        parser = train.parser()
        self.assertEqual(parser.parse_args([]).chunk_ce, 0)
        self.assertEqual(parser.parse_args(["--chunk-ce", "2500"]).chunk_ce, 2500)
        with self.assertRaisesRegex(ValueError, "--chunk-ce"):
            train.train(parser.parse_args(["--device", "cpu", "--chunk-ce", "-1", "--dry-run"]))


class ModelTests(unittest.TestCase):
    def test_modes(self):
        for options in ({}, dict(lexical="two_bank_bigram", moe="shared_top1"),
                        dict(lexical="two_bank_bi_tri", moe="shared_topk", experts=32, topk=4,
                             context=2000, value_residual=True, qk_group=1)):
            with self.subTest(**options), tempfile.TemporaryDirectory() as folder:
                net = tiny(**options)
                ids = torch.tensor([[1, 3, 5, 3, 1, 7, 9, 8], [5, 4, 1, 1, 4, 5, 3, 2]])
                x, y = ids[:, :-1], ids[:, 1:]
                nll, penalty = net.token_nll(x, y)
                prediction = net(ids, labels=ids)
                torch.testing.assert_close(prediction.loss, nll.mean())
                loss = net.objective(x, y)
                torch.testing.assert_close(loss, nll.mean() + .001*penalty)
                loss.backward()
                self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters()))
                if options.get("value_residual"):
                    self.assertEqual(net.layers[1].v_gate.count_nonzero(), 0)
                    self.assertGreater(net.layers[1].v_gate.grad.abs().sum(), 0)
                Optim(net, tile=32).step(0, 20000)
                net.eval()
                with torch.no_grad():
                    logits = net(ids).logits
                    torch.testing.assert_close(logits.exp().sum(-1), torch.ones_like(ids, dtype=torch.float))
                    changed = ids.clone()
                    changed[0, 5:] += 17
                    changed[1] += 7
                    torch.testing.assert_close(logits[0, :5], net(changed).logits[0, :5])
                    torch.testing.assert_close(logits[:1, :5], net(ids[:1, :5]).logits)
                    copy = net.distributions(ids)[1]
                    self.assertEqual(copy.triu(1).count_nonzero(), 0)
                    self.assertEqual(copy[0, 4:, :4].count_nonzero(), 0)
                    net.save_hf(folder)
                    self.assertFalse((Path(folder)/"perf.py").exists())
                    self.assertEqual(hashlib.sha256((Path(folder)/"tokenizer.json").read_bytes()).hexdigest(),
                                     TOKENIZER_SHA)
                    self.assertEqual(AutoTokenizer.from_pretrained(folder).eos_token_id, 1)
                    loaded = AutoModelForCausalLM.from_pretrained(folder, trust_remote_code=True)
                    self.assertEqual(loaded.config.context, net.config.context)
                    torch.testing.assert_close(loaded(ids).logits, logits)

    def test_full_context_and_eos(self):
        net = tiny(context=2000, vocab_size=32, value_residual=True)
        ids = torch.randint(2, 32, (1, 2000))
        ids[0, 1000] = 1
        net.objective(ids, ids.roll(-1, 1)).backward()
        with torch.no_grad():
            copy = net.distributions(ids)[1]
            self.assertEqual(copy[0, 1000:, :1000].count_nonzero(), 0)
        a = torch.tensor([[7, 8, 1, 4, 8], [8, 4, 1, 4, 8]])
        for bank in addresses(a, "two_bank_bi_tri"):
            torch.testing.assert_close(bank[0, 2:], bank[1, 2:])

    def test_sparse_vs_all_experts(self):
        for mode, k in (("shared_top1", 1), ("shared_topk", 2), ("shared_topk", 4)):
            block = tiny(moe=mode, experts=8, topk=k).layers[1]
            for x in (torch.ones(2, 9, 64), torch.randn(2, 9, 64)):
                all_experts = torch.stack([b(a(x).relu().square()) for a, b in zip(block.expand, block.reduce)], 2)
                vals, ids = block.router(x).topk(k)
                selected = all_experts.gather(2, ids[..., None].expand(-1, -1, -1, 64))
                weights = 2*vals.sigmoid() if k == 1 else vals.softmax(-1)
                torch.testing.assert_close(block.route(x)[0], (selected*weights[..., None]).sum(2))


class MoonshotTests(unittest.TestCase):
    def test_hash_banks_and_reset(self):
        net = tiny(lexical="four_bank", layers=9)
        self.assertEqual(sum(p.numel() for p in net.pairs.parameters()), 65536*64)
        self.assertEqual(list(net.reinject), ["4", "8"])
        self.assertTrue(all(g.weight.count_nonzero() == 0 for g in net.reinject.values()))
        ids = torch.tensor([[16383, 200, 400, 900, 1, 5, 6, 7], [5, 6, 7, 9, 1, 5, 6, 7]])
        banks = addresses(ids, "four_bank")
        self.assertEqual(len(banks), 4)
        for i, (bank, order) in enumerate(zip(banks, (2, 2, 3, 4))):
            torch.testing.assert_close(bank[0, 4:], bank[1, 4:])
            torch.testing.assert_close(bank[:, :4], addresses(ids[:, :4], "four_bank")[i])
            # Independent unsigned reference, including overflow in the finalizer.
            key = 0
            for token in ids[0, 4-order:4].tolist():
                key = key*16384 + token
            key ^= 101+i
            key = (key ^ (key >> 30)) * 0xbf58476d1ce4e5b9 % 2**64
            key = (key ^ (key >> 27)) * 0x94d049bb133111eb % 2**64
            self.assertEqual(bank[0, 3].item(), (key ^ (key >> 31)) >> 48)

    def test_suffix_matches_online_reference(self):
        # Include overlaps, disagreement, a third occurrence, long repeats and EOS.
        ids = torch.tensor([[2, 3, 4, 2, 3, 5, 2, 3, 4, 2, 3, 4, 1, 2, 3, 4],
                            [6]*10 + [1, 1, 6, 6, 6, 6]])
        actual = torch.stack(suffix_matches(ids, 32), -1)
        for i, row in enumerate(ids.tolist()):
            history, prefix = {}, []
            for t, token in enumerate(row):
                if token == 1:
                    history, prefix = {}, []
                else:
                    for n in range(2, min(6, len(prefix)) + 1):
                        history.setdefault(tuple(prefix[-n:]), []).append(t)
                    prefix.append(token)
                expected = [0, -1, -1]
                for n in range(2, min(6, len(prefix)) + 1):
                    matches = history.get(tuple(prefix[-n:]), [])
                    if matches:
                        expected = [n, matches[-1], matches[-2] if len(matches) > 1 else -1]
                self.assertEqual(actual[i, t].tolist(), expected)

    def test_suffix_mixture_and_prefix(self):
        net = tiny(lexical="four_bank", suffix_gate=True, layers=9, vocab_size=32)
        ids = torch.tensor([[2, 3, 4, 2, 3, 5, 2, 3, 4, 1, 2, 3, 5]])
        _, copy, gate = net.distributions(ids)
        score, proposed = net.suffix(ids, copy, gate)
        self.assertEqual(score[0, 7].item(), -4)
        self.assertEqual(proposed[0, 7].tolist(), [5, 4])
        self.assertTrue(score[0, :4].isneginf().all() and score[0, 9:].isneginf().all())
        labels = ids.roll(-1, 1)
        nll, _ = net.token_nll(ids, labels)
        nll.mean().backward()
        self.assertGreater(net.suffix.linear.weight.grad.abs().sum(), 0)
        self.assertTrue(all(g.weight.grad.abs().sum() > 0 for g in net.reinject.values()))
        with torch.no_grad():
            # Exercise learned feature weights, including pointer statistics.
            net.suffix.linear.weight.normal_()
            for g in net.reinject.values():
                g.weight.normal_()
            logits = net(ids).logits
            for target in (labels, torch.full_like(ids, 9)):
                nll, _ = net.token_nll(ids, target)
                torch.testing.assert_close(nll, -logits.gather(-1, target[..., None]).squeeze(-1))
            for t in (1, 5, 8, 12):
                torch.testing.assert_close(net(ids[:, :t]).logits, logits[:, :t])
                changed = ids.clone()
                changed[:, t:] = 3
                torch.testing.assert_close(net(changed).logits[:, :t], logits[:, :t])

    def test_packed_dispatch_and_optimizer(self):
        net = tiny(moe="shared_topk", experts=64, topk=4, expert_width=128, ffn=640, layers=4)
        self.assertEqual([i for i, b in enumerate(net.layers, 1) if b.router is not None], [2, 3])
        block = net.layers[1]
        opt = Optim(net, tile=64)
        adam = {id(p): (g["peak"], g["weight_decay"]) for g in opt.adam.param_groups for p in g["params"]}
        for p in (block.expand, block.reduce, block.router.weight):
            self.assertEqual(adam[id(p)], (.0014, .1))
        self.assertNotIn(id(block.up.weight), adam)
        for x in (torch.randn(2, 7, 64), torch.ones(2, 7, 64)):
            # Full reference evaluates even empty experts, dispatch should agree exactly.
            hidden = torch.einsum("btd,efd->btef", x, block.expand).relu().square()
            dense = torch.einsum("btef,edf->bted", hidden, block.reduce)
            scores, idx = block.router(x).topk(4)
            selected = dense.gather(2, idx.unsqueeze(-1).expand(-1, -1, -1, 64))
            expected = (selected * scores.softmax(-1).unsqueeze(-1)).sum(2)
            torch.testing.assert_close(block.route(x)[0], expected)

    @torch.no_grad()
    def test_hybrid_attention_and_global_pointer(self):
        net = tiny(context=2000, layers=3, local_window=512, global_every=3, vocab_size=32)
        self.assertEqual([b.window for b in net.layers], [512, 512, 0])
        ids = torch.randint(2, 32, (1, 2000))
        ids[0, 1800] = 1
        sdpa = torch.nn.functional.scaled_dot_product_attention
        with patch("torch.nn.functional.scaled_dot_product_attention", wraps=sdpa) as calls:
            copy = net.distributions(ids)[1]
        self.assertEqual([call.args[0].size(2) for call in calls.call_args_list], [512, 512, 512, 464]*2+[2000])
        self.assertTrue(all(call.kwargs == {"is_causal": True} for call in calls.call_args_list))
        self.assertGreater(copy[0, 1799, 0], 0)
        self.assertEqual(copy[0, 1800:, :1800].count_nonzero(), 0)
        self.assertEqual(copy.triu(1).count_nonzero(), 0)
        logits = net(ids).logits
        for t in (512, 1000, 1537):
            changed = ids.clone()
            changed[:, t:] = 1
            torch.testing.assert_close(net(changed).logits[:, :t], logits[:, :t])
            torch.testing.assert_close(net(ids[:, :t]).logits, logits[:, :t])

    def test_combined_backward_and_hf(self):
        net = tiny(context=2000, layers=3, local_window=512, global_every=3, lexical="four_bank",
                   suffix_gate=True, moe="shared_topk", experts=64, topk=4, expert_width=112,
                   ffn=512, vocab_size=32)
        ids = torch.randint(2, 12, (1, 2000))
        ids[:, :12] = torch.tensor([2, 3, 4]*4)
        x, y = ids[:, :-1], ids[:, 1:]
        nll, penalty = net.token_nll(x, y)
        (nll.mean() + .001*penalty).backward()
        self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters()))
        opt = Optim(net, batch=24, tile=64)
        with torch.no_grad(), tempfile.TemporaryDirectory() as folder:
            torch.testing.assert_close(net(ids, labels=ids).loss, nll.mean())
            opt.step(0, 40000)
            logits = net.eval()(ids).logits
            torch.testing.assert_close(logits.exp().sum(-1), torch.ones_like(ids, dtype=torch.float))
            torch.testing.assert_close(net(ids[:, :1100]).logits, logits[:, :1100])
            net.save_hf(folder, opt.ema)
            loaded = AutoModelForCausalLM.from_pretrained(folder, trust_remote_code=True, local_files_only=True)
            self.assertEqual(loaded.config.max_position_embeddings, 2000)
            self.assertEqual(loaded.config.local_window, 512)
            torch.testing.assert_close(loaded(ids).logits, logits)

    def test_hybrid_training_seams(self):
        rows = torch.full((12, 1001), 3)
        metadata = torch.zeros(12, 2, dtype=torch.long)
        metadata[3, 0] = 1  # language
        metadata[5, 1] = 1  # source
        rows[7, 0] = 4     # unrelated row
        rows[8, -1] = rows[9, 0] = 1  # EOS, even though IDs agree
        spans = list(train.windows(rows, metadata, 6, 2000))
        self.assertEqual(spans, [(slice(0, 2), 2000), (slice(2, 6), 1000),
                                 (slice(6, 10), 1000), (slice(10, 12), 2000)])
        targets = torch.cat([train.pack(rows[s], t)[1].reshape(-1, 1000) for s, t in spans])
        torch.testing.assert_close(targets, rows[:, 1:])

    def test_dry_runs(self):
        lexical = "--lexical four_bank --suffix-gate"
        hybrid = "--ctx 2000 --local-window 512 --global-every 4"
        moe = "--moe shared_topk --experts 64 --topk 4 --tile 64 --expert-width "
        base = "--device cpu --dry-run --width 512 --batch 24 --micro 4 --steps 40000 "
        for memory, context, width in ((True, False, 0), (False, True, 0), (False, False, 112),
                                       (False, False, 128), (True, True, 112), (True, True, 128)):
            flags = " ".join((lexical if memory else "", hybrid if context else "", moe+str(width) if width else ""))
            with self.subTest(flags=flags), redirect_stdout(io.StringIO()) as output:
                train.train(train.parser().parse_args((base + flags).split()))
                plan = json.loads(output.getvalue())
                self.assertEqual(plan["tokens"], 960_000_000)
                parts = plan["per_step"]
                active = 50_995_552 + (2*512 + 9 if memory else 0)
                if width:
                    active += 8*512*64
                    self.assertEqual(plan["parameters"], active + 8*2*512*width*(64-4))
                    self.assertEqual(parts["combine"], 6*8*3*512*24000)
                self.assertEqual(plan["flops_6ad"], 6*active*plan["tokens"])
                self.assertEqual(plan["expanded"], sum(parts.values())*40000)
                self.assertLessEqual(max(plan["flops_6ad"], plan["expanded"]), LIMIT)
                if context:
                    pairs = 9*(3*512*513 + 464*465) + 3*2000*2001
                    self.assertEqual(parts["attention"], 6*512*12*pairs)
                    self.assertEqual(parts["pointer"], 6*64*2000*24000)
        with self.assertRaisesRegex(ValueError, "Outside budget"):
            train.train(train.parser().parse_args((base + "--ctx 2000").split()))


class AccountingTests(unittest.TestCase):
    def plan(self, steps=None, tile=0, **kwargs):
        with torch.device("meta"):
            net = CauceNext(CauceNextConfig(**kwargs))
            return budget(net, Optim(net, tile=tile), steps)

    def test_published_controls_and_cuts(self):
        for mode, n, active, expanded in (("none", 97989712, 97989712, 296878173974720000),
                                          ("shared_top1", 119831632, 93289552, 293831834390720000)):
            p = self.plan(moe=mode)
            self.assertEqual((p["parameters"], p["active"], p["expanded"]), (n, active, expanded))
            self.assertEqual(p["flops_6ad"], 6*active*500000000)
            self.assertEqual([x["step"] for x in p["cuts"].values()], [2000, 5000, 10000, 15000, 20000])
        for width, steps in ((640, 27000), (576, 32400), (512, 38400)):
            self.assertEqual(self.plan(width=width)["steps"], steps)

    def test_both_guards(self):
        for width, key in ((768, "expanded"), (512, "flops_6ad")):
            p = self.plan(width=width)
            maximum = p["max_steps"]
            self.assertLessEqual(max(self.plan(maximum, width=width)[k] for k in ("expanded", "flops_6ad")), LIMIT)
            self.assertGreater(p[key]//p["steps"]*(maximum+1), LIMIT)
            with self.assertRaises(ValueError):
                self.plan(maximum+1, width=width)
        with self.assertRaises(ValueError):
            self.plan(80001, width=64, layers=2)

    def test_tiling_and_split(self):
        x = torch.randn(2, 15, 11)
        expected = torch.cat([polar(t) for t in x.split(4, dim=-1)], dim=-1)
        torch.testing.assert_close(tiled_polar(x, 4), expected)
        p = self.plan(width=640, qk_group=5, tile=192)
        self.assertLess(p["per_step"]["muon"], self.plan(width=640)["per_step"]["muon"])
        self.assertAlmostEqual(ema_alpha(1000, 50, True), 1-.995**2)
        self.assertEqual(ema_alpha(2, 25), .5)


class StreamTests(unittest.TestCase):
    def test_cache_fallback_and_invalid_manifest(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(perf, "CACHE", Path(folder)/"cache"),
            patch.object(train, "batches") as parquet,
        ):
            with self.assertRaises(FileNotFoundError):
                next(perf.mapped_batches(0, 2, 2))
            self.assertIs(train.training_batches(0, 2, 2), parquet.return_value)
            parquet.assert_called_once_with(0, 2, 2)
            perf.CACHE.mkdir()
            end = 2*perf.ROWS + 2
            self.assertIs(train.training_batches(end-4, end, 2), parquet.return_value)
            parquet.assert_called_with(end-4, end, 2)
            parquet.reset_mock()
            with self.assertRaises(FileNotFoundError):
                next(train.training_batches(0, 2, 2))
            for manifest in ("{", "{}", json.dumps(dict(perf.SPEC, revision="wrong"))):
                (perf.CACHE/"manifest.json").write_text(manifest)
                with self.assertRaises(ValueError):
                    next(train.training_batches(0, 2, 2))
            (perf.CACHE/"manifest.json").write_text(json.dumps(perf.SPEC))
            with self.assertRaises(FileNotFoundError):
                next(train.training_batches(0, 2, 2))
            parquet.assert_not_called()

    def test_mapped_batches_and_binary_sizes(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(perf, "CACHE", Path(folder)),
            patch.dict(perf.SPEC, rows=6),
        ):
            (perf.CACHE/"manifest.json").write_text(json.dumps(perf.SPEC))
            rows = torch.arange(6*1001, dtype=torch.int32).view(6, 1001)
            langs = torch.arange(6) % 4
            tokens, lang = perf.CACHE/"tokens.bin", perf.CACHE/"lang.bin"
            rows.numpy().astype("<u2").tofile(tokens)
            langs.numpy().astype("u1").tofile(lang)
            batches = list(train.training_batches(2, 6, 2))
            self.assertEqual([offset for offset, _, _ in batches], [2, 4])
            torch.testing.assert_close(torch.cat([x for _, x, _ in batches]), rows[2:])
            torch.testing.assert_close(torch.cat([codes for _, _, codes in batches]), langs[2:])
            for path, delta in ((tokens, -1), (lang, 1)):
                original = path.read_bytes()
                path.write_bytes(original[:-1] if delta < 0 else original + b"x")
                with self.assertRaisesRegex(ValueError, "Truncated or oversized"):
                    next(train.training_batches(0, 2, 2))
                path.write_bytes(original)

    def test_packing_and_weighting(self):
        rows = torch.arange(4004).view(4, 1001)
        x, y = train.pack(rows, 2000)
        torch.testing.assert_close(x.view(4, 1000), rows[:, :-1])
        torch.testing.assert_close(y.view(4, 1000), rows[:, 1:])
        self.assertEqual(y[0, 999], 1000)
        self.assertEqual(x[0, 1000], 1001)
        langs = torch.arange(4)
        self.assertIsNone(train.loss_weights(langs, 0, 1000))
        for strength in (.5, 1.):
            w = train.loss_weights(langs, strength, 2000).view(4, 1000)
            expected = 1 + strength*(torch.tensor([4/7, 2., 2., 2.])-1)
            torch.testing.assert_close(w, expected[:, None].expand_as(w))

    def test_batch_across_shards(self):
        import pyarrow as pa
        import pyarrow.parquet as pq

        with tempfile.TemporaryDirectory() as folder:
            shards = []
            for index in range(4):
                path = Path(folder)/f"{index}.parquet"
                rows = [[i]*1001 for i in range(5*index, 5*index+5)]
                pq.write_table(pa.table(dict(tokens=rows, lang=["eu"]*5)), path, row_group_size=3)
                shards.append(pq.ParquetFile(path))
            with patch.object(train, "SHARD_ROWS", 5), patch.object(train, "shard", side_effect=shards.__getitem__):
                batches = list(train.batches(2, 20, 6))
                self.assertEqual([i for i, _, _ in batches], [2, 8, 14])
                self.assertEqual(torch.cat([x[:, 0] for _, x, _ in batches]).tolist(), list(range(2, 20)))

    def test_resume_and_reject_wrong_offset(self):
        net = tiny(qk_group=1, width=128)
        opt = Optim(net, tile=48)
        ids = torch.tensor([[1, 4, 3, 2, 9]])

        def update(model, optimizer, i):
            model.zero_grad(set_to_none=True)
            model.objective(ids[:, :-1], ids[:, 1:]).backward()
            optimizer.step(i, 20000)

        with tempfile.TemporaryDirectory() as folder:
            out = Path(folder)
            update(net, opt, 0)
            recipe = dict(plan=dict(steps=20000))
            saved = dict(recipe=recipe, model=net.state_dict(), optim=opt.state_dict(), step=1,
                         next_row=25, elapsed=1.)
            torch.save(saved, out/"resume.pt")
            (out/"log.jsonl").write_text(json.dumps(dict(step=1, next_row=25)))
            other = tiny(qk_group=1, width=128)
            second = Optim(other, tile=48)
            self.assertEqual(train.restore(out, recipe, other, second), (1, 1.))
            update(net, opt, 1)
            update(other, second, 1)
            torch.testing.assert_close(other.state_dict(), net.state_dict(), rtol=0, atol=0)
            torch.testing.assert_close(second.ema, opt.ema, rtol=0, atol=0)
            torch.save(dict(saved, next_row=24), out/"resume.pt")
            with self.assertRaisesRegex(ValueError, "row offset"):
                train.restore(out, recipe, other, second)

    def test_language_transfer_and_weight_parity(self):
        langs = torch.tensor([3, 0, 0, 1, 2, 1])
        spy = Mock(wraps=langs)
        self.assertIsNone(train.language_table(0, "token", "cpu"))
        self.assertIsNone(train.loss_weights(spy, 0, 1000))
        spy.to.assert_not_called()
        for mode, ratios in train.LANG_RATIOS.items():
            table = train.language_table(.35, mode, "cpu")
            with patch.object(train, "language_table", side_effect=AssertionError):
                actual = train.loss_weights(spy, .35, 1000, table=table)
            spy.to.assert_called_with(table.device, non_blocking=True)
            expected = 1 + .35*(torch.tensor(ratios)[langs]-1)
            torch.testing.assert_close(actual, expected[:, None].expand_as(actual), rtol=0, atol=0)

    def test_proxy_is_read_only_and_rolls(self):
        net = tiny(vocab_size=32)
        rows = torch.randint(2, 32, (4, 1001))
        ema = {k: v.clone() for k, v in net.state_dict().items()}
        with patch.object(train, "proxy_rows", return_value=(rows, torch.arange(4))):
            result = train.proxy_eval(net, ema, 100000, 2)
            with patch.object(net, "token_nll", side_effect=AssertionError):
                fast = train.proxy_eval(net, ema, 144000, 2, ema_only=True, pct=15)
            self.assertNotIn("raw", fast)
            self.assertEqual(fast["ema"], result["ema"])
            self.assertEqual(fast["rows"], [320000, 320512])
        self.assertEqual(result["raw"], result["ema"])
        score = result["raw"]["bits_per_token"]
        self.assertAlmostEqual(result["raw"]["weighted_bits_per_token"], .2*(sum(score.values()) + score["es"]))
        self.assertTrue(net.training)
        torch.testing.assert_close(net.state_dict(), ema)
        with self.assertRaises(ValueError):
            train.proxy_eval(net, ema, train.MAX_ROWS, 2)

    def test_proxy_cache_and_common_windows(self):
        self.addCleanup(train.proxy_rows.cache_clear)
        train.proxy_rows.cache_clear()
        rows = torch.zeros(512, 1001)
        with patch.object(train, "training_batches", return_value=[(100000, rows, torch.arange(512)%4)]) as stream:
            for _ in range(2):
                self.assertIs(train.proxy_rows(train.PROXY, False)[0], rows)
            stream.assert_called_once_with(100000, 100512, 512)
        for pct in (1, 1.5, 5, 10, 15, 25, 50, 75, 90, 99.99, 100):
            windows = set()
            for total in (500000, 960000, 2000000):
                consumed = train.stop_step(total, pct)
                window = train.proxy_window(consumed, pct)
                if consumed + 512 > train.MAX_ROWS:
                    self.assertIsNone(window)
                    continue
                start, end = window
                self.assertTrue(consumed <= start < end <= train.MAX_ROWS)
                self.assertEqual(end-start, 512)
                windows.add(window)
            self.assertEqual(len(windows), 1)


class ScreenTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.rows = torch.arange(1001).remainder(30).add(2).view(1, -1)

        def stream(start, end, batch):
            for offset in range(start, end):
                yield offset, self.rows, torch.tensor([offset % 4])

        self.enterContext(patch.object(train, "training_batches", side_effect=stream))
        self.enterContext(patch.object(train, "CauceNextConfig", partial(CauceNextConfig, vocab_size=32)))
        self.enterContext(patch.object(train, "proxy_rows", return_value=(self.rows.repeat(4, 1), torch.arange(4))))
        self.enterContext(redirect_stdout(io.StringIO()))

    def screen(self, name, pct, *flags, steps=200):
        out = self.root/name
        args = train.parser().parse_args([
            "--device", "cpu", "--width", "64", "--layers", "1", "--batch", "1", "--steps", str(steps),
            "--salida", str(out), "--hasta-pct", str(pct), "--skip-hf-export", *flags])
        train.train(args)
        return torch.load(out/"resume.pt", map_location="cpu", weights_only=True)

    def test_fractional_screen_fork_and_promotion(self):
        self.assertEqual(train.stop_step(38400, 1.5), 576)
        self.assertEqual(train.stop_step(10000, .29), 29)
        saved = self.screen("base", 1.5, "--proxy-ema-only")
        self.assertEqual(saved["step"], 3)
        base = self.root/"base"
        cut = base/"prueba_3"
        self.assertEqual([p.name for p in cut.iterdir()], ["proxy_eval.json"])
        proxy = json.loads((cut/"proxy_eval.json").read_text())
        self.assertEqual(proxy["stage"], 1.5)
        self.assertNotIn("raw", proxy)
        prefix = (base/"log.jsonl").read_bytes()
        branch = self.screen("branch", 2, "--fork-from", str(base))
        self.assertEqual(prefix, (base/"log.jsonl").read_bytes())
        self.assertTrue((self.root/"branch/log.jsonl").read_bytes().startswith(prefix))
        self.assertIn("raw", json.loads((self.root/"branch/proxy_eval.json").read_text()))
        with self.assertRaises(FileExistsError):
            self.screen("branch", 2.5, "--fork-from", str(base))
        with self.assertRaisesRegex(ValueError, "parent recipe"):
            self.screen("bad", 2, "--fork-from", str(base), "--semilla", "3")
        self.assertFalse((self.root/"bad").exists())
        promoted = self.screen("base", 2, "--no-proxy")
        self.assertFalse((base/"proxy_eval.json").exists())
        for key in ("model", "optim"):
            torch.testing.assert_close(branch[key], promoted[key], rtol=0, atol=0)
        self.assertEqual(self.screen("branch", 2.5, "--no-proxy")["step"], 5)

    def test_late_fork_keeps_official_exports_and_scales_only_tail(self):
        base = self.root/"base"
        self.screen("base", 80, "--no-proxy", steps=10)
        self.screen("cool", 90, "--fork-from", str(base), "--fork-final-scale", "0.5",
                    "--no-proxy", steps=10)
        cool = self.screen("cool", 100, "--no-proxy", steps=10)
        self.screen("base", 90, "--no-proxy", steps=10)
        full = self.screen("base", 100, "--no-proxy", steps=10)
        self.assertEqual(cool["recipe"]["fork"]["step"], 8)
        for pct in (10, 25, 50, 75, 100):
            self.assertTrue((self.root/"cool"/f"ck_{pct:03d}"/"config.json").exists())
        for a, b in zip(cool["optim"]["adam"]["param_groups"], full["optim"]["adam"]["param_groups"]):
            self.assertAlmostEqual(a["lr"], .5*b["lr"])
        def rates(folder):
            return [json.loads(v)["lr"] for v in (self.root/folder/"log.jsonl").read_text().splitlines()]
        self.assertEqual(rates("cool")[:-2], rates("base")[:-2])
        self.assertAlmostEqual(rates("cool")[-2], .75*rates("base")[-2])
        self.assertAlmostEqual(rates("cool")[-1], .5*rates("base")[-1])


if __name__ == "__main__":
    unittest.main()
