"""Offline regression tests. Run with python -m unittest experimentos.test_experimentos -v."""
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

if __package__:
    from . import train
    from .budget import LIMIT, budget
    from .modeling import TOKENIZER_SHA, CauceNext, CauceNextConfig, addresses
    from .optim import Optim, ema_alpha, polar, tiled_polar
else:
    import train
    from budget import LIMIT, budget
    from modeling import TOKENIZER_SHA, CauceNext, CauceNextConfig, addresses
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

    def test_proxy_is_read_only_and_retires(self):
        net = tiny(vocab_size=32)
        rows = torch.randint(2, 32, (4, 1001))
        ema = {k: v.clone() for k, v in net.state_dict().items()}
        with patch.object(train, "batches", return_value=iter([(100000, rows, torch.arange(4))])):
            result = train.proxy_eval(net, ema, 100000, 2)
        self.assertEqual(result["raw"], result["ema"])
        score = result["raw"]["bits_per_token"]
        self.assertAlmostEqual(result["raw"]["weighted_bits_per_token"], .2*(sum(score.values()) + score["es"]))
        self.assertTrue(net.training)
        torch.testing.assert_close(net.state_dict(), ema)
        with self.assertRaises(ValueError):
            train.proxy_eval(net, ema, 100001, 2)


if __name__ == "__main__":
    unittest.main()
