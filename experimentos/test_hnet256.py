"""Offline CPU checks for Morpheme-HNet v2."""
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

from . import hnet256 as hn, optim, perf, runner, train
from .budget import LIMIT
from .modeling import norm, official_tokenizer


def setUpModule():
    global original_threads
    original_threads = torch.get_num_threads()
    torch.set_num_threads(2)


def tearDownModule():
    torch.set_num_threads(original_threads)


def tiny_config():
    return hn.H256Config(width=64, slow_layers=2, slow_ffn=192)


class RoutingTests(unittest.TestCase):
    def test_integer_streaming_oracle(self):
        gen = torch.Generator().manual_seed(101)
        ids = torch.randint(0, 20, (5, 1000), generator=gen)
        ids[0].fill_(2)
        ids[1].fill_(19)
        ids[2].fill_(1)
        u = torch.randint(-12, 13, ids.shape, generator=gen).float()/2
        u[:3].zero_()
        lengths = torch.arange(20).int()
        result = hn.route(ids, lengths, u)
        for i, (row, corrections) in enumerate(zip(ids.tolist(), u.tolist())):
            acc, ends, latest = 0, [], []
            for t, (token, delta) in enumerate(zip(row, corrections)):
                mass = 16 if t == 0 or token == 1 else max(2, min(16, token + round(delta)))
                acc = min(acc + mass, 4*(t+1) + 96)
                if acc//16 > len(ends):
                    ends.append(t)
                latest.append(len(ends)-1)
                self.assertIn(t-ends[-1], range(8))
            self.assertLessEqual(len(ends), 256)
            self.assertEqual(result.emit[i].nonzero().flatten().tolist(), ends)
            self.assertEqual(result.endpoints[i, result.valid[i]].tolist(), ends)
            self.assertEqual(result.latest[i].tolist(), latest)
        self.assertEqual(result.valid.sum(1).tolist()[:3], [125, 256, 256])
        with self.assertRaises(ValueError):
            hn.route(F.pad(ids, (0, 1)), lengths, F.pad(u, (0, 1)))

    def test_eos_during_saturation_resets_pool_and_broadcast(self):
        # At n=8 the cap equals 128. EOS at n=9 can add only four units.
        ids = torch.full((1, 16), 2)
        ids[0, 8] = 1
        u = torch.zeros_like(ids, dtype=torch.float)
        r = hn.route(ids, torch.tensor([0, 0, 16]), u)
        self.assertEqual(r.endpoints[r.valid].tolist(), [*range(8), 11, 15])
        h = torch.arange(32).reshape(1, 16, 2).float()
        packed = hn.compress(h, ids, r)
        torch.testing.assert_close(packed[0, 8, :2], norm(h[0, 11]))
        torch.testing.assert_close(packed[0, 8, 2:], norm(h[0, 8:12].mean(0)))
        self.assertTrue(packed[~r.valid].eq(0).all())
        out = hn.broadcast(torch.ones(1, 256, 2), ids, r, u)
        self.assertTrue(out[:, 8:11].eq(0).all())
        self.assertTrue(out[:, 11].eq(.5).all())
        self.assertTrue(out[:, 12].lt(.5).all())


class ModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(101)

    @torch.no_grad()
    def test_future_changes_preserve_logits_and_endpoints(self):
        model = hn.H256().eval()
        model.router.weight.normal_(std=.06)
        ids = torch.randint(2, 16384, (1, 1000))
        ids[:, [0, 7, 42, 43, 510, 990]] = 1
        base = model(ids).logits
        emit = model.encode(ids)[2].emit
        self.assertEqual(base.shape, (1, 1000, 16384))
        for cut in (1, 43, 511, 999):
            alt = ids.clone()
            alt[:, cut:] = 1 if cut == 43 else torch.randint(2, 16384, (1, 1000-cut))
            new = model(alt).logits
            self.assertTrue(torch.equal(emit[:, :cut], model.encode(alt)[2].emit[:, :cut]))
            torch.testing.assert_close(new[:, :cut], base[:, :cut], atol=0, rtol=0)
        short = torch.cat((ids[:, :50], torch.ones_like(ids[:, :50])))
        self.assertTrue(torch.equal(model.encode(short)[2].emit[:1], emit[:, :50]))
        torch.testing.assert_close(model(short).logits[:1], base[:, :50], atol=1e-5, rtol=0)
        mask = torch.arange(1000)[None, :] < 43
        torch.testing.assert_close(model(ids, attention_mask=mask).logits[:, :43], base[:, :43])
        with self.assertRaises(ValueError):
            model(ids, attention_mask=~mask)

    def test_finite_full_model_backward_and_tokenizer_prior(self):
        model = hn.H256().train()
        self.assertEqual(len(model.layers), 20)
        self.assertEqual([layer.qkv.in_features for layer in model.layers], [256]*4 + [512]*16)
        pieces = official_tokenizer().convert_ids_to_tokens(list(range(16384)))
        self.assertEqual(model.lengths.tolist(), [0, 0] + list(map(len, pieces[2:])))
        self.assertEqual(model.marker.tolist(), [i == 1 or x.startswith(("Ġ", "Ċ")) for i, x in enumerate(pieces)])
        ids = torch.randint(2, 16384, (1, 81))
        ids[:, [0, 12, 22, 23]] = 1
        loss, stats = model.loss_and_stats(ids[:, :-1], ids[:, 1:])
        self.assertTrue(torch.isfinite(loss))
        torch.testing.assert_close(stats, torch.full((2,), .5))
        loss.backward()
        for name, p in model.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)
        self.assertTrue(model.router.weight.grad.abs().sum(1).gt(0).all())

    @torch.no_grad()
    def test_copy_mask_repetitions_training_mixture_and_auxiliaries(self):
        model = hn.H256(tiny_config()).eval()
        model.router.weight.normal_(std=.05)
        ids = torch.tensor([[2, 5, 2, 1, 5, 5, 1, 1, 7]])
        y = torch.tensor([[5, 2, 2, 5, 5, 1, 1, 7, 8]])
        _, copy, _ = model.distributions(ids)
        docs = ids.eq(1).cumsum(1)
        allowed = docs[:, :, None].eq(docs[:, None, :]).tril()
        self.assertTrue(copy[~allowed].eq(0).all())
        self.assertTrue(copy[allowed].gt(0).all())
        logp = model(ids).logits
        torch.testing.assert_close(logp.exp().sum(-1), torch.ones_like(ids).float(), atol=2e-6, rtol=0)
        nll, logits = model.token_nll(ids, y)
        torch.testing.assert_close(nll, -logp.gather(-1, y[..., None]).squeeze(-1))
        expected = nll.mean() + .03*F.binary_cross_entropy_with_logits(logits[..., 0], (nll/8).clamp(0, 1))
        expected += .01*F.binary_cross_entropy_with_logits(logits[..., 1], model.marker[y].float())
        torch.testing.assert_close(model.objective(ids, y, ce_fn=perf.chunk_ce), expected)

    def test_bf16_autocast_preserves_fp32_router_and_finite_gradients(self):
        model = hn.H256(tiny_config())
        rows = torch.randint(0, 16384, (2, 32))
        with torch.autocast("cpu", dtype=torch.bfloat16):
            hidden, logits, _ = model.encode(rows)
            loss, stats = model.loss_and_stats(rows[:, :-1], rows[:, 1:])
        self.assertEqual(hidden.dtype, torch.bfloat16)
        self.assertEqual(logits.dtype, torch.float32)
        self.assertEqual(stats.dtype, torch.float32)
        loss.backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))

    def test_controller_accumulation_and_ema(self):
        model = hn.H256(tiny_config())
        opt = optim.Optim(model)
        rows = torch.randint(1, 16384, (4, 17))
        with torch.no_grad():
            model.router.weight.normal_(std=.05)
            means = model.encode(rows[:, :-1])[1].sigmoid().mean((0, 1))
        initial = model.router_means.clone()
        snapshots = []
        hook = model.layers[0].register_forward_pre_hook(lambda *_: snapshots.append(model.router_means.clone()))
        hn.update(model, opt, rows, 2, 1, hn.STEPS, None)
        hook.remove()
        self.assertEqual(len(snapshots), 2)
        for snapshot in snapshots:
            torch.testing.assert_close(snapshot, initial)
        torch.testing.assert_close(model.router_means, initial.lerp(means, .05))
        self.assertTrue(torch.equal(model.router_means, opt.ema["router_means"]))

    @torch.no_grad()
    def test_standalone_hf_roundtrip(self):
        model = hn.H256(tiny_config()).eval()
        model.router.weight.normal_(std=.05)
        model.router_means.copy_(torch.tensor([.62, .41]))
        ids = torch.tensor([[1, 42, 23, 512, 42, 1, 1, 1253, 244, 101, 42]])
        ref = model(ids, labels=ids)
        with tempfile.TemporaryDirectory() as tmp:
            model.save_hf(tmp)
            self.assertEqual({p.name for p in Path(tmp).glob("*.py")}, {"hnet256.py", "modeling.py", "neon_blocks.py"})
            tok = AutoTokenizer.from_pretrained(tmp, local_files_only=True)
            self.assertEqual(tok.get_vocab(), official_tokenizer().get_vocab())
            loaded = AutoModelForCausalLM.from_pretrained(tmp, trust_remote_code=True, local_files_only=True)
            self.assertEqual(loaded.config.max_position_embeddings, 1000)
            self.assertEqual(loaded.config.eos_token_id, 1)
            self.assertTrue(torch.equal(loaded.router_means, model.router_means))
            actual = loaded(ids, labels=ids)
            torch.testing.assert_close(actual.logits, ref.logits, rtol=0, atol=0)
            torch.testing.assert_close(actual.loss, ref.loss)
            self.assertTrue(torch.equal(model.encode(ids)[2].emit, loaded.encode(ids)[2].emit))


class RunnerTests(unittest.TestCase):
    def test_budget_and_fractional_stop(self):
        plan = hn.budget()
        self.assertEqual(plan["parameters"], 55_259_088)
        self.assertEqual(plan["active"], 25_509_277.824)
        self.assertEqual(plan["per_step"]["muon"], 510_027_366_400)
        self.assertEqual(plan["steps"], 72_000)
        self.assertEqual(plan["tokens"], 1_800_000_000)
        self.assertEqual(plan["flops_6ad"], 275_500_200_499_200_000)
        self.assertEqual(plan["expanded"], 239_219_483_534_208_000)
        self.assertEqual(plan["planned"], 286_461_081_279_360_000)
        self.assertLessEqual(plan["planned"], LIMIT)
        self.assertEqual([x["step"] for x in plan["cuts"].values()], [7200, 18000, 36000, 54000, 72000])
        self.assertEqual(train.stop_step(plan["steps"], 1.5), 1080)
        with self.assertRaises(ValueError):
            hn.budget(steps=plan["max_steps"]+1)
        with tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()) as output:
            hn.main(["--dry-run", "--device", "cpu", "--hasta-pct", "1.5", "--salida", tmp])
            self.assertEqual(json.loads(output.getvalue()), plan)
            self.assertFalse(list(Path(tmp).iterdir()))

    def test_mmap_to_parquet_boundary(self):
        edge = perf.SPEC["rows"]
        with (patch.object(perf, "CACHE", Path(__file__).parent),
              patch.object(perf, "mapped_batches", return_value=["a"]) as mmap,
              patch.object(train, "batches", return_value=["b"]) as parquet):
            self.assertEqual(list(hn.training_batches(edge-25, edge+25)), ["a", "b"])
            mmap.assert_called_once_with(edge-25, edge, 25)
            parquet.assert_called_once_with(edge, edge+25, 25)
            self.assertEqual(list(hn.training_batches(edge, edge+25)), ["b"])
            mmap.assert_called_once()

    def test_cli_resume_proxy_log_and_scoreboard(self):
        # Restrict CPU optimization to short synthetic prefixes. Exercise real
        # optimizer/checkpoint I/O and score four full rows, one per language.
        config = tiny_config()
        update = hn.update
        inputs = torch.randint(1, 16384, (75, 1001))
        proxy = torch.randint(1, 16384, (4, 1001))

        def stream(lo, hi):
            self.assertEqual(hi-lo, 25)
            yield lo, inputs[lo:hi], torch.zeros(25, dtype=torch.long)

        resumed = []

        def short_update(model, opt, rows, *args):
            resumed.append(model.router_means.clone())
            self.assertTrue(torch.equal(model.router_means, opt.ema["router_means"]))
            return update(model, opt, rows[:, :17], *args)

        with (tempfile.TemporaryDirectory() as tmp, redirect_stdout(io.StringIO()),
              patch.object(hn, "H256Config", return_value=config),
              patch.object(hn, "training_batches", side_effect=stream),
              patch.object(hn, "update", side_effect=short_update),
              patch.object(train, "proxy_window", return_value=(100000, 100004)),
              patch.object(train, "proxy_rows", return_value=(proxy, torch.arange(4))),
              patch.object(runner, "RESULTS", Path(tmp))):
            out = Path(tmp)/"h256"
            args = ["--device", "cpu", "--salida", str(out), "--skip-hf-export"]
            hn.main([*args, "--hasta", "1", "--proxy-ema-only"])
            first = json.loads((out/"proxy_eval.json").read_text())
            self.assertNotIn("raw", first)
            hn.main([*args, "--hasta", "2"])
            log = [json.loads(line) for line in (out/"log.jsonl").read_text().splitlines()]
            self.assertEqual([x["next_row"] for x in log], [25, 50])
            self.assertEqual(set(log[1]), {"step", "next_row", "tokens", "loss", "grad", "lr", "seconds", "vram_gib"})
            score = json.loads((out/"proxy_eval.json").read_text())
            self.assertEqual(score, json.loads((out/"prueba_2/proxy_eval.json").read_text()))
            self.assertEqual(set(score), {"rows", "trained_rows", "tokens", "stage", "micro", "raw", "ema"})
            self.assertEqual(score["tokens"], dict.fromkeys(perf.LANGS, 1000))
            for name in ("raw", "ema"):
                self.assertEqual(set(score[name]), {"bits_per_token", "weighted_bits_per_token"})
                self.assertEqual(set(score[name]["bits_per_token"]), set(perf.LANGS))
            board = runner.leaderboard()
            self.assertEqual(sum(line.startswith("| h256 |") for line in board), 2)
            self.assertFalse(any("Skipped" in line for line in board))
            self.assertTrue(runner.progress("h256").startswith("2/72000"))
            saved = torch.load(out/"resume.pt", weights_only=True, mmap=True)
            means = saved["model"]["router_means"]
            self.assertTrue(torch.equal(means, saved["optim"]["ema"]["router_means"]))
            self.assertFalse(means.eq(.5).all())
            # The first update starts at zero router logits. Resume again after
            # the second update to verify a nontrivial calibration survives.
            hn.main([*args, "--hasta", "3", "--no-proxy"])
            self.assertTrue(torch.equal(resumed[-1], means))


if __name__ == "__main__":
    unittest.main()
