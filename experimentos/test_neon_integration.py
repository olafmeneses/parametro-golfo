"""CPU checks for Neon through Cauce training, budgeting and offline HF export."""
import tempfile
import unittest
from functools import partial
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM

from . import perf, train
from .budget import LIMIT, budget
from .modeling import CauceNext, CauceNextConfig
from .neon_blocks import BlockPEER, DualModeSuffixKNNPointer, FactorizedEmbedding, GatedDeltaNetLayer
from .optim import Optim


def small(mode):
    return CauceNext(CauceNextConfig(width=64, layers=4, ffn=128, vocab_size=48, factorized_emb=32,
                                     pointer="dual_knn", deltanet_every=4, local_window=64, mhc=4,
                                     moe=mode, experts=64, topk=4, expert_width=4))


class IntegrationTests(unittest.TestCase):
    def test_cli_and_weights(self):
        args = train.parser().parse_args([])
        self.assertEqual((args.factorized_emb, args.pointer, args.deltanet_every, args.mhc, args.lang_weight_mode),
                         (0, "cauce", 0, 0, "token"))
        langs = torch.arange(4)
        self.assertIsNone(train.loss_weights(langs, 0., 2000, "byte"))
        ratios = torch.tensor([.76456, 1.59927, 1.47473, 1.57407])
        for strength in (.25, 1.):
            weights = train.loss_weights(langs, strength, 2000, "byte")
            expected = 1 + strength*(ratios - 1)
            torch.testing.assert_close(weights.reshape(4, -1), expected[:, None].expand(-1, 1000))

    def test_combined_training_and_export(self):
        torch.manual_seed(101)
        # Cross both the 256-token PEER checkpoint boundary and pointer query tiles.
        ids = torch.randint(2, 48, (1, 279))
        ids[:, 120] = 1
        for mode in ("shared_topk", "block_peer"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as folder:
                net = small(mode)
                self.assertIsInstance(net.tokens, FactorizedEmbedding)
                self.assertIsInstance(net.pointer, DualModeSuffixKNNPointer)
                self.assertEqual(net.pointer.topk, 64)
                self.assertTrue(all(isinstance(b.delta, GatedDeltaNetLayer) for b in net.layers[:3]))
                self.assertIsNone(net.layers[3].delta)
                self.assertEqual(net.layers[3].window, 64)
                opt = Optim(net, tile=32)
                x, y = ids[:, :-1], ids[:, 1:]
                nll, penalty = net.token_nll(x, y, ce_fn=partial(perf.chunk_ce, chunk=17))
                (nll.mean() + .001*penalty).backward()
                self.assertTrue(all(p.grad is not None and p.grad.isfinite().all() for p in net.parameters()))
                with torch.no_grad():
                    torch.testing.assert_close(net(ids, labels=ids).loss, nll.mean())
                if mode == "block_peer":
                    layer = net.layers[1]
                    self.assertIsInstance(layer.peer, BlockPEER)
                    self.assertEqual(layer.peer_load.sum(), x.numel()*4*4)
                    self.assertFalse(layer.peer.bias.any())
                opt.step(0, 100)
                if mode == "block_peer":
                    self.assertIsNone(layer.peer_load)
                    self.assertTrue(layer.peer.bias.any())
                with torch.no_grad():
                    net.eval().save_hf(folder, opt.ema)
                    self.assertTrue((Path(folder)/"neon_blocks.py").is_file())
                    loaded = AutoModelForCausalLM.from_pretrained(folder, trust_remote_code=True,
                                                                   local_files_only=True)
                    self.assertEqual(loaded.config.max_position_embeddings, 16384)
                    self.assertEqual(loaded.config.context, 1000)
                    logits = loaded(ids).logits
                    torch.testing.assert_close(net(ids).logits, logits)
                    torch.testing.assert_close(logits[:, :129], loaded(ids[:, :129]).logits)
                    torch.testing.assert_close(logits.exp().sum(-1), torch.ones_like(ids, dtype=torch.float))

    def test_sliding_attention_and_extended_context(self):
        torch.manual_seed(101)
        net = small("shared_topk").eval()
        z = torch.randn(1, 131, 64)
        layer = net.layers[3]
        with torch.no_grad():
            # The first query in tile two can see position 63, but not position 0.
            def first_in_tile():
                return layer.attention(z, torch.ones(131, 32), torch.zeros(131, 32), None)[0][:, 64]
            before = first_in_tile()
            z[:, 0].neg_()
            torch.testing.assert_close(before, first_in_tile())
            z[:, 63].neg_()
            self.assertFalse(torch.allclose(before, first_in_tile()))
            self.assertEqual(net(torch.randint(2, 48, (1, 1025))).logits.shape, (1, 1025, 48))

    def test_peer_accounting(self):
        with torch.device("meta"):
            net = CauceNext(CauceNextConfig(width=448, layers=16, ffn=1280, factorized_emb=256,
                                            pointer="dual_knn", deltanet_every=4, mhc=4, moe="block_peer"))
            opt = Optim(net)
            plan = budget(net, opt)
            parts = plan["per_step"]
            tokens = 25*1000
            active_experts = 8*4*4*2*448*8
            self.assertEqual(plan["parameters"] - plan["active"], 8*4096*2*448*8 - active_experts)
            self.assertEqual(parts["peer_recompute"], 2*active_experts*tokens)
            self.assertEqual(parts["pointer"], 12*64*1000*tokens)
            self.assertGreater(parts["deltanet"], 0)
            self.assertGreater(parts["mhc"], 0)
            self.assertEqual(plan["expanded"], sum(parts.values())*plan["steps"])
            self.assertLessEqual(max(plan["expanded"], plan["flops_6ad"]), LIMIT)
            with self.assertRaisesRegex(ValueError, "Outside budget"):
                budget(net, opt, plan["steps"] + 1)
