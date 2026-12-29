"""Cauce Next, adapted from EduardGilM/parametro-golfo, cauce@849233b (Apache-2.0).

Transformers copies this module and its relative Neon dependency into HF checkpoints.
"""
import hashlib
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig, PreTrainedModel, PreTrainedTokenizerFast
from transformers.modeling_outputs import CausalLMOutput

try:
    from .neon_blocks import (BlockPEER, DualModeSuffixKNNPointer, FactorizedEmbedding,
                              GatedDeltaNetLayer, MHCResidual)
except ImportError:
    if __package__:
        raise
    from neon_blocks import (BlockPEER, DualModeSuffixKNNPointer, FactorizedEmbedding,
                             GatedDeltaNetLayer, MHCResidual)

TOKENIZER_SHA = "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55"
LEXICAL = ("single", "two_bank_bigram", "two_bank_bi_tri", "four_bank")
MOE = ("none", "shared_top1", "shared_topk", "block_peer")
POINTERS = ("cauce", "dual_knn")


def official_tokenizer():
    path = Path(__file__).resolve().parents[1] / "tokenizer/spanislm-16k-baseline/tokenizer.json"
    if hashlib.sha256(path.read_bytes()).hexdigest() != TOKENIZER_SHA:
        raise ValueError("Invalid official tokenizer SHA-256")
    return PreTrainedTokenizerFast(tokenizer_file=str(path), bos_token="<bos>", eos_token="<eos>",
                                  clean_up_tokenization_spaces=False)


class CauceNextConfig(PretrainedConfig):
    model_type = "cauce_next"
    attribute_map = dict(width="hidden_size", layers="num_hidden_layers", heads="num_attention_heads",
                         ffn="intermediate_size")

    @property
    def packed_experts(self):
        # The large-bank recipe routes blocks 2,3,5,6,... and uses AdamW on experts.
        return self.moe == "shared_topk" and self.experts >= 64

    def __init__(self, width=768, layers=12, heads=None, ffn=None, context=1000,
                 lexical="single", moe="none", experts=None, topk=None, expert_width=None,
                 value_residual=False, qk_group=0, suffix_gate=False,
                 local_window=0, global_every=4, factorized_emb=0, pointer="cauce",
                 deltanet_every=0, mhc=0, doc_mask=False, sig_alpha=0., **kw):
        width = kw.pop("hidden_size", width)
        layers = kw.pop("num_hidden_layers", layers)
        heads = kw.pop("num_attention_heads", heads)
        heads = width // 64 if heads is None else heads
        # Older checkpoints stored the training context and pointer width only.
        limit = kw.pop("max_position_embeddings", context)
        if not deltanet_every:
            context = limit
        if pointer == 64:
            pointer = "cauce"
        if pointer not in POINTERS or (pointer == "dual_knn" and suffix_gate):
            raise ValueError("Choose a known pointer. --suffix-gate requires the Cauce pointer")
        if min(factorized_emb, deltanet_every, mhc) < 0:
            raise ValueError("Neon dimensions and intervals must be nonnegative")
        if not math.isfinite(sig_alpha) or sig_alpha < 0:
            raise ValueError("--sig-alpha must be finite and nonnegative")
        if deltanet_every and not local_window:
            local_window = 512
        ffn = kw.pop("intermediate_size", ffn)
        if ffn is None:
            ffn = {768: 1920 if moe == "shared_top1" else 2176,
                   640: 1792, 576: 1536, 512: 1408}.get(width, 3 * width)
        if lexical not in LEXICAL or moe not in MOE:
            raise ValueError("Unknown lexical or MoE mode")
        if min(width, layers, heads, ffn) < 1 or width != heads * 64 or context not in (1000, 2000):
            raise ValueError("Expected positive dimensions, 64 channels per head and context 1000 or 2000")
        if not 0 <= local_window <= context or global_every < 1:
            raise ValueError("Invalid local window or global layer interval")
        if qk_group < 0 or (qk_group and heads % qk_group):
            raise ValueError("Q/K group size must divide the number of heads")
        if moe == "block_peer":
            experts = 4096 if experts is None else experts
            topk = 4 if topk is None else topk
            expert_width = 8 if expert_width is None else expert_width
            if (layers < 2 or experts < 1 or math.isqrt(experts)**2 != experts
                    or not 1 <= topk <= experts or expert_width < 1):
                raise ValueError("BlockPEER needs >=2 layers, square expert count and valid top-k/width")
        elif moe != "none":
            if experts is None:
                experts = 4 if moe == "shared_top1" else 8
            if topk is None:
                topk = 1 if moe == "shared_top1" else 2
            if layers < 2 or not 1 <= topk <= experts or (topk == 1) != (moe == "shared_top1"):
                raise ValueError("Invalid MoE depth or top-k")
            if expert_width is None:
                expert_width = ffn // (2 * topk)
            if not 0 < topk * expert_width < ffn:
                raise ValueError("Both shared and routed FFNs need positive width")
        elif any(v is not None for v in (experts, topk, expert_width)):
            raise ValueError("Expert dimensions require a sparse MoE mode")
        super().__init__(**(dict(vocab_size=16384, bos_token_id=0, eos_token_id=1,
                                 use_cache=False, tie_word_embeddings=False) | kw))
        if self.tie_word_embeddings or self.eos_token_id != 1:
            raise ValueError("Cauce Next uses untied weights and EOS 1")
        self.width, self.layers, self.heads, self.ffn, self.context = width, layers, heads, ffn, context
        self.lexical, self.moe = lexical, moe
        self.experts, self.topk, self.expert_width = experts, topk, expert_width
        self.value_residual, self.qk_group = value_residual, qk_group
        self.suffix_gate = suffix_gate
        self.local_window, self.global_every = local_window, global_every
        self.head_dim = self.pointer_dim = 64
        self.factorized_emb, self.pointer = factorized_emb, pointer
        self.deltanet_every, self.mhc = deltanet_every, mhc
        self.doc_mask, self.sig_alpha = doc_mask, sig_alpha
        self.max_position_embeddings = 16384 if deltanet_every else context


def norm(x):
    return F.rms_norm(x, (x.size(-1),), eps=1e-6).to(x.dtype)


def rotate(x, cos, sin):
    a, b = norm(x).chunk(2, -1)
    return torch.cat((a*cos - b*sin, b*cos + a*sin), -1)


def document_tiles(pos, relative, window, sliding):
    """Share causal masks across layers. EOS starts a new document at position zero.

    A document-aligned chunk can straddle two row-aligned tiles. Include up to
    window-1 preceding keys, then mask to each query's actual left edge.
    """
    size = window or len(pos)
    history = relative
    if window:
        history = relative.clamp_max(window-1) if sliding else relative % window
    left = pos - history
    tiles = []
    for start in range(0, len(pos), size):
        end = min(start + size, len(pos))
        lo = max(0, start - size + 1)
        keys = pos[lo:end]
        allowed = (keys >= left[:, start:end, None]) & (keys <= pos[start:end, None])
        tiles.append((start, end, lo, allowed[:, None]))
    return tiles


def _hash16(key, seed):
    # SplitMix64 finalizer. Signed int64 multiplication wraps, mask logical shifts.
    x = key ^ seed
    x = (x ^ ((x >> 30) & ((1 << 34) - 1))) * -4658895280553007687
    x = (x ^ ((x >> 27) & ((1 << 37) - 1))) * -7723592293110705685
    x = x ^ ((x >> 31) & ((1 << 33) - 1))
    return (x >> 48) & 65535


def _previous(ids, eos):
    return F.pad(ids[:, :-1], (1, 0), value=eos).masked_fill(ids.eq(eos), eos)


def addresses(ids, mode, eos=1):
    prev = _previous(ids, eos)
    if mode == "four_bank":
        older = _previous(prev, eos)
        pair = prev.long() * 16384 + ids
        triple = (older.long() << 28) + pair
        quad = (_previous(older, eos).long() << 42) + triple
        return tuple(_hash16(key, seed) for seed, key in enumerate((pair, pair, triple, quad), 101))
    first = (prev * 64513) ^ (ids * 92821)
    if mode == "single":
        return first % 65536
    second = (prev * 104729) ^ (ids * 130363)
    if mode == "two_bank_bi_tri":
        older = _previous(prev, eos)
        second = second ^ (older * 81799)
    return first % 131072, second % 131072


def suffix_matches(ids, vocab_size, eos=1):
    """Longest exact 2..6-gram and its last two observed continuations in this document.

    Refine integer equivalence classes by one token per pass. Stable sorting
    orders each class by time. Only equality and predecessors are observable,
    never the numeric class IDs. Storage is linear in the supplied window.
    """
    valid = ids.ne(eos)
    rank = (~valid).cumsum(1) * vocab_size + ids
    length = torch.zeros_like(rank)
    latest = second = torch.full_like(rank, -1)
    for n in range(2, min(6, ids.size(1)) + 1):
        valid = valid & F.pad(valid[:, :-1], (1, 0))
        key = (F.pad(rank[:, :-1], (1, 0)) * vocab_size + ids).masked_fill(~valid, -1)
        keys, pos = key.sort(dim=1, stable=True)
        changed = F.pad(keys[:, 1:] != keys[:, :-1], (1, 0), value=True)
        rank = torch.empty_like(key).scatter_(1, pos, changed.cumsum(1))
        # A previous occurrence ending at j has a known successor j+1 <= t.
        first = F.pad(pos[:, :-1] + 1, (1, 0), value=-1).masked_fill(changed, -1)
        other = F.pad(first[:, :-1], (1, 0), value=-1).masked_fill(changed, -1)
        first = torch.empty_like(key).scatter_(1, pos, first)
        other = torch.empty_like(key).scatter_(1, pos, other)
        hit = valid & first.ge(0)
        length = torch.where(hit, n, length)
        latest = torch.where(hit, first, latest)
        second = torch.where(hit, other, second)
    return length, latest, second


class SuffixGate(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.vocab_size = vocab_size
        self.linear = nn.Linear(8, 1)

    def forward(self, ids, copy, gate):
        with torch.no_grad():
            length, latest, second = suffix_matches(ids, self.vocab_size)
            two = second.ge(0)
            # Duplicate a lone continuation so averaging the two slots gives it unit mass.
            a = ids.gather(1, latest.clamp_min(0))
            b = ids.gather(1, torch.where(two, second, latest).clamp_min(0))
            proposed = (ids[:, None, :] == a[..., None]) | (ids[:, None, :] == b[..., None])
            mass = (copy * proposed).sum(-1)
            entropy = torch.special.entr(copy).sum(-1)
            distance = torch.arange(ids.size(1), device=ids.device) - latest + 1
            features = torch.stack((length / 6, two, two & a.eq(b), distance.float().log1p(),
                                    gate.sigmoid(), mass, copy.amax(-1), entropy), -1)
        score = self.linear(features.to(self.linear.weight.dtype)).squeeze(-1).float() - 4
        return score.masked_fill(length == 0, -torch.inf), torch.stack((a, b), -1)


class Block(nn.Module):
    def __init__(self, c, index):
        super().__init__()
        d, h = c.width, c.ffn
        self.heads = c.heads
        self.delta = None
        self.sliding = bool(c.deltanet_every)
        if c.deltanet_every and (index + 1) % c.deltanet_every:
            self.delta = GatedDeltaNetLayer(d, c.heads)
            self.window = 0
        else:
            self.window = c.local_window if self.sliding or (index + 1) % c.global_every else 0
            self.gate = nn.Parameter(torch.zeros(c.heads**2))
            self.qkv, self.proj = nn.Linear(d, 3*d, False), nn.Linear(d, d, False)
            first_attention = max(1, c.deltanet_every) - 1
            reuse = c.value_residual and index > first_attention
            self.v_gate = nn.Parameter(torch.zeros(c.heads, 1, 1)) if reuse else None
        self.peer = None
        self.router = None
        self.packed = c.packed_experts
        dense_period = 3 if self.packed else 2
        if c.moe == "block_peer" and index % dense_period:
            # Alternate dense and shared+PEER FFNs, as in the small-bank recipes.
            self.peer = BlockPEER(d, math.isqrt(c.experts), c.expert_width, topk=c.topk)
            self.peer_load = None
        elif c.moe != "none" and index % dense_period:
            self.topk = c.topk
            h -= c.topk * c.expert_width
            self.router = nn.Linear(d, c.experts, False)
            if self.packed:
                self.expand = nn.Parameter(torch.empty(c.experts, c.expert_width, d))
                self.reduce = nn.Parameter(torch.empty(c.experts, d, c.expert_width))
                nn.init.normal_(self.expand, std=.02)
                nn.init.normal_(self.reduce, std=.02/(2*c.layers)**.5)
            else:
                self.expand = nn.ModuleList(nn.Linear(d, c.expert_width, False) for _ in range(c.experts))
                self.reduce = nn.ModuleList(nn.Linear(c.expert_width, d, False) for _ in range(c.experts))
        self.up, self.down = nn.Linear(d, h, False), nn.Linear(h, d, False)
        self.mix = nn.Parameter(torch.zeros(d))
        if self.delta is None:
            self.gain = nn.Parameter(torch.full((self.heads, 1, 1), 1.5))
        self.mixer_residual = MHCResidual(d, c.mhc) if c.mhc else None
        self.ffn_residual = MHCResidual(d, c.mhc) if c.mhc else None

    def route(self, z):
        x = z.flatten(0, 1)
        # The preceding expert sum may promote the residual to FP32. The
        # router projection still follows BF16 autocast at every layer.
        logits = self.router(x)
        scores = logits.float()
        if self.topk == 1:
            value, idx = scores.max(-1, keepdim=True)
            weights = 2 * value.sigmoid()
        else:
            value, idx = scores.topk(self.topk, dim=-1)
            weights = value.softmax(-1)
        # Sort assignments, never tokens within the attention sequence. No capacity cap.
        ids = idx.flatten()
        order = ids.argsort()
        load = (ids[:, None] == torch.arange(len(self.expand), device=x.device)).sum(0)
        inputs = x[order // self.topk]
        if x.is_cuda and logits.dtype == torch.bfloat16 and hasattr(F, "grouped_mm"):
            offsets = load.cumsum(0, dtype=torch.int32)

            def project(y, modules):
                w = modules if self.packed else torch.stack([m.weight for m in modules])
                return F.grouped_mm(y.bfloat16(), w.bfloat16().mT, offs=offsets)

            y = project(F.relu(project(inputs, self.expand)).square(), self.reduce)
        else:
            chunks = inputs.split(load.tolist())

            def project(t, weight):
                return F.linear(t, weight) if self.packed else weight(t)

            y = torch.cat([project(F.relu(project(t, a)).square(), b)
                           for t, a, b in zip(chunks, self.expand, self.reduce)])
        balance = (scores.softmax(-1).mean(0) * (len(self.expand)*load / ids.numel())).sum()
        out = torch.empty_like(y).index_copy_(0, order, y).view(x.size(0), self.topk, -1)
        out = out * weights.to(x.dtype).unsqueeze(-1)
        return out.sum(1).view_as(z), balance

    def attention(self, z, cos, sin, first_v, masks=None):
        b, t, d = z.shape
        q, k, v = self.qkv(z).view(b, t, 3, self.heads, -1).transpose(1, 3).unbind(2)
        if self.v_gate is not None:
            v = v + self.v_gate.to(v.dtype) * first_v
        q = rotate(q, cos, sin)*self.gain.to(q.dtype)
        k = rotate(k, cos, sin)
        if masks is not None:
            outputs = [F.scaled_dot_product_attention(
                q[:, :, start:end], k[:, :, lo:end], v[:, :, lo:end], attn_mask=mask)
                for start, end, lo, mask in masks]
            a = outputs[0] if len(outputs) == 1 else torch.cat(outputs, 2)
        elif self.sliding and t > self.window:
            # Overlap key ranges across tiles so a boundary never resets local history.
            outputs = []
            pos = torch.arange(t, device=z.device)
            for start in range(0, t, self.window):
                end = min(start + self.window, t)
                lo = max(0, start - self.window + 1)
                age = pos[start:end, None] - pos[None, lo:end]
                mask = (age >= 0) & (age < self.window)
                outputs.append(F.scaled_dot_product_attention(
                    q[:, :, start:end], k[:, :, lo:end], v[:, :, lo:end], attn_mask=mask))
            a = torch.cat(outputs, 2)
        elif self.window and t > self.window:
            # Independent causal chunks, including the unpadded final remainder.
            chunks = zip(*(tensor.split(self.window, dim=2) for tensor in (q, k, v)))
            a = torch.cat([F.scaled_dot_product_attention(*chunk, is_causal=True) for chunk in chunks], 2)
        else:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        u = F.normalize(v, dim=-1)
        a = (a - (a*u).sum(-1, keepdim=True)*u).transpose(1, 2)
        gate = F.linear(z[..., :self.heads], self.gate.view(self.heads, self.heads))
        a = a * (2*gate.sigmoid()).unsqueeze(-1)
        return self.proj(a.reshape(b, t, d)), v

    def forward(self, x, start, cos, sin, first_v, ids=None, masks=None):
        x = x + self.mix.to(x.dtype)*start
        z = norm(self.mixer_residual.read(x) if self.mixer_residual else x)
        if self.delta is None:
            update, v = self.attention(z, cos, sin, first_v, masks)
        else:
            update, v = self.delta(z, ids), None
        x = self.mixer_residual(x, update) if self.mixer_residual else x + update
        z = norm(self.ffn_residual.read(x) if self.ffn_residual else x)
        update = self.down(F.relu(self.up(z)).square())
        balance = 0.
        if self.router is not None:
            extra, balance = self.route(z)
        elif self.peer is not None:
            extra, indices = self.peer(z, return_indices=True)
            if self.training and torch.is_grad_enabled():
                if self.peer_load is None:
                    self.peer_load = torch.zeros_like(self.peer.bias, dtype=torch.float32)
                flat = indices.flatten()
                self.peer_load.scatter_add_(0, flat, torch.ones_like(flat, dtype=torch.float32))
        else:
            extra = None
        if self.ffn_residual:
            x = self.ffn_residual(x, update if extra is None else update + extra)
        else:
            x = x + update
            if extra is not None:
                x = x + extra
        return x, balance, v


class CauceNext(PreTrainedModel):
    config_class = CauceNextConfig
    _supports_sdpa = True

    def __init__(self, config):
        super().__init__(config)
        c, d = config, config.width
        self.tokens = (FactorizedEmbedding(c.vocab_size, c.factorized_emb, d) if c.factorized_emb
                       else nn.Embedding(c.vocab_size, d))
        self.lag = nn.Parameter(torch.zeros(d))
        self.layers = nn.ModuleList(Block(c, i) for i in range(c.layers))
        self.head = nn.Linear(d, c.vocab_size, False)
        if c.pointer == "dual_knn":
            self.pointer = DualModeSuffixKNNPointer(d, c.pointer_dim, topk=64)
        else:
            self.pointer = nn.Linear(d, 3*c.pointer_dim, False)
            self.gate = nn.Linear(d, 1, False)
        if c.lexical == "single":
            self.pairs = nn.Embedding(65536, 64)
        elif c.lexical == "four_bank":
            self.pairs = nn.ModuleList(nn.Embedding(65536, 16) for _ in range(4))
        else:
            self.pairs = nn.ModuleList(nn.Embedding(131072, 16) for _ in range(2))
        self.lexproj = nn.Linear(32 if c.lexical.startswith("two_bank") else 64, d, False)
        self.lexgate = nn.Linear(d, 1, False)
        self.reinject = nn.ModuleDict()
        if c.lexical == "four_bank":
            for i in (4, 8):
                if i < c.layers:
                    self.reinject[str(i)] = nn.Linear(d, 1, False)
        self.suffix = SuffixGate(c.vocab_size) if c.suffix_gate else None
        self.post_init()
        for gate in self.reinject.values():
            nn.init.zeros_(gate.weight)
        if self.suffix is not None:
            nn.init.zeros_(self.suffix.linear.weight)
            nn.init.zeros_(self.suffix.linear.bias)
        for layer in self.layers:
            reductions = () if layer.packed else getattr(layer, "reduce", ())
            mixer = layer.delta if layer.delta is not None else layer
            for proj in (mixer.proj, layer.down, *reductions):
                nn.init.normal_(proj.weight, std=.02/(2*c.layers)**.5)
        nn.init.zeros_(self.pointer.gate.weight if c.pointer == "dual_knn" else self.gate.weight)
        nn.init.zeros_(self.lexgate.weight)
        nn.init.normal_(self.head.weight, std=.007)

    def _init_weights(self, module):
        if isinstance(module, (nn.Embedding, nn.Linear)):
            nn.init.normal_(module.weight, std=.02)

    def get_input_embeddings(self):
        return self.tokens

    def get_output_embeddings(self):
        return self.head

    def features(self, ids):
        if ids.size(1) > self.config.max_position_embeddings:
            raise ValueError("Input exceeds configured context")
        pos = torch.arange(ids.size(1), device=ids.device)
        half = self.config.head_dim // 2
        phase = pos[:, None] * 10000.**(-torch.arange(half, device=ids.device)/half)
        x = self.tokens(ids)
        if x.device.type != "meta" and torch.is_autocast_enabled(x.device.type):
            x = x.to(torch.get_autocast_dtype(x.device.type))
        x = norm(x)
        eos = self.config.eos_token_id
        prev = F.pad(x[:, :-1], (0, 0, 1, 0))
        x = x + self.lag.to(x.dtype)*prev*ids.ne(eos).unsqueeze(-1)
        idx = addresses(ids, self.config.lexical, eos)
        if self.config.lexical == "single":
            features = self.pairs(idx)
        else:
            features = torch.cat([bank(i) for bank, i in zip(self.pairs, idx)], dim=-1)
        extra = norm(self.lexproj(norm(features.to(x.dtype))))
        x = x + extra*(self.lexgate(x)-1.5).sigmoid()
        if self.config.mhc:
            x = x.unsqueeze(-2).expand(-1, -1, self.config.mhc, -1)
            extra = extra.unsqueeze(-2)
        start = x
        cos, sin = phase.cos().to(x.dtype), phase.sin().to(x.dtype)
        masks = {}
        if self.config.doc_mask:
            starts = torch.where(ids.eq(eos), pos, 0).cummax(1).values
            relative = pos - starts
            cos, sin = cos[relative][:, None], sin[relative][:, None]
            for layer in self.layers:
                if layer.delta is None and layer.window not in masks:
                    masks[layer.window] = document_tiles(pos, relative, layer.window, layer.sliding)
        balance, first_v = 0., None
        for i, layer in enumerate(self.layers):
            if str(i) in self.reinject:
                x = x + self.reinject[str(i)](norm(x)).tanh() * extra
            x, penalty, v = layer(x, start, cos, sin, first_v, ids, masks.get(layer.window))
            if self.config.value_residual and first_v is None:
                first_v = v
            balance = balance + penalty
        if self.config.mhc:
            x = x.mean(-2)
        return norm(x), balance

    def vocab_logits(self, x):
        """Weak SigSoftmax on raw vocabulary scores, before either copy mixture."""
        z = self.head(x)
        alpha = self.config.sig_alpha
        if not alpha:
            return z
        z = z.float()
        if not torch.is_grad_enabled():
            # Bound the extra FP32 temporary for long-context HF inference.
            for tile in z.split(256, dim=1):
                tile.add_(F.logsigmoid(tile), alpha=alpha)
            return z
        return torch.add(z, F.logsigmoid(z), alpha=alpha)

    def distributions(self, ids, aux=False):
        """Dense Cauce copy distribution. The dual pointer scores sparse neighbors directly."""
        x, balance = self.features(ids)
        q, before, current = self.pointer(x).chunk(3, -1)
        shifted = F.pad(before[:, :-1], (0, 0, 1, 0))
        if self.config.doc_mask:
            shifted = shifted.masked_fill(ids.eq(self.config.eos_token_id).unsqueeze(-1), 0)
        key = current + shifted
        score = (norm(q) @ norm(key).mT).float() * self.config.pointer_dim**-.5
        doc = ids.eq(self.config.eos_token_id).cumsum(-1)
        allowed = (doc[:, :, None] == doc[:, None, :]).tril()
        copy = (1.65*score).masked_fill(~allowed, -torch.inf).softmax(-1)
        result = self.vocab_logits(norm(x)), copy, self.gate(x).squeeze(-1).float() - 2
        return (*result, balance) if aux else result

    def token_nll(self, ids, y, *, ce_fn=None):
        if self.config.pointer == "dual_knn":
            x, balance = self.features(ids)
            return -self.pointer(self.vocab_logits(x), x, ids, y, ce_fn=ce_fn), balance
        logits, copy, gate, balance = self.distributions(ids, True)
        # Training can inject chunked CE without adding dependencies to HF exports.
        if ce_fn is None:
            ce = F.cross_entropy(logits.flatten(0, 1).float(), y.flatten(), reduction="none").view_as(y)
        else:
            ce = ce_fn(logits, y).view_as(y)
        match = (copy * (ids[:, None, :] == y[:, :, None])).sum(-1)
        logp = torch.logaddexp(F.logsigmoid(-gate) - ce, F.logsigmoid(gate) + match.clamp_min(1e-30).log())
        if self.suffix is not None:
            score, proposed = self.suffix(ids, copy, gate)
            mass = proposed.eq(y.unsqueeze(-1)).float().mean(-1)
            logp = torch.logaddexp(F.logsigmoid(-score) + logp, F.logsigmoid(score) + mass.log())
        return -logp, balance

    def objective(self, ids, y, weights=None, *, ce_fn=None):
        nll, balance = self.token_nll(ids, y, ce_fn=ce_fn)
        if weights is not None:
            nll = nll * weights
        return .001*balance + nll.mean()

    def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
        if attention_mask is not None and not attention_mask[:, 0].all():
            raise ValueError("Right padding required")
        if self.config.pointer == "dual_knn":
            x, _ = self.features(input_ids)
            logp = self.pointer(self.vocab_logits(x), x, input_ids)
        else:
            logits, copy, gate = self.distributions(input_ids)
            prob = logits.float().softmax(-1) * (-gate).sigmoid().unsqueeze(-1)
            prob.scatter_add_(-1, input_ids[:, None, :].expand_as(copy), copy * gate.sigmoid().unsqueeze(-1))
            if self.suffix is not None:
                score, proposed = self.suffix(input_ids, copy, gate)
                prob = prob * (-score).sigmoid().unsqueeze(-1)
                prob.scatter_add_(-1, proposed, (.5 * score.sigmoid()).unsqueeze(-1).expand_as(proposed))
            logp = prob.clamp_min(1e-38).log()
        loss = None if labels is None else F.nll_loss(logp[:, :-1].flatten(0, 1), labels[:, 1:].flatten())
        return CausalLMOutput(loss=loss, logits=logp)

    def save_hf(self, path, state_dict=None):
        tokenizer = official_tokenizer()
        self.save_pretrained(path, state_dict=state_dict)
        tokenizer.save_pretrained(path)


CauceNextConfig.register_for_auto_class()
CauceNext.register_for_auto_class("AutoModelForCausalLM")
