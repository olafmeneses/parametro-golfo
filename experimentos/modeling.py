"""Cauce Next, adapted from EduardGilM/parametro-golfo, cauce@849233b (Apache-2.0).

Keep this module standalone: Transformers copies it into every HF checkpoint.
"""
import hashlib
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig, PreTrainedModel, PreTrainedTokenizerFast
from transformers.modeling_outputs import CausalLMOutput

TOKENIZER_SHA = "05427ec66211f24c48911cfc0737fce4d4aca58e418d362741202d9639adbb55"
LEXICAL = ("single", "two_bank_bigram", "two_bank_bi_tri")
MOE = ("none", "shared_top1", "shared_topk")


def official_tokenizer():
    path = Path(__file__).resolve().parents[1] / "tokenizer/spanislm-16k-baseline/tokenizer.json"
    if hashlib.sha256(path.read_bytes()).hexdigest() != TOKENIZER_SHA:
        raise ValueError("Invalid official tokenizer SHA-256")
    return PreTrainedTokenizerFast(tokenizer_file=str(path), bos_token="<bos>", eos_token="<eos>",
                                  clean_up_tokenization_spaces=False)


class CauceNextConfig(PretrainedConfig):
    model_type = "cauce_next"
    attribute_map = dict(width="hidden_size", layers="num_hidden_layers", heads="num_attention_heads",
                         ffn="intermediate_size", context="max_position_embeddings")

    def __init__(self, width=768, layers=12, heads=None, ffn=None, context=1000,
                 lexical="single", moe="none", experts=None, topk=None, expert_width=None,
                 value_residual=False, qk_group=0, **kw):
        width = kw.pop("hidden_size", width)
        layers = kw.pop("num_hidden_layers", layers)
        heads = kw.pop("num_attention_heads", heads)
        heads = width // 64 if heads is None else heads
        context = kw.pop("max_position_embeddings", context)
        ffn = kw.pop("intermediate_size", ffn)
        if ffn is None:
            ffn = {768: 1920 if moe == "shared_top1" else 2176,
                   640: 1792, 576: 1536, 512: 1408}.get(width, 3 * width)
        if lexical not in LEXICAL or moe not in MOE:
            raise ValueError("Unknown lexical or MoE mode")
        if min(width, layers, heads, ffn) < 1 or width != heads * 64 or context not in (1000, 2000):
            raise ValueError("Expected positive dimensions, 64 channels per head and context 1000 or 2000")
        if qk_group < 0 or (qk_group and heads % qk_group):
            raise ValueError("Q/K group size must divide the number of heads")
        if moe != "none":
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
        self.head_dim = self.pointer = 64


def norm(x):
    return F.rms_norm(x, (x.size(-1),), eps=1e-6).to(x.dtype)


def rotate(x, cos, sin):
    a, b = norm(x).chunk(2, -1)
    return torch.cat((a*cos - b*sin, b*cos + a*sin), -1)


def addresses(ids, mode, eos=1):
    prev = F.pad(ids[:, :-1], (1, 0), value=eos).masked_fill(ids.eq(eos), eos)
    first = (prev * 64513) ^ (ids * 92821)
    if mode == "single":
        return first % 65536
    second = (prev * 104729) ^ (ids * 130363)
    if mode == "two_bank_bi_tri":
        older = F.pad(prev[:, :-1], (1, 0), value=eos).masked_fill(prev.eq(eos), eos)
        second = second ^ (older * 81799)
    return first % 131072, second % 131072


class Block(nn.Module):
    def __init__(self, c, index):
        super().__init__()
        d, h = c.width, c.ffn
        self.heads = c.heads
        self.gate = nn.Parameter(torch.zeros(c.heads**2))
        self.qkv, self.proj = nn.Linear(d, 3*d, False), nn.Linear(d, d, False)
        self.v_gate = nn.Parameter(torch.zeros(c.heads, 1, 1)) if c.value_residual and index else None
        self.router = None
        if c.moe != "none" and index % 2:
            self.topk = c.topk
            h -= c.topk * c.expert_width
            self.router = nn.Linear(d, c.experts, False)
            self.expand = nn.ModuleList(nn.Linear(d, c.expert_width, False) for _ in range(c.experts))
            self.reduce = nn.ModuleList(nn.Linear(c.expert_width, d, False) for _ in range(c.experts))
        self.up, self.down = nn.Linear(d, h, False), nn.Linear(h, d, False)
        self.mix = nn.Parameter(torch.zeros(d))
        self.gain = nn.Parameter(torch.full((self.heads, 1, 1), 1.5))

    def route(self, z):
        x = z.flatten(0, 1)
        scores = self.router(x).float()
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
        if x.is_cuda and x.dtype == torch.bfloat16 and hasattr(F, "grouped_mm"):
            offsets = load.cumsum(0, dtype=torch.int32)

            def project(y, modules):
                w = torch.stack([m.weight for m in modules]).to(x.dtype)
                return F.grouped_mm(y.to(w.dtype), w.mT, offs=offsets)

            y = project(F.relu(project(inputs, self.expand)).square(), self.reduce)
        else:
            chunks = inputs.split(load.tolist())
            y = torch.cat([b(F.relu(a(t)).square()) for t, a, b in zip(chunks, self.expand, self.reduce)])
        balance = (scores.softmax(-1).mean(0) * (len(self.expand)*load / ids.numel())).sum()
        out = torch.empty_like(y).index_copy_(0, order, y).view(x.size(0), self.topk, -1)
        out = out * weights.to(x.dtype).unsqueeze(-1)
        return out.sum(1).view_as(z), balance

    def forward(self, x, start, cos, sin, first_v):
        b, t, d = x.shape
        x = x + self.mix.to(x.dtype)*start
        z = norm(x)
        q, k, v = self.qkv(z).view(b, t, 3, self.heads, -1).transpose(1, 3).unbind(2)
        if self.v_gate is not None:
            v = v + self.v_gate.to(v.dtype) * first_v
        q = rotate(q, cos, sin)*self.gain.to(q.dtype)
        a = F.scaled_dot_product_attention(q, rotate(k, cos, sin), v, is_causal=True)
        u = F.normalize(v, dim=-1)
        a = (a - (a*u).sum(-1, keepdim=True)*u).transpose(1, 2)
        gate = F.linear(z[..., :self.heads], self.gate.view(self.heads, self.heads))
        a = a * (2*gate.sigmoid()).unsqueeze(-1)
        x = x + self.proj(a.reshape(b, t, d))
        z = norm(x)
        x = x + self.down(F.relu(self.up(z)).square())
        if self.router is None:
            return x, 0., v
        extra, balance = self.route(z)
        return x + extra, balance, v


class CauceNext(PreTrainedModel):
    config_class = CauceNextConfig
    _supports_sdpa = True

    def __init__(self, config):
        super().__init__(config)
        c, d = config, config.width
        self.tokens = nn.Embedding(c.vocab_size, d)
        self.lag = nn.Parameter(torch.zeros(d))
        self.layers = nn.ModuleList(Block(c, i) for i in range(c.layers))
        self.head = nn.Linear(d, c.vocab_size, False)
        self.pointer = nn.Linear(d, 3*c.pointer, False)
        self.gate = nn.Linear(d, 1, False)
        if c.lexical == "single":
            self.pairs = nn.Embedding(65536, 64)
        else:
            self.pairs = nn.ModuleList(nn.Embedding(131072, 16) for _ in range(2))
        self.lexproj = nn.Linear(64 if c.lexical == "single" else 32, d, False)
        self.lexgate = nn.Linear(d, 1, False)
        self.post_init()
        for layer in self.layers:
            for proj in (layer.proj, layer.down, *getattr(layer, "reduce", ())):
                nn.init.normal_(proj.weight, std=.02/(2*c.layers)**.5)
        nn.init.zeros_(self.gate.weight)
        nn.init.zeros_(self.lexgate.weight)
        nn.init.normal_(self.head.weight, std=.007)

    def _init_weights(self, module):
        if isinstance(module, (nn.Embedding, nn.Linear)):
            nn.init.normal_(module.weight, std=.02)

    def get_input_embeddings(self):
        return self.tokens

    def get_output_embeddings(self):
        return self.head

    def distributions(self, ids, aux=False):
        if ids.size(1) > self.config.context:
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
        start = x
        cos, sin = phase.cos().to(x.dtype), phase.sin().to(x.dtype)
        balance, first_v = 0., None
        for layer in self.layers:
            x, penalty, v = layer(x, start, cos, sin, first_v)
            if self.config.value_residual and first_v is None:
                first_v = v
            balance = balance + penalty
        x = norm(x)
        q, before, current = self.pointer(x).chunk(3, -1)
        key = current + F.pad(before[:, :-1], (0, 0, 1, 0))
        score = (norm(q) @ norm(key).mT).float() * self.config.pointer**-.5
        doc = ids.eq(eos).cumsum(-1)
        allowed = (doc[:, :, None] == doc[:, None, :]).tril()
        copy = (1.65*score).masked_fill(~allowed, -torch.inf).softmax(-1)
        result = self.head(norm(x)), copy, self.gate(x).squeeze(-1).float() - 2
        return (*result, balance) if aux else result

    def token_nll(self, ids, y, *, ce_fn=None):
        logits, copy, gate, balance = self.distributions(ids, True)
        # Training can inject chunked CE without adding dependencies to HF exports.
        if ce_fn is None:
            ce = F.cross_entropy(logits.flatten(0, 1).float(), y.flatten(), reduction="none").view_as(y)
        else:
            ce = ce_fn(logits, y).view_as(y)
        match = (copy * (ids[:, None, :] == y[:, :, None])).sum(-1)
        logp = torch.logaddexp(F.logsigmoid(-gate) - ce, F.logsigmoid(gate) + match.clamp_min(1e-30).log())
        return -logp, balance

    def objective(self, ids, y, weights=None, *, ce_fn=None):
        nll, balance = self.token_nll(ids, y, ce_fn=ce_fn)
        if weights is not None:
            nll = nll * weights
        return .001*balance + nll.mean()

    def forward(self, input_ids, attention_mask=None, labels=None, **kwargs):
        if attention_mask is not None and not attention_mask[:, 0].all():
            raise ValueError("Right padding required")
        logits, copy, gate = self.distributions(input_ids)
        prob = logits.float().softmax(-1) * (-gate).sigmoid().unsqueeze(-1)
        prob.scatter_add_(-1, input_ids[:, None, :].expand_as(copy), copy * gate.sigmoid().unsqueeze(-1))
        logp = prob.clamp_min(1e-38).log()
        loss = None if labels is None else F.nll_loss(logp[:, :-1].flatten(0, 1), labels[:, 1:].flatten())
        return CausalLMOutput(loss=loss, logits=logp)

    def save_hf(self, path, state_dict=None):
        tokenizer = official_tokenizer()
        self.save_pretrained(path, state_dict=state_dict)
        tokenizer.save_pretrained(path)


CauceNextConfig.register_for_auto_class()
CauceNext.register_for_auto_class("AutoModelForCausalLM")
