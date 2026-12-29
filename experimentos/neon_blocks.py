"""Standalone PyTorch blocks for AGUJA-DELTA-MOE and LINCE-INFINITO.

Inputs are batch first. EOS (1) starts a new document, as in CauceNext.
No sequence state or routing statistics are carried across forward calls.
"""
import math

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.checkpoint import checkpoint


class FactorizedEmbedding(nn.Module):
    """Low-rank input lookup. The caller owns a separate full-width LM head."""

    def __init__(self, vocab, emb_dim, d_model):
        super().__init__()
        self.lookup = nn.Embedding(vocab, emb_dim)
        self.proj = nn.Linear(emb_dim, d_model, bias=False)

    @property
    def weight(self):
        # budget.py excludes only the table from the contraction count.
        return self.lookup.weight

    def forward(self, ids):
        return self.proj(self.lookup(ids))


class DualModeSuffixKNNPointer(nn.Module):
    """Mix an untied LM with next-token retrieval and direct entity copying."""

    def __init__(self, d_model, ptr_dim=64, topk=64):
        super().__init__()
        if topk < 1:
            raise ValueError("topk must be positive")
        self.topk = topk
        self.proj = nn.Linear(d_model, 3 * ptr_dim, bias=False)
        self.gate = nn.Linear(d_model, 3)
        self.suffix_gate = nn.Linear(d_model, 1)
        self.log_recency = nn.Parameter(torch.full((2,), -2.0))
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -2.0)
        nn.init.zeros_(self.gate.bias[:1])

    @staticmethod
    def _suffixes(ids, doc):
        # Exact token comparisons, with an invalid sentinel before each document.
        tokens = F.pad(ids, (3, 0), value=-1).unfold(1, 4, 1)
        docs = F.pad(doc, (3, 0), value=-1).unfold(1, 4, 1)
        return tokens.masked_fill(docs != doc.unsqueeze(-1), -1)

    @staticmethod
    def _matches(suffixes, start, end):
        # Count nested matches: a 4-gram also earns the 1/2/3-gram bonuses.
        match = True
        count = 0
        for offset in range(3, -1, -1):
            query = suffixes[:, start:end, offset, None]
            key = suffixes[:, None, :end, offset]
            match = match & (query == key) & (query >= 0)
            count = count + match.to(torch.int8)
        return count

    def _neighbors(self, scores, allowed, ids, shift):
        # Mask *before* selection. A document's first token has no predecessor.
        scores = scores.masked_fill(~allowed, -torch.inf)
        values, idx = scores.topk(min(self.topk, scores.size(-1)), dim=-1)
        valid = values.isfinite()
        values = values.masked_fill(~valid.any(-1, keepdim=True), 0)
        weights = values.softmax(-1).masked_fill(~valid, 0)
        idx = (idx + shift).masked_fill(~valid, 0)
        tokens = ids[:, None, :].expand(-1, idx.size(1), -1).gather(-1, idx)
        return tokens, weights

    @staticmethod
    def _mix(logits, gates, neighbors, targets, ce_fn=None):
        if targets is None:
            base = logits.float().log_softmax(-1)
        elif ce_fn is not None:
            base = -ce_fn(logits, targets).view(*targets.shape, 1)
        else:
            base = -F.cross_entropy(logits.flatten(0, 1).float(), targets.flatten(),
                                    reduction="none").view(*targets.shape, 1)
        result = base + gates[..., :1]
        for head, (tokens, weights) in enumerate(neighbors, 1):
            if targets is None:
                mass = torch.zeros_like(base).scatter_add_(-1, tokens, weights)
            else:
                mass = (weights * (tokens == targets[..., None])).sum(-1, keepdim=True)
            # Zero mass contributes exactly -inf, without differentiating log(0).
            empty = mass == 0
            log_mass = mass.masked_fill(empty, 1).log().masked_fill(empty, -torch.inf)
            result = torch.logaddexp(result, gates[..., head:head+1] + log_mass)
        return result if targets is None else result.squeeze(-1)

    def log_probs(self, vocab_logits, h, ids, targets=None, *, block_size=256, ce_fn=None):
        """Return [B,T,V] log probabilities or [B,T] for aligned next-token targets.

        Query blocks attend to the entire eligible history. Score storage during
        no-grad evaluation is O(B * block_size * T), even at 16k context.
        """
        if block_size < 1:
            raise ValueError("block_size must be positive")
        ids = ids.long()
        doc = ids.eq(1).cumsum(-1)
        suffixes = self._suffixes(ids, doc)
        state, query, key = self.proj(h).chunk(3, -1)
        scale = state.size(-1) ** 0.5
        state, query, key = (F.normalize(z.float(), dim=-1) for z in (state, query, key))
        strength = F.softplus(self.suffix_gate(h).float())
        penalty = F.softplus(self.log_recency.float())
        gate = self.gate(h).float()
        length = ids.size(1)
        pos = torch.arange(length, device=ids.device)
        shape = vocab_logits.shape if targets is None else ids.shape
        output = vocab_logits.new_empty(shape, dtype=torch.float32)
        for start in range(0, length, block_size):
            end = min(start + block_size, length)
            span = slice(start, end)
            dist = pos[span, None] - pos[None, :end]
            age = dist.clamp_min(0).float().log1p()
            same = doc[:, span, None] == doc[:, None, :end]
            past = same & (dist > 0)
            a = (state[:, span] @ state[:, :end].mT).float() * scale
            a = a - penalty[0] * age + strength[:, span] * self._matches(suffixes, start, end)
            next_token = self._neighbors(a, past, ids, shift=1)
            b = (query[:, span] @ key[:, :end].mT).float() * scale
            entity = self._neighbors(b - penalty[1] * age, same & (dist >= 0), ids, shift=0)
            # Remove the empty head from the mixture at the start of each document.
            lm, knn, copy = gate[:, span].unbind(-1)
            knn = knn.masked_fill(~past.any(-1), -torch.inf)
            gates = torch.stack((lm, knn, copy), -1).log_softmax(-1)
            y = None if targets is None else targets[:, span].long()
            output[:, span] = self._mix(vocab_logits[:, span], gates, (next_token, entity), y, ce_fn)
        return output

    forward = log_probs


class GatedDeltaNetLayer(nn.Module):
    """Chunk-parallel delta-rule mixer with one [head_dim, head_dim] state per head.

    For row vectors k, v, q, first decay the state S' = alpha * S. Then
    u = beta * (v - k @ S'), S = S' + k.T @ u and output q @ S.
    """

    def __init__(self, d_model, heads, chunk_size=64):
        super().__init__()
        if heads < 1 or d_model % heads or chunk_size < 1:
            raise ValueError("heads must divide d_model and chunk_size must be positive")
        self.heads, self.chunk_size = heads, chunk_size
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.gates = nn.Linear(d_model, 2 * heads)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        # When the input is zero, alpha ** half_life == 0.5.
        half_life = torch.logspace(4, 12, heads, base=2)
        with torch.no_grad():
            self.gates.bias[:heads].copy_((math.log(2) / half_life).expm1().log())
            self.gates.bias[heads:].zero_()

    def _chunks(self, q, k, v, log_decay, beta, resets):
        # [B,H,num_chunks,C,D]. D_ij transports update j to time i.
        c = self.chunk_size
        g = log_decay.cumsum(-2)
        doc = resets.cumsum(-2)
        allowed = (doc == doc.mT).tril()
        decay = (g - g.mT).masked_fill(~allowed, -torch.inf).exp()
        prefix = g.exp().masked_fill(doc != 0, 0)
        # Solve the strictly causal dependencies between updates in parallel.
        # Each chunk's updates are U - W @ S_in, affine in the incoming state.
        lower = ((k @ k.mT) * decay * beta).tril(-1)
        rhs = torch.cat((v, prefix * k), -1) * beta
        uw = torch.linalg.solve_triangular(lower + torch.eye(c, device=k.device, dtype=k.dtype),
                                           rhs, upper=False, unitriangular=True)
        u, w = uw.chunk(2, -1)
        local = (q @ k.mT) * decay
        read = q * prefix
        write = k * decay[..., -1, :, None]
        carry = prefix[..., -1:, :]
        state = k.new_zeros(*k.shape[:2], k.size(-1), v.size(-1))
        outputs = []
        for i in range(k.size(2)):
            delta = u[:, :, i] - w[:, :, i] @ state
            outputs.append(read[:, :, i] @ state + local[:, :, i] @ delta)
            state = carry[:, :, i] * state + write[:, :, i].mT @ delta
        return torch.cat(outputs, dim=-2)

    def forward(self, x, ids=None):
        """Mix [B,T,D] inputs. Supply [B,T] ids to reset before each EOS."""
        b, t, d = x.shape
        c = self.chunk_size
        pad = -t % c
        x = F.pad(x, (0, 0, 0, pad))
        qkv = self.qkv(x).view(b, -1, c, 3, self.heads, d // self.heads)
        gates = self.gates(x).view(b, -1, c, 2, self.heads, 1)
        resets = x.new_zeros((b, t), dtype=torch.bool) if ids is None else ids.eq(1)
        resets = F.pad(resets, (0, pad)).view(b, 1, -1, c, 1)
        # Keep the solve and state accumulation in at least FP32 under AMP.
        with torch.autocast(device_type=x.device.type, enabled=False):
            dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
            q, k, v = qkv.to(dtype).permute(3, 0, 4, 1, 2, 5).unbind()
            decay, beta = gates.to(dtype).permute(3, 0, 4, 1, 2, 5).unbind()
            y = self._chunks(F.normalize(q, dim=-1), F.normalize(k, dim=-1), v,
                             -F.softplus(decay), beta.sigmoid(), resets)
        return self.proj(y.transpose(1, 2)[:, :t].reshape(b, t, d).to(qkv.dtype))


class BlockPEER(nn.Module):
    """Product-key routed ReLU² micro-experts shared across routing heads.

    Pass return_indices=True during training and call update_bias on the
    accumulated selections once between optimizer steps. The bias only ranks
    shortlisted candidates and never enters their differentiable weights.
    """

    def __init__(self, d_model, num_keys=64, expert_dim=8, heads=4, topk=4):
        super().__init__()
        if not 1 <= topk <= num_keys ** 2 or min(heads, expert_dim, num_keys) < 1:
            raise ValueError("Expected positive dimensions and topk <= num_keys squared")
        self.num_keys, self.heads, self.topk = num_keys, heads, topk
        self.query = nn.Linear(d_model, heads * 2 * 32, bias=False)
        self.keys = nn.Parameter(torch.randn(heads, 2, num_keys, 32) / math.sqrt(32))
        self.register_buffer("bias", torch.zeros(num_keys ** 2))
        # Both maps store contiguous expert_dim-wide rows (16 bytes in BF16).
        self.experts = nn.Parameter(torch.empty(num_keys ** 2, 2, d_model, expert_dim))
        nn.init.normal_(self.experts[:, 0], std=d_model ** -0.5)
        nn.init.normal_(self.experts[:, 1], std=(heads * expert_dim) ** -0.5)

    def route(self, x):
        q = self.query(x).unflatten(-1, (self.heads, 2, 32))
        q = F.rms_norm(q, (32,), eps=1e-6)
        scores = torch.einsum("...hsd,hsnd->...hsn", q, self.keys).float()
        # Keep alternatives for bias balancing even with a single winner.
        width = min(self.num_keys, max(2, self.topk))
        values, indices = scores.topk(width, dim=-1)
        left, right = indices.unbind(-2)
        a, b = values.unbind(-2)
        # Exact unadjusted product top-k is contained in the k x k shortlist.
        candidates = (left[..., :, None] * self.num_keys + right[..., None, :]).flatten(-2)
        scores = (a[..., :, None] + b[..., None, :]).flatten(-2)
        chosen = (scores + self.bias[candidates]).topk(self.topk, dim=-1).indices
        selected = scores.gather(-1, chosen)
        weights = selected.softmax(-1) if self.topk > 1 else selected.sigmoid()
        return candidates.gather(-1, chosen), weights

    @torch.no_grad()
    def update_bias(self, indices, rate=1e-3):
        """Nudge routing toward underused experts, without an auxiliary loss."""
        flat = indices.flatten()
        load = torch.zeros_like(self.bias, dtype=torch.float32)
        load.scatter_add_(0, flat, torch.ones_like(flat, dtype=load.dtype))
        self.update_load(load, rate)

    @torch.no_grad()
    def update_load(self, load, rate=1e-3):
        """Apply aggregated microbatch counts once per optimizer update."""
        self.bias.add_((load.mean() - load).sign(), alpha=rate)

    def _apply_experts(self, x, indices, weights):
        up, down = self.experts.index_select(0, indices.flatten()).to(x.dtype).unbind(1)
        inputs = x[:, None, :].expand(-1, self.heads * self.topk, -1).reshape(-1, 1, x.size(-1))
        hidden = F.relu(inputs @ up).square()
        outputs = (hidden @ down.mT).view(x.size(0), -1, x.size(-1))
        return (outputs * weights.reshape(x.size(0), -1, 1).to(outputs.dtype)).sum(1)

    def forward(self, x, *, return_indices=False):
        indices, weights = self.route(x)
        # Gather in tiles. Saving every per-token expert matrix for backward
        # would cost B*T*heads*topk*2*d_model*expert_dim elements per layer.
        # Large training batches therefore recompute the expert MLPs on backward.
        flat = x.flatten(0, 1)
        idx, prob = indices.flatten(0, 1), weights.flatten(0, 1)
        outputs = []
        for start in range(0, flat.size(0), 256):
            span = slice(start, start + 256)
            args = flat[span], idx[span], prob[span]
            if torch.is_grad_enabled() and flat.size(0) > 256:
                outputs.append(checkpoint(self._apply_experts, *args, use_reentrant=False,
                                          preserve_rng_state=False))
            else:
                outputs.append(self._apply_experts(*args))
        result = torch.cat(outputs).view_as(x)
        return (result, indices) if return_indices else result


class MHCResidual(nn.Module):
    """Read one branch input and mix [B,T,streams,D] residuals per token.

    Example: streams = mhc(streams, layer(mhc.read(streams))).
    """

    def __init__(self, d_model, streams=4):
        super().__init__()
        if streams < 1:
            raise ValueError("streams must be positive")
        self.register_buffer("identity", torch.eye(streams))
        self.mix_logits = nn.Parameter(torch.zeros(streams, streams))
        self.mix_gate = nn.Parameter(torch.tensor(-3.0))
        self.pre = nn.Linear(d_model, 1, bias=False)
        self.post = nn.Linear(d_model, streams)
        # Break symmetry even if the initial residual streams are identical.
        nn.init.normal_(self.post.weight, std=0.02)

    def mixing_matrix(self):
        # A convex combination of the identity and a Sinkhorn-normalized matrix
        # stays doubly stochastic while allowing a near-identity initialization.
        matrix = self.mix_logits.float().softmax(-1)
        for _ in range(8):
            matrix = matrix / matrix.sum(-2, keepdim=True).clamp_min(1e-12)
            matrix = matrix / matrix.sum(-1, keepdim=True).clamp_min(1e-12)
        return torch.lerp(self.identity.float(), matrix, self.mix_gate.float().sigmoid())

    def read(self, streams):
        weights = self.pre(streams).float().softmax(-2)
        return (weights.to(streams.dtype) * streams).sum(-2)

    def forward(self, streams, update=None):
        mixed = self.mixing_matrix().to(streams.dtype) @ streams
        if update is None:
            return mixed
        gates = 2 * self.post(update).sigmoid()
        return mixed + gates.unsqueeze(-1) * update.unsqueeze(-2)
