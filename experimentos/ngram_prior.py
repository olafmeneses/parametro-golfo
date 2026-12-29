"""Frozen corpus experts for Cauce Next. No dataset, tokenizer or exam access.

Pass *only* rows [0, completed_rows) to build_causal_ngram_table, e.g.
tokens[:step * batch] after a successful optimizer step. Use the previous
snapshot throughout accumulation. Rebuild from the complete prefix at a cut:
a pruned inference snapshot cannot resume counting discarded singletons.

    proposals = table.lookup(x)                   # x = rows[:, :-1]
    logp_y = gate(h, -nll, proposals, targets=y)  # y = rows[:, 1:]
    logp = gate(h, model(x).logits, proposals)    # full inference distribution

h is the causal final hidden state, nll excludes router penalties. Keep integer
buffers out of the neural EMA. Save the gate state separately from the table.
"""
import json
import math
import tempfile
from contextlib import ExitStack
from dataclasses import dataclass, fields
from itertools import groupby, islice
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from torch import nn

BITS = 14
VOCAB = 1 << BITS
EOS = 1
PROXY = (100000, 100512)
MAX_BYTES = 131 * 1024**2
_HEADER_RESERVE = 4096  # safetensors envelope, config and final CSR offset


def _check_order(order):
    if not 2 <= order <= 5:
        raise ValueError("Expected order 2 through 5")


def _blocks(rows):
    # Bound conversion even for a one-shot iterable. Never index the dataset
    # outside the supplied slice. Group equal lengths to avoid fake targets.
    def chunks():
        if isinstance(rows, (torch.Tensor, np.ndarray)):
            for start in range(0, len(rows), 1024):
                yield rows[start:start+1024]
        else:
            for _, group in groupby(rows, len):
                while batch := list(islice(group, 1024)):
                    yield batch

    for batch in chunks():
        x = np.asarray(batch)
        if (x.ndim != 2 or x.shape[1] < 2 or x.dtype.kind not in "iu"
                or x.min() < 0 or x.max() >= VOCAB):
            raise ValueError("Expected rows of at least two official token IDs")
        yield x.astype(np.int64, copy=False)


def _partition(x, order, files):
    # Five 14-bit tokens need 70 bits. Put the low seven bits of the
    # most recent input in the file number. All suffixes share this bucket,
    # leaving at most 63 bits for the exact packed history and successor.
    padded = np.pad(x, ((0, 0), (order-2, 0)), constant_values=EOS)
    history = np.zeros_like(x[:, :-1])
    for i in range(order-1):
        history <<= BITS
        history |= padded[:, i:i+history.shape[1]]
    valid = x[:, :-1] != EOS
    bucket = (history[valid] & 127).astype(np.uint8)
    words = ((history[valid] >> 7) << BITS) | x[:, 1:][valid]
    words = words[bucket.argsort(kind="stable")]
    start = 0
    for b, size in enumerate(np.bincount(bucket)):
        if size:
            words[start:start+size].tofile(files[b])
            start += size


@dataclass
class _Rows:
    """Temporary CSR rows, with edges already sorted by (-count, ID)."""
    keys: np.ndarray
    totals: np.ndarray
    distinct: np.ndarray
    lengths: np.ndarray
    ids: np.ndarray
    counts: np.ndarray

    @property
    def nbytes(self):
        return 18 * len(self.keys) + 6 * len(self.ids)

    def select(self, index):
        starts = self.lengths.cumsum() - self.lengths
        lengths = self.lengths[index]
        # Map packed output edge indices back to the original edge array.
        shifts = starts[index] - (lengths.cumsum() - lengths)
        edges = np.arange(lengths.sum()) + np.repeat(shifts, lengths)
        return _Rows(self.keys[index], self.totals[index], self.distinct[index],
                     lengths, self.ids[edges], self.counts[edges])


def _count(words, bucket, depth, topk, minimum):
    packed = words & ((1 << (BITS * (depth+1) - 7)) - 1)
    packed.sort()
    # Find runs of distinct edges, then runs of contexts. N and D refer to
    # the unpruned context, including all singleton and dropped successors.
    starts = np.r_[0, np.flatnonzero(packed[1:] != packed[:-1]) + 1, len(packed)]
    counts = np.diff(starts).astype(np.int32)
    edges = packed[starts[:-1]]
    history = edges >> BITS
    groups = np.r_[0, np.flatnonzero(history[1:] != history[:-1]) + 1, len(edges)]
    keep = np.flatnonzero(counts >= minimum)
    if not len(keep):
        return None
    # lexsort is stable, so ties retain the ascending successor ID order.
    keep = keep[np.lexsort((-counts[keep], history[keep]))]
    h = history[keep]
    first = np.r_[0, np.flatnonzero(h[1:] != h[:-1]) + 1]
    lengths = np.diff(np.r_[first, len(h)])
    row = np.searchsorted(groups, keep[first], side="right") - 1
    keep = keep[np.arange(len(keep)) - np.repeat(first, lengths) < topk]
    keys = (h[first] << 7) | bucket | (1 << (BITS * depth))
    totals = (starts[groups[row+1]] - starts[groups[row]]).astype(np.int32)
    distinct = (groups[row+1] - groups[row]).astype(np.int16)
    return _Rows(keys, totals, distinct, np.minimum(lengths, topk).astype(np.int32),
                 (edges[keep] & (VOCAB-1)).astype(np.int16), counts[keep])


def _compact(parts, budget, final):
    rows = _Rows(*(np.concatenate([getattr(p, f.name) for p in parts]) for f in fields(_Rows)))
    if rows.nbytes > budget:
        # Keep a deterministic prefix by top count, then shorter order and
        # lower exact key. Retain the first overflow row in intermediate
        # merges so later buckets cannot change the cutoff by filling holes.
        top = rows.counts[rows.lengths.cumsum() - rows.lengths]
        rank = np.lexsort((rows.keys, -top))
        size = (18 + 6 * rows.lengths[rank]).cumsum()
        stop = np.searchsorted(size, budget, side="right")
        rows = rows.select(rank[:stop + int(not final)])
    return rows


def build_causal_ngram_table(prefix_rows, max_order=4, topk=8, min_count=2, *,
                             max_bytes=MAX_BYTES, scratch_dir=None):
    """Count complete, ordered training rows once, on CPU, without crossing seams.

    Order includes the predicted token. EOS is a legal target, never a history
    token. Order five is opt-in and retains one proposal with count >= 2.
    Scratch storage is at most 8 bytes/target (choose a disk directory for
    billion-token builds). RAM depends on the largest of 128 partitions.
    max_bytes caps the snapshot including container overhead, not build RAM.
    If the pruned rows exceed the cap, retain whole contexts in descending
    top-count order, breaking ties by shorter history then lower packed key.
    """
    _check_order(max_order)
    if not 1 <= topk <= VOCAB or min_count < 1 or max_bytes < _HEADER_RESERVE:
        raise ValueError("Invalid pruning policy or byte budget")
    budget = max_bytes - _HEADER_RESERVE
    parts = [_Rows(*(np.empty(0, dtype) for dtype in
                     (np.int64, np.int32, np.int16, np.int32, np.int16, np.int32)))]
    trained_rows = targets = 0
    with tempfile.TemporaryDirectory(dir=scratch_dir) as tmp:
        paths = [Path(tmp) / str(i) for i in range(128)]
        with ExitStack() as stack:
            files = [stack.enter_context(p.open("wb")) for p in paths]
            for x in _blocks(prefix_rows):
                trained_rows += len(x)
                targets += len(x) * (x.shape[1]-1)
                if targets > np.iinfo(np.int32).max:
                    raise ValueError("Snapshot requires 32-bit counts")
                _partition(x, max_order, files)
        for b, path in enumerate(paths):
            words = np.fromfile(path, dtype=np.int64)
            path.unlink()
            for depth in range(1, max_order):
                if depth > 1:
                    # Remove histories as soon as the newly included ID is EOS.
                    words = words[((words >> (depth*BITS - 7)) & (VOCAB-1)) != EOS]
                if not len(words):
                    break
                k, m = (1, max(2, min_count)) if depth == 4 else (topk, min_count)
                rows = _count(words, b, depth, k, m)
                if rows is not None:
                    parts.append(rows)
            if len(parts) > 1 and sum(p.nbytes for p in parts) > 2 * budget:
                parts = [_compact(parts, budget, False)]
    rows = _compact(parts, budget, True)
    rows = rows.select(rows.keys.argsort())
    offsets = np.r_[0, rows.lengths.cumsum()].astype(np.int32)
    data = dict(keys=rows.keys, offsets=offsets, totals=rows.totals, distinct=rows.distinct,
                ids=rows.ids, counts=rows.counts)
    return CausalNGramTable(trained_rows, max_order, topk, min_count,
                            **{name: torch.from_numpy(a) for name, a in data.items()})


class CausalNGramTable(nn.Module):
    """Sorted, exact, length-tagged keys. No mutable cache or inference updates."""

    def __init__(self, trained_rows, max_order, topk, min_count, *, keys, offsets,
                 totals, distinct, ids, counts):
        super().__init__()
        _check_order(max_order)
        self.trained_rows, self.max_order = trained_rows, max_order
        self.topk, self.min_count = topk, min_count
        for name, value in dict(keys=keys, offsets=offsets, totals=totals, distinct=distinct,
                                ids=ids, counts=counts).items():
            self.register_buffer(name, value)

    def save(self, path):
        config = [1, self.trained_rows, self.max_order, self.topk, self.min_count]
        save_file(dict(self.state_dict(), config=torch.tensor(config, dtype=torch.int64)), path)

    @classmethod
    def load(cls, path):
        data = load_file(path, device="cpu")
        version, *config = data.pop("config").tolist()
        if version != 1:
            raise ValueError("Unknown corpus snapshot version")
        return cls(*config, **data)

    def lookup(self, input_ids):
        """Return (IDs, probabilities) per order at each input, predicting the next ID."""
        x = input_ids.long()
        if x.ndim != 2:
            raise ValueError("Expected [batch, time] input IDs")
        key = torch.zeros_like(x)
        valid = torch.ones_like(x, dtype=torch.bool)
        result = []
        for depth in range(1, self.max_order):
            shift = depth-1
            prev = F.pad(x, (shift, 0), value=EOS)[:, :x.size(1)]
            valid = valid & prev.ne(EOS) & prev.ge(0) & prev.lt(VOCAB)
            key = key | (prev << (BITS * shift))
            query = key | (1 << (BITS * depth))
            k = 1 if depth == 4 else self.topk
            if not self.keys.numel():
                ids = x.new_zeros((*x.shape, k))
                result.append((ids, ids.float()))
                continue
            index = torch.searchsorted(self.keys, query).clamp_max(len(self.keys)-1)
            match = valid & (self.keys[index] == query)
            slots = self.offsets[index].long()[..., None] + torch.arange(k, device=x.device)
            keep = match[..., None] & (slots < self.offsets[index+1][..., None])
            slots = slots.masked_fill(~keep, 0)
            ids = self.ids[slots].long().masked_fill(~keep, 0)
            mass = (self.counts[slots].float() - .75).masked_fill(~keep, 0)
            total = mass.sum(-1, keepdim=True)
            result.append((ids, mass / total.masked_fill(total == 0, 1)))
        return tuple(result)


class CausalNGramGate(nn.Module):
    """One sigmoid per order. Missing contexts are exact identities.

    At d=512 and order five, 2,052 trainables cost 12,312 contraction FLOPs
    per training target under 6ND (~0.0041% of 3e17 at 1B targets). Use the
    sparse target path for training. This excludes building and storing counts.
    """

    def __init__(self, d_model, max_order=4):
        super().__init__()
        _check_order(max_order)
        self.linear = nn.Linear(d_model, max_order-1)
        nn.init.zeros_(self.linear.weight)
        nn.init.constant_(self.linear.bias, -4.)

    def forward(self, hidden, base_logp, proposals, targets=None):
        """Mix normalized log probabilities, either [B,T,V] or aligned [B,T]."""
        scores = self.linear(hidden.to(self.linear.weight.dtype)).float()
        active = torch.stack([p[..., 0] > 0 for _, p in proposals], -1)
        if active.shape != scores.shape:
            raise ValueError("Gate and proposal dimensions disagree")
        scores = scores.masked_fill(~active, -torch.inf)
        stay, mix = F.logsigmoid(-scores), F.logsigmoid(scores)
        logp = base_logp.float()
        if targets is not None:
            for i, (ids, prob) in enumerate(proposals):
                mass = (prob * ids.eq(targets[..., None])).sum(-1)
                logp = torch.logaddexp(logp + stay[..., i], mass.log() + mix[..., i])
            return logp

        # Scale the vocabulary once. Each proposal survives all later gates.
        # Scatter per order to sum repeated candidates across orders. All real
        # IDs within one order are unique. Park padding in a discarded column.
        later = torch.zeros_like(scores[..., 0])
        contributions = []
        for i in reversed(range(len(proposals))):
            ids, prob = proposals[i]
            index = ids.masked_fill(prob == 0, logp.size(-1))
            contributions.append((index, prob.log() + (mix[..., i] + later)[..., None]))
            later = later + stay[..., i]
        logp = F.pad(logp + later[..., None], (0, 1))
        for index, value in reversed(contributions):
            merged = torch.logaddexp(logp.gather(-1, index), value)
            if torch.is_grad_enabled():
                logp = logp.scatter(-1, index, merged)
            else:
                logp.scatter_(-1, index, merged)
        return logp[..., :-1]


def _paired_bits(model, gate, table, rows, batch_size):
    """One FP32 neural pass per batch. Split *before* each input EOS, including
    for old checkpoints with unsegmented attention and shifted pointer keys.
    """
    segments = []
    for i, row in enumerate(rows):
        cuts = [0] + (row[1:-1].eq(EOS).nonzero().flatten()+1).tolist() + [len(row)-1]
        for a, b in zip(cuts, cuts[1:]):
            segments.append((i, row[a:b+1]))
    segments.sort(key=lambda item: len(item[1]))
    bits = torch.zeros(len(rows), 2, dtype=torch.float64)

    # token_nll already includes the neural pointer and optional suffix gate.
    # Capture its input instead of running the transformer a second time.
    features = []

    def capture(module, args):
        features.append(args[1 if model.config.pointer == "dual_knn" else 0])

    with model.pointer.register_forward_pre_hook(capture):
        for start in range(0, len(segments), batch_size):
            indices, docs = zip(*segments[start:start+batch_size])
            batch = nn.utils.rnn.pad_sequence(docs, batch_first=True, padding_value=EOS)
            x, y = batch[:, :-1], batch[:, 1:]
            base = -model.token_nll(x, y)[0]
            mixed = gate(features.pop(), base, table.lookup(x), targets=y)
            lengths = torch.tensor([len(d)-1 for d in docs])
            padding = torch.arange(x.size(1))[None] >= lengths[:, None]
            scores = torch.stack((base, mixed), -1).masked_fill(padding[..., None], 0)
            bits.index_add_(0, torch.tensor(indices), -scores.sum(1, dtype=torch.float64))
    return bits / math.log(2)


@torch.inference_mode()
def eval_ngram_boost(checkpoint_dir, table, proxy_rows, *, batch_size=4):
    """Offline CPU diagnostic on train.proxy_rows((100000, 100512), False).

    Provide that (rows, language metadata) pair for language weighting, or
    just those rows for a pooled score. Callers supply the correct slice.
    Check proxy_eval.json for the training cursor and reject overlap with
    this fixed window. No data fetching or gate fitting.
    Load ngram_gate.safetensors (gate.state_dict()) if present, otherwise
    report the fixed sigmoid(-4) control. Positive delta means bits saved.
    """
    from .modeling import CauceNext
    from .perf import LANGS

    path = Path(checkpoint_dir)
    trained = json.loads((path / "proxy_eval.json").read_text())["trained_rows"]
    if not 0 <= trained <= PROXY[0] or trained != table.trained_rows:
        raise ValueError("Checkpoint and snapshot must share a prefix ending before the proxy")
    rows, langs = proxy_rows if isinstance(proxy_rows, tuple) else (proxy_rows, None)
    rows = torch.as_tensor(rows, device="cpu")
    if (batch_size < 1 or rows.shape != (PROXY[1]-PROXY[0], 1001)
            or rows.is_floating_point() or rows.dtype == torch.bool):
        raise ValueError("Expected the complete reserved proxy training window")
    rows = rows.long()
    if rows.min() < 0 or rows.max() >= VOCAB:
        raise ValueError("Invalid proxy token IDs")
    if langs is not None:
        langs = torch.as_tensor(langs, device="cpu")
        if langs.ndim == 2:
            langs = langs[:, 0]
        if langs.shape != (len(rows),) or set(langs.tolist()) != set(range(4)):
            raise ValueError("Expected all four proxy languages")

    model, info = CauceNext.from_pretrained(path, local_files_only=True, use_safetensors=True,
                                           output_loading_info=True)
    if info["missing_keys"] or info["unexpected_keys"]:
        raise ValueError("Incompatible Cauce checkpoint")
    gate = CausalNGramGate(model.config.width, table.max_order)
    weights = path / "ngram_gate.safetensors"
    if weights.exists():
        gate.load_state_dict(load_file(weights, device="cpu"))
    bits = _paired_bits(model.float().eval(), gate.eval(), table, rows, batch_size)
    if not torch.isfinite(bits).all():
        raise ValueError("Non-finite proxy losses")
    per_row = bits / (rows.size(1)-1)
    result = dict(rows=list(PROXY), trained_rows=trained, tokens=rows.numel()-len(rows),
                  gate="checkpoint" if weights.exists() else "fixed_sigmoid_minus4")
    if langs is None:
        base, mixed = per_row.mean(0).tolist()
    else:
        means = torch.stack([per_row[langs == i].mean(0) for i in range(4)])
        result["delta_by_language"] = dict(zip(LANGS, (means[:, 0] - means[:, 1]).tolist()))
        base, mixed = (.4 * means[0] + .2 * means[1:].sum(0)).tolist()
    result.update(base_bits_per_token=base, mixed_bits_per_token=mixed,
                  delta_bits_per_token=base-mixed)
    return result
