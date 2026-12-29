"""Morpheme-HNet v2. Run python -m experimentos.hnet256 --hasta-pct 1.5 --salida resultados/experimentos/h256

Adapted from Cauce Next and EduardGilM's Cauce (849233b, Apache-2.0).
Use trust_remote_code=True and prefix_token_id=1 for local HF evaluation.
"""
import argparse
import json
import math
import time
from functools import partial
from pathlib import Path
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

if __name__ == "__main__":
    # Configure the persistent cache before Transformers imports Inductor.
    from . import perf

    perf.configure_inductor_cache()

from .modeling import Block, CauceNext, CauceNextConfig, addresses, norm, official_tokenizer
# Transformers 4 copies only direct relative dependencies into its local import cache.
from .neon_blocks import FactorizedEmbedding as _FactorizedEmbedding  # noqa: F401

SLOTS = 256
STEPS = 72_000
BATCH = 25


class H256Config(CauceNextConfig):
    model_type = "morpheme_hnet_v2"

    def __init__(self, width=256, layers=4, ffn=None, slow_layers=16, slow_ffn=1408,
                 piece_lengths=None, marker_ids=None, **kwargs):
        super().__init__(width=width, layers=layers, ffn=ffn, **kwargs)
        if (self.layers != 4 or self.context != 1000 or self.vocab_size != 16384
                or self.lexical != "single" or self.pointer != "cauce" or self.moe != "none"
                or self.suffix_gate or self.local_window or self.value_residual or self.qk_group
                or self.factorized_emb or self.deltanet_every or self.mhc or slow_layers < 1):
            raise ValueError("H256 requires four full-rate Cauce blocks and a dense slow stack")
        self.slow_layers, self.slow_ffn = slow_layers, slow_ffn
        self.piece_lengths, self.marker_ids = piece_lengths, marker_ids


class Route(NamedTuple):
    emit: torch.Tensor       # [B,T], endpoint decisions
    endpoints: torch.Tensor  # [B,256], left packed, unused entries point to zero
    valid: torch.Tensor
    latest: torch.Tensor     # [B,T], rank of last completed endpoint


def route(ids, lengths, correction):
    """Integer streaming recurrence A[n] = min(A[n-1] + mass, 4*n + 96).

    Subtract the largest excess seen so far, never a statistic of the suffix.
    At most one emission per token, gaps <= 8, rank at 1000 <= 4096/16.
    """
    b, t = ids.shape
    if not 1 <= t <= 1000:
        raise ValueError("Expected 1..1000 positions")
    pos = torch.arange(t, device=ids.device).expand(b, t)
    mass = (lengths[ids] + correction.detach().round().int()).clamp(2, 16)
    mass = mass.masked_fill(ids.eq(1) | pos.eq(0), 16)
    total = mass.cumsum(1)
    excess = (total - 4*(pos+1) - 96).cummax(1).values.clamp_min(0)
    count = (total - excess) // 16
    emit = count > F.pad(count[:, :-1], (1, 0))
    # Rejections go to distinct scratch addresses. No sorting or ragged tensors.
    dest = torch.where(emit, count-1, SLOTS+pos)
    endpoints = pos.new_zeros(b, SLOTS+t).scatter_(1, dest, pos)[:, :SLOTS]
    valid = torch.arange(SLOTS, device=ids.device) < count[:, -1:]
    return Route(emit, endpoints, valid, count-1)


def gather(x, idx):
    return x.gather(1, idx.unsqueeze(-1).expand(-1, -1, x.size(-1)))


def compress(h, ids, routing):
    end = routing.endpoints
    previous = F.pad(end[:, :-1] + 1, (1, 0))
    pos = torch.arange(ids.size(1), device=ids.device)
    last_eos = (ids.eq(1)*pos).cummax(1).values.gather(1, end)
    lo = torch.maximum(previous, last_eos).masked_fill(~routing.valid, 0)
    prefix = F.pad(h.cumsum(1, dtype=torch.float32), (0, 0, 1, 0))
    mean = (gather(prefix, end+1) - gather(prefix, lo)) / (end+1-lo).unsqueeze(-1)
    packed = torch.cat((norm(gather(h, end)), norm(mean).to(h.dtype)), dim=-1)
    return packed.masked_fill(~routing.valid.unsqueeze(-1), 0)


def broadcast(slow, ids, routing, correction):
    end = routing.endpoints.gather(1, routing.latest)
    age = torch.arange(ids.size(1), device=ids.device) - end
    doc = ids.eq(1).cumsum(1)
    # A saturated row may skip an EOS. Invalidate the old state until a new
    # endpoint fires, even when the most recent endpoint is only one token old.
    gate = (correction/2 - age/8).sigmoid() * doc.eq(doc.gather(1, end))
    return gather(slow, routing.latest) * gate.to(slow.dtype).unsqueeze(-1)


class H256(CauceNext):
    """Reuse the full-rate Cauce pointer, target-only mixture and HF forward."""

    config_class = H256Config

    def __init__(self, config=None):
        c = config if config is not None else H256Config()
        super().__init__(c)
        d = c.width
        inner = CauceNextConfig(width=2*d, layers=c.slow_layers, ffn=c.slow_ffn)
        for i in range(inner.layers):
            layer = Block(inner, i)
            layer.apply(self._init_weights)
            self.layers.append(layer)
        for layer in self.layers:
            for proj in (layer.proj, layer.down):
                nn.init.normal_(proj.weight, std=.02 / math.sqrt(2*len(self.layers)))
        self.skip = nn.ParameterList(nn.Parameter(torch.zeros(d)) for _ in range(2))
        self.readback = nn.Linear(2*d, d, bias=False)
        self.router = nn.Linear(d, 2, bias=False)
        nn.init.normal_(self.readback.weight, std=.02)
        nn.init.zeros_(self.router.weight)
        self.register_buffer("router_means", torch.full((2,), .5, dtype=torch.float32))

        # Carry the official ByteLevel metadata in HF config. This also lets a
        # cached remote-code module initialize without a checkout or tokenizer.
        if c.piece_lengths is None:
            pieces = official_tokenizer().convert_ids_to_tokens(list(range(c.vocab_size)))
            c.piece_lengths = [0, 0] + [len(piece) for piece in pieces[2:]]
            c.marker_ids = [i for i, piece in enumerate(pieces) if i == 1 or piece.startswith(("Ġ", "Ċ"))]
        lengths = torch.tensor(c.piece_lengths, dtype=torch.int32, device="cpu")
        marker = torch.zeros(c.vocab_size, dtype=torch.bool, device="cpu")
        marker[c.marker_ids] = True
        self.register_buffer("lengths", lengths, persistent=False)
        self.register_buffer("marker", marker, persistent=False)

    def encode(self, ids):
        if not 1 <= ids.size(1) <= self.config.context:
            raise ValueError("Expected 1..1000 positions")
        pos = torch.arange(ids.size(1), device=ids.device)
        phase = pos[:, None] * 10000.**(-torch.arange(32, device=ids.device)/32)
        h = self.tokens(ids)
        if torch.is_autocast_enabled(h.device.type):
            h = h.to(torch.get_autocast_dtype(h.device.type))
        h = norm(h)
        h = h + self.lag.to(h.dtype)*F.pad(h[:, :-1], (0, 0, 1, 0))*ids.ne(1).unsqueeze(-1)
        extra = norm(self.lexproj(norm(self.pairs(addresses(ids, "single")).to(h.dtype))))
        start = h + extra*(self.lexgate(h)-1.5).sigmoid()
        cos, sin = phase.cos().to(h.dtype), phase.sin().to(h.dtype)
        first = self.layers[0](start, start, cos, sin, None)[0]
        h = self.layers[1](first, start, cos, sin, None)[0]
        # Keep threshold decisions in FP32, even under BF16 training autocast.
        with torch.autocast(h.device.type, enabled=False):
            logits = F.linear(norm(h.float()), self.router.weight.float())
            p, b = (logits.sigmoid() - self.router_means).unbind(-1)
            correction = 6*p + 2*b
        routing = route(ids, self.lengths, correction)
        packed = compress(h, ids, routing)
        slow = packed
        co, si = cos[routing.endpoints][:, None], sin[routing.endpoints][:, None]
        for i in range(4, len(self.layers)):
            slow = self.layers[i](slow, packed, co, si, None)[0]
        slow = self.readback(norm(slow)).masked_fill(~routing.valid.unsqueeze(-1), 0)
        h = h + broadcast(slow, ids, routing, correction)
        for i, skip in enumerate((first, start)):
            h = self.layers[i+2](h + self.skip[i].to(h.dtype)*skip, start, cos, sin, None)[0]
        return norm(h), logits, routing

    def features(self, ids):
        h, logits, _ = self.encode(ids)
        return h, logits

    def loss_and_stats(self, ids, y, *, ce_fn=None):
        nll, logits = self.token_nll(ids, y, ce_fn=ce_fn)
        difficulty, boundary = logits.unbind(-1)
        loss = nll.mean()
        loss = loss + .03*F.binary_cross_entropy_with_logits(difficulty, (nll.detach()/8).clamp(0, 1))
        loss = loss + .01*F.binary_cross_entropy_with_logits(boundary, self.marker[y].float())
        return loss, logits.detach().sigmoid().mean((0, 1))

    def objective(self, ids, y, *, ce_fn=None):
        return self.loss_and_stats(ids, y, ce_fn=ce_fn)[0]


H256Config.register_for_auto_class()
H256.register_for_auto_class("AutoModelForCausalLM")


def budget(model=None, opt=None, steps=STEPS):
    """Integer training ledger including every padded slot and full Muon cost."""
    from . import budget as limits, optim

    if model is None:
        with torch.device("meta"):
            model = H256()
    if opt is None:
        opt = optim.Optim(model, BATCH)
    batch, t, k, d = opt.batch, limits.ROW_TOKENS, SLOTS, model.config.width
    tokens = batch*t
    total = sum(p.numel() for p in model.parameters())
    lookup = model.tokens.weight.numel() + model.pairs.weight.numel()
    slow = model.readback.weight.numel() + sum(p.numel() for p in model.layers[4:].parameters())
    full = total - slow
    inner_width = model.config.slow_layers * 2*d
    guard = 6*batch*(t*full + k*slow)
    parts = dict(model=guard-6*tokens*lookup,
                 attention=6*batch*(4*d*t*(t+1) + inner_width*k*(k+1)),
                 pointer=6*batch*64*t*t, muon=opt.flops(), ema=3*total, indices=16*tokens)
    expanded = sum(parts.values())
    # Stress ledger: aligned rows, full square SDPA plus backward QK replay,
    # scalar/optimizer reserves. Planning estimates, not measured kernel counts.
    padded = 1024
    aligned = 6*batch*(padded*full + k*slow)
    stress = (aligned - 6*batch*padded*lookup + 14*batch*(4*d*padded**2 + inner_width*k*k)
              + 6*batch*64*padded**2 + parts["muon"] + parts["ema"] + parts["indices"]
              + 32*total + 12_000_000*tokens)
    planned = max(guard, expanded, aligned, stress)
    maximum = min(limits.MAX_ROWS//batch, limits.LIMIT//planned)
    if not 10 <= steps <= maximum:
        raise ValueError(f"Outside budget: steps={steps}, max={maximum}")

    def spend(n):
        return dict(step=n, rows=n*batch, tokens=n*tokens, flops_6ad=n*guard,
                    expanded=n*expanded, planned=n*planned)

    cuts = {str(pct): spend(steps*pct//100) for pct in limits.CUTS}
    return dict(parameters=total, active=full+k*slow/t, steps=steps, max_steps=maximum,
                batch_rows=batch, per_step=parts, aligned_6ad=aligned*steps,
                stress=stress*steps, cuts=cuts, **spend(steps))


def training_batches(start, end):
    """Use the verified mmap prefix up to its boundary, then pinned Parquet."""
    from . import perf, train

    boundary = perf.SPEC["rows"]
    if start < boundary:
        yield from train.training_batches(start, min(end, boundary), BATCH)
    if end > boundary:
        yield from train.batches(max(start, boundary), end, BATCH)


@torch.no_grad()
def proxy_eval(model, ema, consumed, micro, *, ema_only=False, pct=None):
    """Match train.proxy_eval's rows, precision, reductions and schema for H256."""
    from . import train

    window = train.proxy_window(consumed, pct)
    if window is None:
        raise ValueError("No unseen proxy window remains")
    rows, langs = train.proxy_rows(window, False)
    counts = langs.bincount(minlength=4) * 1000
    if not counts.all():
        raise ValueError("Proxy does not cover all languages")
    result = dict(rows=list(window), trained_rows=consumed, tokens=dict(zip(train.LANGS, counts.tolist())),
                  stage=pct, micro=micro)
    device = model.device
    with torch.device("meta"):
        averaged = H256(model.config)
    averaged.load_state_dict(ema, assign=True)
    averaged.to(device).eval()
    staged = rows.to(device, dtype=torch.long, non_blocking=True)
    nets = [("ema", averaged)]
    was_training = model.training
    if not ema_only:
        nets.insert(0, ("raw", model.eval()))
    try:
        for name, net in nets:
            losses = []
            for part in staged.split(micro):
                with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
                    nll, _ = net.token_nll(part[:, :-1], part[:, 1:])
                losses.append(nll.sum(1, dtype=torch.float64))
            bits = torch.cat(losses).cpu() / math.log(2)
            by_lang = [bits[langs == i].sum().item()/n for i, n in enumerate(counts.tolist())]
            result[name] = dict(bits_per_token=dict(zip(train.LANGS, by_lang)),
                                weighted_bits_per_token=.4*by_lang[0] + .2*sum(by_lang[1:]))
    finally:
        model.train(was_training)
    return result


def update(model, opt, inputs, micro, i, steps, ce_fn):
    model.zero_grad(set_to_none=True)
    stats = torch.zeros_like(model.router_means)
    loss = inputs.new_zeros((), dtype=torch.float32)
    for rows in inputs.split(micro):
        fraction = len(rows)/len(inputs)
        with torch.autocast(inputs.device.type, torch.bfloat16, enabled=inputs.is_cuda):
            part, means = model.loss_and_stats(rows[:, :-1], rows[:, 1:], ce_fn=ce_fn)
        (part*fraction).backward()
        stats.add_(means, alpha=fraction)
        loss.add_(part.detach(), alpha=fraction)
    grad = nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
    lr = opt.step(i, steps)
    # The controller is fixed throughout accumulation. Both weight snapshots
    # use this completed-step calibration, without a second EMA smoothing.
    model.router_means.lerp_(stats, .05)
    opt.ema["router_means"].copy_(model.router_means)
    return loss, grad, lr


def run(args):
    from . import perf, train, optim

    if args.micro <= 0 or BATCH % args.micro or args.chunk_ce < 0:
        raise ValueError("Microbatch must divide 25 and CE chunk size must be nonnegative")
    if not 0 < args.hasta_pct <= 100:
        raise ValueError("Invalid stop percentage")
    torch.manual_seed(args.semilla)
    config = H256Config()
    with torch.device("meta"):
        plan = budget(H256(config))
    steps = plan["steps"]
    stop = args.hasta if args.hasta is not None else train.stop_step(steps, args.hasta_pct)
    if not 1 <= stop <= steps:
        raise ValueError("Stop outside planned trajectory")
    print(json.dumps(plan), flush=True)
    if args.dry_run:
        return

    out, cuda = args.salida, args.device == "cuda"
    compile_blocks = cuda and not args.sin_compilar
    sources = ("hnet256.py", "train.py", "modeling.py", "neon_blocks.py", "optim.py", "perf.py", "budget.py")
    recipe = dict(plan=plan, model=json.loads(config.to_json_string(use_diff=False)), micro=args.micro,
                  seed=args.semilla, chunk_ce=args.chunk_ce, compile=compile_blocks,
                  device=torch.cuda.get_device_name() if cuda else "cpu", torch=str(torch.__version__),
                  data=train.DATA, revision=perf.REV, shards=list(perf.SHA), tokenizer=train.TOKENIZER_SHA,
                  proxy=list(train.PROXY), proxy_starts=list(train.PROXY_STARTS),
                  precision="bf16" if cuda else "fp32",
                  code={f: train.digest(Path(__file__).with_name(f)) for f in sources})
    if (out/"resumen.json").exists():
        raise FileExistsError("Run already completed")
    if (out/"receta.json").exists() and json.loads((out/"receta.json").read_text()) != recipe:
        raise ValueError("Output directory belongs to another recipe")
    model = H256(config).to(args.device).train()
    opt = optim.Optim(model, BATCH, seed=args.semilla)
    if budget(model, opt) != plan:
        raise ValueError("Instantiated model differs from preflight budget")
    out.mkdir(exist_ok=True, parents=True)
    start, elapsed = train.restore(out, recipe, model, opt)
    if start >= stop:
        raise ValueError("Stop must follow the saved step")
    if compile_blocks:
        for layer in model.layers:
            layer.compile(dynamic=False)
    train.write_json(out/"receta.json", recipe)
    cuts = {v["step"]: int(p) for p, v in plan["cuts"].items()}
    ce_fn = partial(perf.chunk_ce, chunk=args.chunk_ce) if args.chunk_ce else None
    inputs = torch.empty((BATCH, 1001), device=args.device, dtype=torch.long)
    t0 = time.monotonic() - elapsed
    with (out/"log.jsonl").open("a", buffering=1) as log:
        stream = training_batches(start*BATCH, stop*BATCH)
        for i, (offset, rows, _) in zip(range(start, stop), stream, strict=True):
            if offset != i*BATCH or rows.shape != inputs.shape:
                raise ValueError("Unexpected training row offset or shape")
            inputs.copy_(rows, non_blocking=True)
            loss, grad, lr = update(model, opt, inputs, args.micro, i, steps, ce_fn)
            step = i+1
            checkpoint = step in cuts or step == stop
            if step <= 3 or step % 25 == 0 or checkpoint:
                if cuda:
                    torch.cuda.synchronize()
                elapsed = time.monotonic() - t0
                rec = dict(step=step, next_row=step*BATCH, tokens=step*BATCH*1000,
                           loss=loss.item(), grad=grad.item(), lr=lr, seconds=elapsed,
                           vram_gib=torch.cuda.max_memory_allocated()/2**30 if cuda else 0.)
                line = json.dumps(rec, allow_nan=False)
                print(line, file=log)
                print(line, flush=True)
            if checkpoint:
                name = f"ck_{cuts[step]:03d}" if step in cuts else f"prueba_{step}"
                pct = cuts.get(step, args.hasta_pct if args.hasta is None else 100*step/steps)
                if args.skip_hf_export and step not in cuts and pct < 10:
                    (out/name).mkdir()
                else:
                    tmp = out/(name + ".tmp")
                    model.save_hf(tmp, opt.ema)
                    tmp.rename(out/name)
                (out/"proxy_eval.json").unlink(missing_ok=True)
                torch.save(dict(recipe=recipe, model=model.state_dict(), optim=opt.state_dict(),
                                step=step, next_row=step*BATCH, elapsed=elapsed), out/"resume.tmp")
                (out/"resume.tmp").replace(out/"resume.pt")
                if not args.no_proxy and train.proxy_window(step*BATCH, pct):
                    result = proxy_eval(model, opt.ema, step*BATCH, min(args.micro, 8),
                                        ema_only=args.proxy_ema_only, pct=pct)
                    train.write_json(out/name/"proxy_eval.json", result)
                    train.write_json(out/"proxy_eval.json", result)
                    print(json.dumps(result), flush=True)
                t0 = time.monotonic() - elapsed
    if stop == steps:
        peak = max(json.loads(line)["vram_gib"] for line in (out/"log.jsonl").read_text().splitlines())
        train.write_json(out/"resumen.json", dict(**recipe, seconds=elapsed, gpu_hours=elapsed/3600 if cuda else 0.,
                                                tokens_per_second=plan["tokens"]/elapsed, peak_gib=peak))


def main(argv=None):
    from . import perf

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    stop = parser.add_mutually_exclusive_group()
    stop.add_argument("--hasta-pct", type=float, default=100.)
    stop.add_argument("--hasta", type=int)
    parser.add_argument("--salida", type=Path, default=perf.ROOT/"resultados/experimentos/h256")
    parser.add_argument("--micro", type=int, default=5)
    parser.add_argument("--chunk-ce", type=int, default=0)
    parser.add_argument("--semilla", type=int, default=101)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--sin-compilar", action="store_true")
    parser.add_argument("--no-proxy", action="store_true")
    parser.add_argument("--proxy-ema-only", action="store_true")
    parser.add_argument("--skip-hf-export", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    run(parser.parse_args(argv))


if __name__ == "__main__":
    # HF auto-class serialization requires a real module name, not __main__.
    from . import hnet256

    hnet256.main()
