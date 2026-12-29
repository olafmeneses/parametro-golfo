"""Ordered single-device training adapted from EduardGilM, cauce@849233b (Apache-2.0).

Example: .venv/bin/python -m experimentos.train --width 640 --hasta-pct 5 --salida resultados/d640
Repeat with --hasta-pct 10 to continue the same full WSD trajectory.

For a 960M-target preflight use --width 512 --batch 24 --micro 4 --steps 40000
--dry-run and combine any of these options:
  --lexical four_bank --suffix-gate
  --moe shared_topk --experts 64 --topk 4 --expert-width 112 --tile 64
  --ctx 2000 --local-window 512 --global-every 4

Hybrid training links adjacent rows only on matching language, source and
non-EOS boundary ID. The plan charges every pair as linked. For exported
checkpoints use lm_eval --model hf --model_args
pretrained=PATH,trust_remote_code=True,prefix_token_id=1 on the local model.
"""
import argparse
import hashlib
import json
import math
import shutil
import tempfile
import time
from fractions import Fraction
from functools import lru_cache, partial
from itertools import groupby
from pathlib import Path

import pyarrow.parquet as pq
import torch
from huggingface_hub import hf_hub_download

if __package__:
    from . import perf
    from .perf import LANGS, REV, ROOT, ROWS as SHARD_ROWS, SHA
else:
    import perf
    from perf import LANGS, REV, ROOT, ROWS as SHARD_ROWS, SHA

# Transformers can initialize Inductor's temporary default during the modeling import.
perf.configure_inductor_cache()

if __package__:
    from .budget import MAX_ROWS, ROW_TOKENS, budget
    from .modeling import LEXICAL, MOE, POINTERS, TOKENIZER_SHA, CauceNext, CauceNextConfig, official_tokenizer
    from .optim import Optim
else:
    from budget import MAX_ROWS, ROW_TOKENS, budget
    from modeling import LEXICAL, MOE, POINTERS, TOKENIZER_SHA, CauceNext, CauceNextConfig, official_tokenizer
    from optim import Optim

DATA = "rubenfb23/parametro-golfo-train"
PROXY = (100000, 100512)
# Shared across widths, including trajectories consuming up to two million rows.
PROXY_STARTS = (PROXY[0], 250000, 320000, 500000, 1000000, 1500000, MAX_ROWS-512)
LANG_RATIOS = {
    "token": (4/7, 2., 2., 2.),
    "byte": (0.76456, 1.59927, 1.47473, 1.57407),
}


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


@lru_cache(maxsize=4)
def shard(index):
    path = hf_hub_download(DATA, f"data/train-{index:05d}-of-00004.parquet", repo_type="dataset", revision=REV)
    if digest(path) != SHA[index]:
        raise ValueError(f"Bad digest for shard {index}")
    parquet = pq.ParquetFile(path)
    if parquet.metadata.num_rows != SHARD_ROWS:
        raise ValueError(f"Bad row count for shard {index}")
    return parquet


def row_groups(start, end, with_source=False):
    """Read only intersecting row groups. Absolute offsets include preceding shards."""
    if not 0 <= start < end <= MAX_ROWS:
        raise ValueError("Invalid training interval")
    cursor = start
    for index in range(start//SHARD_ROWS, (end-1)//SHARD_ROWS + 1):
        parquet = shard(index)
        base = index * SHARD_ROWS
        for group in range(parquet.num_row_groups):
            size = parquet.metadata.row_group(group).num_rows
            lo, hi = max(start, base), min(end, base+size)
            if lo < hi:
                if lo != cursor:
                    raise ValueError("Discontinuous Parquet rows")
                columns = ["tokens", "lang"] + (["source"] if with_source else [])
                table = parquet.read_row_group(group, columns=columns).slice(lo-base, hi-lo)
                col = table["tokens"].combine_chunks()
                if col.null_count or not (col.value_lengths().to_numpy() == ROW_TOKENS+1).all():
                    raise ValueError("Expected 1,001 token IDs per row")
                rows = torch.from_numpy(col.flatten().to_numpy().astype("int32")).view(hi-lo, ROW_TOKENS+1)
                langs = torch.tensor([LANGS.index(x) for x in table["lang"].to_pylist()])
                if with_source:
                    sources = torch.tensor([("web", "wiki").index(x) for x in table["source"].to_pylist()])
                    langs = torch.stack((langs, sources), dim=1)
                yield lo, rows, langs
                cursor = hi
            base += size
            if base >= end:
                break
    if cursor != end:
        raise ValueError("Truncated Parquet input")


def batches(start, end, batch, with_source=False):
    if (end-start) % batch:
        raise ValueError("Partial global batch")
    carry = None
    cursor = start
    for offset, rows, metadata in row_groups(start, end, with_source):
        if carry is not None:
            offset -= len(carry[0])
            rows = torch.cat((carry[0], rows))
            metadata = torch.cat((carry[1], metadata))
        if offset != cursor:
            raise ValueError("Unexpected global row offset")
        used = len(rows)//batch * batch
        for i in range(0, used, batch):
            yield cursor, rows[i:i+batch], metadata[i:i+batch]
            cursor += batch
        carry = (rows[used:], metadata[used:]) if used < len(rows) else None
    if cursor != end or carry is not None:
        raise ValueError("Incomplete batch stream")


def training_batches(start, end, batch):
    """Fall back only for absent or out-of-range caches. Propagate validation errors."""
    if end <= perf.SPEC["rows"] and perf.CACHE.exists():
        return perf.mapped_batches(start, end, batch)
    return batches(start, end, batch)


def pack(rows, context):
    # Shift before pairing: y[999] is row 0's final target, never row 1's first input.
    return rows[:, :-1].reshape(-1, context), rows[:, 1:].reshape(-1, context)


def windows(rows, metadata, micro, context):
    """Yield ordered row slices and actual context, deciding seams on CPU.

    Hybrid batches carry (language, source). A failed link gives two independent
    sequences, preserving every shifted target. The budget assumes all links.
    """
    if metadata.ndim == 1:
        for i in range(0, len(rows), micro):
            yield slice(i, min(i + micro, len(rows))), context
        return
    same = (metadata[::2] == metadata[1::2]).all(1)
    terminal = rows[::2, -1]
    linked = same & terminal.ne(1) & terminal.eq(rows[1::2, 0])
    for i in range(0, len(rows), micro):
        start = i
        for link, group in groupby(linked[i//2:(i+micro)//2].tolist()):
            end = start + 2 * len(list(group))
            yield slice(start, end), context if link else ROW_TOKENS
            start = end


def language_table(strength, mode, device):
    if not strength:
        return None
    ratios = torch.tensor(LANG_RATIOS[mode], device=device)
    return 1 + strength * (ratios - 1)


def loss_weights(langs, strength, context, mode="token", *, table=None):
    if strength == 0:
        return None
    if table is None:
        table = language_table(strength, mode, langs.device)
    weights = table[langs.to(table.device, non_blocking=True)]
    return weights[:, None].expand(-1, ROW_TOKENS).reshape(-1, context)


def stop_step(steps, pct):
    """Floor the decimal percentage without rounding an exact boundary down."""
    return steps * Fraction(str(pct)) // 100


def proxy_window(consumed, pct=None):
    # Use the largest possible prefix at this cut, so peers share the same rows.
    bound = consumed if pct is None else max(consumed, stop_step(MAX_ROWS, pct))
    for start in PROXY_STARTS:
        if start >= min(bound, MAX_ROWS-512) and start >= consumed:
            return start, start+512
    return None


@lru_cache(maxsize=2)
def proxy_rows(window, hybrid):
    start, end = window
    args = start, end, end-start
    stream = batches(*args, with_source=True) if hybrid else training_batches(*args)
    (offset, rows, metadata), = stream
    if offset != start or len(rows) != end-start or len(metadata) != len(rows):
        raise ValueError("Invalid proxy interval")
    return rows, metadata


@torch.no_grad()
def proxy_eval(model, ema, consumed, micro, *, ema_only=False, pct=None):
    """No updates, no router penalty, no reuse of the window once training enters it."""
    window = proxy_window(consumed, pct)
    if window is None:
        raise ValueError("No unseen proxy window remains")
    hybrid = model.config.context == 2000 and bool(model.config.local_window)
    rows, metadata = proxy_rows(window, hybrid)
    langs = metadata[:, 0] if hybrid else metadata
    counts = langs.bincount(minlength=4) * ROW_TOKENS
    if not counts.all():
        raise ValueError("Proxy does not cover all languages")
    with torch.device("meta"):
        averaged = CauceNext(model.config)
    averaged.load_state_dict(ema, assign=True)
    device, context = model.device, model.config.context
    result = dict(rows=list(window), trained_rows=consumed, tokens=dict(zip(LANGS, counts.tolist())),
                  stage=pct, micro=micro)
    spans = list(windows(rows, metadata, micro, context))
    staged = rows.to(device, dtype=torch.long, non_blocking=True)
    was_training = model.training
    try:
        nets = [("ema", averaged.eval())]
        if not ema_only:
            nets.insert(0, ("raw", model.eval()))
        for name, net in nets:
            losses = []
            for span, length in spans:
                x, y = pack(staged[span], length)
                with torch.autocast(device.type, torch.bfloat16, enabled=device.type == "cuda"):
                    nll, _ = net.token_nll(x, y)
                losses.append(nll.view(-1, ROW_TOKENS).sum(1, dtype=torch.float64))
            bits = torch.cat(losses).cpu() / math.log(2)
            by_lang = [bits[langs == i].sum().item()/n for i, n in enumerate(counts.tolist())]
            result[name] = dict(bits_per_token=dict(zip(LANGS, by_lang)),
                                weighted_bits_per_token=.4*by_lang[0] + .2*sum(by_lang[1:]))
    finally:
        if not ema_only:
            model.train(was_training)
    return result


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def restore(out, recipe, model, opt):
    resume, log = out/"resume.pt", out/"log.jsonl"
    step, elapsed = 0, 0.
    if resume.exists():
        saved = torch.load(resume, map_location="cpu", mmap=True, weights_only=True)
        if saved["recipe"] != recipe:
            raise ValueError("Incompatible recipe or source changes")
        step, elapsed = saved["step"], saved["elapsed"]
        if not 0 < step <= recipe["plan"]["steps"] or saved["next_row"] != step*opt.batch:
            raise ValueError("Incompatible resume row offset")
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optim"])
    if log.exists() and log.stat().st_size:
        last = json.loads(log.read_text().splitlines()[-1])
        if (last["step"], last["next_row"]) != (step, step*opt.batch):
            raise ValueError("Log disagrees with resume step or row")
    elif step:
        raise ValueError("Missing resume log")
    return step, elapsed


def fork_run(parent, out, recipe, model, opt, stop, final_scale):
    """Publish an independent, resumable prefix only after validating the copy."""
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Fork requires a fresh output directory")
    saved = torch.load(parent/"resume.pt", map_location="cpu", mmap=True, weights_only=True)
    if saved["recipe"] != recipe:
        raise ValueError("Incompatible parent recipe or source changes")
    step = saved["step"]
    if step >= stop:
        raise ValueError("Stop must follow the saved step")
    recipe["fork"] = dict(parent=str(parent.resolve()), step=step, final_scale=final_scale)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as folder:
        tmp = Path(folder)
        shutil.copyfile(parent/"log.jsonl", tmp/"log.jsonl")
        # Preserve raw, Adam, Muon and EMA tensors, changing only the provenance.
        torch.save(dict(saved, recipe=recipe), tmp/"resume.pt")
        start, elapsed = restore(tmp, recipe, model, opt)
        for pct, cut in recipe["plan"]["cuts"].items():
            if cut["step"] <= start:
                name = f"ck_{int(pct):03d}"
                shutil.copytree(parent/name, tmp/name)
        write_json(tmp/"receta.json", recipe)
        tmp.rename(out)
    return start, elapsed


def train(args):
    config = CauceNextConfig(width=args.width, layers=args.layers, heads=args.heads, ffn=args.ffn,
                             context=args.ctx, lexical=args.lexical, moe=args.moe, experts=args.experts,
                             topk=args.topk, expert_width=args.expert_width, suffix_gate=args.suffix_gate,
                             local_window=args.local_window, global_every=args.global_every,
                             value_residual=args.value_residual, qk_group=args.qk_group,
                             factorized_emb=args.factorized_emb, pointer=args.pointer,
                             deltanet_every=args.deltanet_every, mhc=args.mhc,
                             doc_mask=args.doc_mask, sig_alpha=args.sig_alpha)
    batch = (25 if args.ctx == 1000 else 24) if args.batch is None else args.batch
    cuda = args.device == "cuda"
    compile_blocks = cuda and not args.sin_compilar
    micro = args.micro if args.micro is not None else (batch if compile_blocks and args.ctx == 1000 else
                                                     (2 if args.ctx == 2000 else math.gcd(batch, 5)))
    if batch < 1 or micro < 1 or batch % micro or (micro*ROW_TOKENS) % args.ctx:
        raise ValueError("Microbatch must divide batch and contain whole sequences (counts are rows)")
    if not 0 <= args.lang_weight <= 1 or not 0 < args.hasta_pct <= 100:
        raise ValueError("Invalid language interpolation or stop percentage")
    if args.chunk_ce < 0:
        raise ValueError("--chunk-ce must be nonnegative")
    if args.fork_final_scale is not None and (not args.fork_from or not 0 <= args.fork_final_scale <= 1):
        raise ValueError("--fork-final-scale requires --fork-from and a multiplier in [0, 1]")
    torch.manual_seed(args.semilla)
    optim_options = dict(muon_refine=args.muon_refine, head_lr_mult=args.head_lr_mult)
    # Preflight on meta so invalid configurations cannot allocate GPU memory or fetch data.
    with torch.device("meta"):
        skeleton = CauceNext(config)
        plan = budget(skeleton, Optim(skeleton, batch, args.tile, **optim_options), args.steps)
    steps = plan["steps"]
    stop = args.hasta if args.hasta is not None else stop_step(steps, args.hasta_pct)
    if not 1 <= stop <= steps:
        raise ValueError("Stop outside planned trajectory")
    print(json.dumps(plan), flush=True)
    if args.dry_run:
        return
    official_tokenizer()
    out = args.salida
    recipe = dict(plan=plan, model=json.loads(config.to_json_string(use_diff=False)), micro=micro,
                  seed=args.semilla, tile=args.tile, scaled_ema=args.scaled_ema, lang_weight=args.lang_weight,
                  lang_weight_mode=args.lang_weight_mode, **optim_options,
                  chunk_ce=args.chunk_ce, compile=compile_blocks, device=torch.cuda.get_device_name() if cuda else "cpu",
                  torch=str(torch.__version__), data=DATA, revision=REV, shards=list(SHA),
                  tokenizer=TOKENIZER_SHA, proxy=list(PROXY), proxy_starts=list(PROXY_STARTS),
                  precision="bf16" if cuda else "fp32",
                  code={f: digest(Path(__file__).with_name(f)) for f in
                        ("train.py", "modeling.py", "optim.py", "budget.py", "perf.py", "neon_blocks.py")})
    if (out/"resumen.json").exists():
        raise FileExistsError("Run already completed")
    if (out/"receta.json").exists():
        existing = json.loads((out/"receta.json").read_text())
        if "fork" in existing:
            recipe["fork"] = existing["fork"]
        if existing != recipe:
            raise ValueError("Output directory belongs to another recipe")
    model = CauceNext(config).to(args.device).train()
    opt = Optim(model, batch, args.tile, args.scaled_ema, args.semilla, **optim_options)
    if budget(model, opt, steps) != plan:
        raise ValueError("Instantiated model differs from preflight budget")
    if args.fork_from:
        start, elapsed = fork_run(args.fork_from, out, recipe, model, opt, stop,
                                  1. if args.fork_final_scale is None else args.fork_final_scale)
    else:
        out.mkdir(exist_ok=True, parents=True)
        start, elapsed = restore(out, recipe, model, opt)
    if start >= stop:
        raise ValueError("Stop must follow the saved step")
    ce_fn = partial(perf.chunk_ce, chunk=args.chunk_ce) if args.chunk_ce else None
    if compile_blocks:
        for layer in model.layers:
            layer.compile(dynamic=False)
    write_json(out/"receta.json", recipe)
    cuts = {v["step"]: int(p) for p, v in plan["cuts"].items()}
    table = language_table(args.lang_weight, args.lang_weight_mode, args.device)
    inputs = torch.empty((batch, ROW_TOKENS+1), device=args.device, dtype=torch.long)
    loss = torch.empty((), device=args.device)
    fork = recipe.get("fork")
    t0 = time.monotonic() - elapsed
    with (out/"log.jsonl").open("a", buffering=1) as log:
        # The mmap prefix lacks source metadata for validating 2k seams.
        hybrid = config.context == 2000 and bool(config.local_window)
        interval = start*batch, stop*batch, batch
        stream = batches(*interval, with_source=True) if hybrid else training_batches(*interval)
        for i, (offset, rows, metadata) in zip(range(start, stop), stream, strict=True):
            if offset != i*batch or len(rows) != batch:
                raise ValueError("Unexpected training row offset")
            step = i+1
            model.zero_grad(set_to_none=True)
            checkpoint = step in cuts or step == stop
            report = step <= 3 or step % 25 == 0 or checkpoint
            if report:
                loss.zero_()
            spans = windows(rows, metadata, micro, args.ctx)
            langs = metadata[:, 0] if hybrid else metadata
            # Reuse on the same stream after the preceding backward. The CPU rows
            # stay available for the lazy hybrid seam checks in windows().
            inputs.copy_(rows, non_blocking=True)
            weights = loss_weights(langs, args.lang_weight, ROW_TOKENS, table=table)
            for span, length in spans:
                x, y = pack(inputs[span], length)
                w = None if weights is None else weights[span].reshape_as(x)
                with torch.autocast(args.device, torch.bfloat16, enabled=cuda):
                    part = model.objective(x, y, w, ce_fn=ce_fn) * ((span.stop-span.start)/batch)
                part.backward()
                if report:
                    loss += part.detach()
            grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            multiplier = 1.
            if fork:
                multiplier -= (1-fork["final_scale"]) * (step-fork["step"]) / (steps-fork["step"])
            lr = opt.step(i, steps, multiplier)
            if report:
                if cuda:
                    torch.cuda.synchronize()
                elapsed = time.monotonic() - t0
                rec = dict(step=step, next_row=step*batch, tokens=step*batch*ROW_TOKENS,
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
                                step=step, next_row=step*batch, elapsed=elapsed), out/"resume.tmp")
                (out/"resume.tmp").replace(out/"resume.pt")
                if not args.no_proxy and proxy_window(step*batch, pct):
                    result = proxy_eval(model, opt.ema, step*batch, min(micro, 8),
                                        ema_only=args.proxy_ema_only, pct=pct)
                    write_json(out/name/"proxy_eval.json", result)
                    write_json(out/"proxy_eval.json", result)
                    print(json.dumps(result), flush=True)
                t0 = time.monotonic() - elapsed
    if stop == steps:
        peak = max(json.loads(line)["vram_gib"] for line in (out/"log.jsonl").read_text().splitlines())
        write_json(out/"resumen.json", dict(**recipe, seconds=elapsed, gpu_hours=elapsed/3600 if cuda else 0.,
                                            tokens_per_second=plan["tokens"]/elapsed, peak_gib=peak))


def parser():
    ap = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    ap.add_argument("--width", type=int, default=768)
    ap.add_argument("--layers", type=int, default=12)
    ap.add_argument("--heads", type=int)
    ap.add_argument("--ffn", type=int)
    ap.add_argument("--ctx", type=int, choices=(1000, 2000), default=1000)
    ap.add_argument("--lexical", choices=LEXICAL, default="single")
    ap.add_argument("--factorized-emb", type=int, default=0, help="Input lookup rank (0 keeps full width)")
    ap.add_argument("--pointer", choices=POINTERS, default="cauce")
    ap.add_argument("--doc-mask", action="store_true", help="Restart attention and pointer history at EOS")
    ap.add_argument("--sig-alpha", type=float, default=0., help="Weak SigSoftmax strength (0 disables)")
    ap.add_argument("--deltanet-every", type=int, default=0,
                    help="Use DeltaNet except every Kth layer uses sliding attention (default window 512)")
    ap.add_argument("--mhc", type=int, default=0, help="Residual streams per branch (0 disables mixing)")
    ap.add_argument("--suffix-gate", action="store_true", help="Mix in exact within-document suffix matches")
    ap.add_argument("--local-window", type=int, default=0, help="Causal chunk length, or sliding window with DeltaNet")
    ap.add_argument("--global-every", type=int, default=4, help="Every Nth block keeps full causal attention")
    ap.add_argument("--moe", choices=MOE, default="none",
                    help="shared_topk packs >=64 experts. block_peer adds four-head routing to even blocks")
    ap.add_argument("--experts", type=int)
    ap.add_argument("--topk", type=int)
    ap.add_argument("--expert-width", type=int)
    ap.add_argument("--value-residual", action="store_true")
    ap.add_argument("--qk-group", type=int, default=0, help="Heads per Q/K group, 0 keeps fused Muon")
    ap.add_argument("--tile", type=int, default=0)
    ap.add_argument("--muon-refine", action="store_true", help="Refine rectangular Muon groups in round five")
    ap.add_argument("--head-lr-mult", type=float, default=1., help="Scale untied head LR and divide its decay")
    ap.add_argument("--scaled-ema", action="store_true")
    ap.add_argument("--lang-weight-mode", choices=LANG_RATIOS, default="token")
    ap.add_argument("--lang-weight", type=float, default=0.)
    ap.add_argument("--batch", type=int, help="Original rows/update (25, or 24 at context 2000)")
    ap.add_argument("--micro", type=int, help="Original rows/microbatch, even at context 2000")
    ap.add_argument("--chunk-ce", type=int, default=0,
                    help="Tokens per cross-entropy chunk (e.g. 2500), 0 uses standard CE")
    ap.add_argument("--steps", type=int, help="Full WSD plan, subject to both guards")
    stop = ap.add_mutually_exclusive_group()
    stop.add_argument("--hasta-pct", type=float, default=100.)
    stop.add_argument("--hasta", type=int, help="Absolute stop step, keeping the full WSD plan")
    ap.add_argument("--semilla", type=int, default=101)
    ap.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--sin-compilar", action="store_true")
    ap.add_argument("--no-proxy", action="store_true")
    ap.add_argument("--proxy-ema-only", action="store_true", help="Skip raw weights during proxy scoring")
    ap.add_argument("--skip-hf-export", action="store_true", help="Omit HF files only for diagnostics below 10%")
    ap.add_argument("--fork-from", type=Path, help="Copy a compatible prefix into a fresh output directory")
    ap.add_argument("--fork-final-scale", type=float,
                    help="Linearly scale both WSD rates from 1 at the fork to this multiplier at plan end")
    ap.add_argument("--dry-run", action="store_true", help="Print budget without allocating weights or loading data")
    ap.add_argument("--salida", type=Path, default=ROOT/"resultados/experimentos/cauce-next")
    return ap


if __name__ == "__main__":
    train(parser().parse_args())
