"""Integer accounting under both Cauce conventions (EduardGilM, cauce@849233b).

This is the published contraction ledger, not hardware counters. As upstream,
it excludes scalar kernels, sorting, data movement, AdamW and evaluation.
New recipes also report and enforce a separate provisional overhead reserve.
"""
LIMIT = 3 * 10**17
ROW_TOKENS = 1000
MAX_ROWS = 2_000_000
CUTS = (10, 25, 50, 75, 100)


def attention_flops(context, window, width):
    """Causal QK and AV, forward and backward, per unpadded sequence."""
    size = window or context
    chunks, tail = divmod(context, size)
    return 6 * width * (chunks * size * (size + 1) + tail * (tail + 1))


def budget(model, opt, steps=None):
    c = model.config
    batch = opt.batch  # Always in original 1,000-target rows.
    tokens = batch * ROW_TOKENS
    if batch < 1 or tokens % c.context:
        raise ValueError("Batch must contain whole sequences")
    total = sum(p.numel() for p in model.parameters())
    lookup = model.tokens.weight.numel() + sum(p.numel() for p in model.pairs.parameters())
    sparse = [layer for layer in model.layers if layer.router is not None]
    router = sum(layer.router.weight.numel() for layer in sparse)
    inactive = sum(2*(c.experts-layer.topk)*c.expert_width*c.width for layer in sparse)
    active = total - inactive
    sequences = tokens // c.context
    attention = sum(attention_flops(c.context, layer.window, c.width) for layer in model.layers)
    indices = {"single": 16, "four_bank": 64}.get(c.lexical, 32)
    parts = dict(model=6*(active-lookup-router)*tokens, router=6*router*tokens,
                 attention=attention*sequences,
                 pointer=6*c.context*c.pointer*tokens, muon=opt.flops(),
                 ema=3*total, indices=indices*tokens)
    # Charge additional vector multiply-adds beyond Cauce's original top-1/gates.
    if c.moe == "shared_topk":
        parts["combine"] = 6*len(sparse)*(c.topk-1)*c.width*tokens
    if c.value_residual:
        parts["value_residual"] = 6*(c.layers-1)*c.width*tokens
    if model.reinject:
        parts["reinject"] = 6*len(model.reinject)*c.width*tokens
    if c.suffix_gate:
        # Provision for exact matching and pointer statistics, in addition to the linear gate.
        parts["suffix_reserve"] = 100_000*tokens
    if c.local_window or c.packed_experts or c.suffix_gate or c.lexical == "four_bank":
        # Research planning margin for uncounted scalar kernels and optimizer arithmetic.
        parts["overhead_reserve"] = 8_000_000*tokens + 25*total
    expanded, guard = sum(parts.values()), 6*active*tokens
    maximum = min(MAX_ROWS//batch, LIMIT//max(expanded, guard))
    if steps is None:
        target = {768: 500000, 640: 675000, 576: 810000, 512: 960000}.get(c.width, MAX_ROWS)
        steps = min(maximum, target//batch)
    if steps < 1 or steps > maximum:
        raise ValueError(f"Outside budget: steps={steps}, max={maximum}, rows={batch*steps}, "
                         f"6AD={guard*steps}, expanded={expanded*steps}, limit={LIMIT}")
    cuts = {}
    for pct in CUTS:
        step = steps*pct//100
        cuts[str(pct)] = dict(step=step, rows=step*batch, tokens=step*tokens,
                              flops_6ad=step*guard, expanded=step*expanded)
    if len({v["step"] for v in cuts.values()}) != len(CUTS) or cuts["10"]["step"] == 0:
        raise ValueError("Use a full plan of at least 10 steps and stop early for smoke tests")
    return dict(parameters=total, active=active, steps=steps, max_steps=maximum, batch_rows=batch,
                tokens=steps*tokens, flops_6ad=steps*guard, expanded=steps*expanded,
                per_step=parts, cuts=cuts)
