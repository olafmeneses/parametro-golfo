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


def mixer_flops(c, layer):
    """Attention and DeltaNet work beyond the unpadded learned projections."""
    t, d, w = c.context, c.width, layer.window
    if layer.delta is not None:
        chunk = layer.delta.chunk_size
        padded = t + (-t % chunk)
        # K Kᵀ, Q Kᵀ, local @ delta, two RHS triangular solves (charged as
        # dense), plus three state products. Padded inputs also run QKV/gates.
        products = padded*d*(5*chunk + 3*c.head_dim)
        padding = (padded-t)*d*(3*d + 2*c.heads)
        return 0, 6*(products + padding)
    if c.doc_mask or (layer.sliding and t > w):
        # Charge the entire masked rectangle, including overlapping keys for
        # document-aligned chunks. A global mask executes the full square.
        w = w or t
        pairs = sum(min(w, t-i)*(min(w, t-i) + min(i, w-1)) for i in range(0, t, w))
        return 12*d*pairs, 0
    return attention_flops(t, w, d), 0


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
    peers = [layer.peer for layer in model.layers if layer.peer is not None]
    # Count every head's selections, even if a key repeats across heads.
    peer_active = sum(2*c.width*c.expert_width*p.heads*p.topk for p in peers)
    inactive += sum(p.experts.numel() for p in peers) - peer_active
    router += sum(p.query.weight.numel() + p.keys.numel() for p in peers)
    active = total - inactive
    sequences = tokens // c.context
    attention, delta = zip(*(mixer_flops(c, layer) for layer in model.layers))
    indices = {"single": 16, "four_bank": 64}.get(c.lexical, 32)
    parts = dict(model=6*(active-lookup-router)*tokens, router=6*router*tokens,
                 attention=sum(attention)*sequences,
                 pointer=6*c.context*c.pointer_dim*tokens, muon=opt.flops(),
                 ema=3*total, indices=indices*tokens)
    if c.pointer == "dual_knn":
        # Upper bound both query-block score matrices by full context.
        parts["pointer"] *= 2
    if c.deltanet_every:
        parts["deltanet"] = sum(delta)*sequences
    if c.mhc:
        # Two branches per layer. Matrix mixing, read/write and the additional
        # pre projections (the first pre and all post weights are in model).
        parts["mhc"] = 6*2*c.layers*c.width*(c.mhc**2 + 3*c.mhc - 1)*tokens
    if peers:
        # Full forward+backward is already in model. Checkpointing replays both
        # selected expert projections once, but never repeats the router.
        parts["peer_recompute"] = 2*peer_active*tokens
        parts["combine"] = 6*c.width*sum(p.heads*p.topk for p in peers)*tokens
    # Charge additional vector multiply-adds beyond Cauce's original top-1/gates.
    if c.moe == "shared_topk":
        parts["combine"] = 6*len(sparse)*(c.topk-1)*c.width*tokens
    if c.value_residual:
        reused = sum(getattr(layer, "v_gate", None) is not None for layer in model.layers)
        parts["value_residual"] = 6*reused*c.width*tokens
    if model.reinject:
        streams = c.mhc or 1
        parts["reinject"] = 6*len(model.reinject)*(2*streams-1)*c.width*tokens
    if c.suffix_gate:
        # Provision for exact matching and pointer statistics, in addition to the linear gate.
        parts["suffix_reserve"] = 100_000*tokens
    if c.sig_alpha:
        # Scalar forward/backward allowance, including log-sigmoid.
        parts["sigsoftmax"] = 16*c.vocab_size*tokens
    if (c.local_window or c.packed_experts or c.suffix_gate or c.lexical == "four_bank"
            or peers or c.mhc or c.pointer == "dual_knn" or c.factorized_emb):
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
