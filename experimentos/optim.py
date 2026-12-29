"""Cauce Muon/AdamW (EduardGilM, cauce@849233b, Apache-2.0) with optional partitions."""
import math

import torch

NS = 5


def polar(x, refine=False):
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    if x.is_cuda:
        x = x.bfloat16()
    transpose = x.size(-2) > x.size(-1)
    if transpose:
        x = x.mT
    for it in range(NS):
        a = x @ x.mT
        if refine and it == NS-1 and x.size(-2) != x.size(-1):
            # NorMuon V4 (#67) final quintic, only for rectangular groups.
            b = torch.baddbmm(a, a, a, beta=-1.25, alpha=.375)
            x = torch.baddbmm(x, b, x, beta=1.875)
        else:
            b = torch.baddbmm(a, a, a, beta=-4.775, alpha=2.0315)
            x = torch.baddbmm(x, b, x, beta=3.4445)
    return (x.mT if transpose else x).float()


def tiles(m, n, tile):
    """(multiplicity, short side, long side), including an unpadded remainder."""
    a, b = sorted((m, n))
    size = tile or a
    count, rest = divmod(a, size)
    if count:
        yield count, size, b
    if rest:
        yield 1, rest, b


def tiled_polar(x, tile, refine=False):
    m, n = x.shape[-2:]
    if not tile or tile >= min(m, n):
        return polar(x, refine)
    short_first = x.mT if m > n else x
    chunks, start = [], 0
    for count, a, b in tiles(m, n, tile):
        stop = start + count*a
        part = short_first[:, start:stop]
        chunks.append(polar(part.reshape(-1, a, b), refine).reshape_as(part))
        start = stop
    result = torch.cat(chunks, 1)
    return result.mT if m > n else result


def ema_alpha(step, batch, scaled=False):
    alpha = 1 - (1 - .005)**(batch / 25) if scaled else .005
    return max(1 / step, alpha)


class Optim:
    def __init__(self, model, batch=25, tile=0, scaled_ema=False, seed=101, *,
                 muon_refine=False, head_lr_mult=1.):
        if tile < 0:
            raise ValueError("Muon tile must be nonnegative")
        if not math.isfinite(head_lr_mult) or head_lr_mult <= 0:
            raise ValueError("--head-lr-mult must be finite and positive")
        self.batch, self.tile, self.scaled_ema, self.seed = batch, tile, scaled_ema, seed
        self.group = model.config.qk_group
        self.muon_refine = muon_refine
        # The measured update norm corrections apply only to the unsplit,
        # untiled dense d512 control. Other geometries keep their own gains.
        c = model.config
        self.corrections = {}
        if muon_refine and (c.width, c.layers, c.ffn, c.moe, self.group, tile,
                            c.deltanet_every, c.mhc) == (512, 12, 1408, "none", 0, 0, 0, 0):
            self.corrections = {(1536, 512): .8960, (1408, 512): .8897, (512, 1408): .9165}
        self.peer_layers = [layer for layer in model.layers if layer.peer is not None]
        self.groups, adam = {}, {}
        for name, p in model.named_parameters():
            if p.ndim == 2 and name.startswith("layers.") and not name.endswith("router.weight"):
                split = bool(self.group and name.endswith("qkv.weight") and ".delta." not in name)
                self.groups.setdefault((*p.shape, split), []).append(p)
            else:
                # Packed expert banks are matrices too, unlike the broadcast head gains.
                matrix = p.ndim == 2 or name.endswith((".expand", ".reduce", ".peer.experts", ".peer.keys"))
                lr = .008 if not matrix else .007 if name in ("tokens.weight", "tokens.lookup.weight") else .0014
                rates = (.006, .08) if name.startswith("pairs.") else (lr, .1 if matrix else 0.)
                if name == "head.weight":
                    rates = (lr * head_lr_mult, .1 / head_lr_mult)
                adam.setdefault(rates, []).append(p)
        self.adam = torch.optim.AdamW([dict(params=g, peak=lr, weight_decay=wd) for (lr, wd), g in adam.items()],
                                      betas=(.9, .96**(batch/100)), fused=next(model.parameters()).is_cuda)
        self.buffers = [ps[0].new_zeros(len(ps), m, n) for (m, n, _), ps in self.groups.items()]
        self.params = model.state_dict()
        self.ema = {k: v.clone() for k, v in self.params.items()}

    def flops(self):
        def cost(m, n):
            return sum(2*NS*count*a*a*(2*b+a) for count, a, b in tiles(m, n, self.tile))

        total = 0
        for (m, n, split), ps in self.groups.items():
            if split:
                g = 64*self.group
                total += len(ps) * (2*(n//g)*cost(g, n) + cost(n, n))
            else:
                total += len(ps)*cost(m, n)
        return total

    def split_polar(self, grad, i):
        # Reproducible reshuffling without mutable RNG state across resumes.
        d = grad.size(-1)
        gen = torch.Generator(device=grad.device).manual_seed(self.seed + i)
        perm = torch.randperm(d//64, device=grad.device, generator=gen)
        qk, v = grad.split([2*d, d], 1)
        qk = qk.reshape(-1, d//64, 64, d).index_select(1, perm)
        update = tiled_polar(qk.reshape(-1, 64*self.group, d), self.tile, self.muon_refine)
        qk = update.view_as(qk).index_select(1, perm.argsort()).reshape(-1, 2*d, d)
        return torch.cat((qk, tiled_polar(v, self.tile, self.muon_refine)), dim=1)

    @torch.no_grad()
    def step(self, i, steps, multiplier=1.):
        scale = multiplier * min((i+1)/30, 1., .03 + .97*(1-i/max(1, steps-1))/.45)
        for group in self.adam.param_groups:
            group["lr"] = group["peak"] * scale
        self.adam.step()
        beta, lr = min(.95, .85 + i/1000), .010 * scale
        for buf, ((m, n, split), ps) in zip(self.buffers, self.groups.items(), strict=True):
            grad = torch.stack([p.grad for p in ps])
            buf.lerp_(grad, 1-beta)
            grad.lerp_(buf, beta)
            update = self.split_polar(grad, i) if split else tiled_polar(grad, self.tile, self.muon_refine)
            torch._foreach_mul_(ps, 1 - .02*lr)
            factor = 1. if split else max(1., (m/n)**.5)
            factor *= self.corrections.get((m, n), 1.)
            torch._foreach_add_(ps, update.unbind(), alpha=-lr*factor)
        for layer in self.peer_layers:
            if layer.peer_load is not None:
                layer.peer.update_load(layer.peer_load)
                layer.peer_load = None
        alpha = ema_alpha(i+1, self.batch, self.scaled_ema)
        torch._foreach_lerp_(list(self.ema.values()), list(self.params.values()), alpha)
        return lr

    def state_dict(self):
        return dict(adam=self.adam.state_dict(), muon=self.buffers, ema=self.ema)

    def load_state_dict(self, state):
        self.adam.load_state_dict(state["adam"])
        for dst, src in zip(self.buffers, state["muon"], strict=True):
            dst.copy_(src)
        for name, dst in self.ema.items():
            dst.copy_(state["ema"][name])
