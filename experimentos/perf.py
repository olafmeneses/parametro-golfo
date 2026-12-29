"""Training-only helpers for Cauce Next. The staged prefix is optional and read-only."""
import json
import os
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
REV = "afaac338583a34e7437504a26f2bfb12f7424285"
ROWS = 500_000
SHA = (
    "1d67b287089091adb14c48a472801acd46a59b09dc51af12b0ce28c0feacd766",
    "5245348d055dec3adbf7cadacd0bdfcdd2fb10540199445fef756f55de42087a",
    "b98679d00b9703affa381d80e31a738f94112782619ec86282370cdb29259db7",
    "05645d7d2afe9f467242ebf4f2cdf2cbb3f4788e9776c73b170ffc4c84ef1de9",
)
LANGS = ("es", "ca", "gl", "eu")
CACHE = ROOT / "resultados/cache" / f"prefix-01-{REV}"
SPEC = {
    "revision": REV,
    "shards": list(SHA[:2]),
    "languages": list(LANGS),
    "rows": 2 * ROWS,
    "columns": 1001,
    "tokens": "<u2",
    "lang": "u1",
}


def open_prefix(rows=ROWS):
    """Check the manifest and both file sizes, then expose copy-on-write views."""
    if not 0 < rows <= SPEC["rows"]:
        raise ValueError("Requested prefix is unavailable")
    if json.loads((CACHE / "manifest.json").read_text()) != SPEC:
        raise ValueError("Wrong cache revision, schema or language mapping")

    def mapped(name, shape):
        path = CACHE / (name + ".bin")
        if path.stat().st_size != np.prod(shape) * np.dtype(SPEC[name]).itemsize:
            raise ValueError(f"Truncated or oversized cache: {path}")
        return np.memmap(path, dtype=SPEC[name], mode="c", shape=shape)[:rows]

    return mapped("tokens", (SPEC["rows"], SPEC["columns"])), mapped("lang", (SPEC["rows"],))


def mapped_batches(start, end, batch):
    """Match train.batches including absolute offsets and host dtypes."""
    if batch < 1 or not 0 <= start < end or (end - start) % batch:
        raise ValueError("Invalid training interval or partial batch")
    tokens, lang = open_prefix(end)
    for i in range(start, end, batch):
        yield i, torch.from_numpy(tokens[i:i+batch]).int(), torch.from_numpy(lang[i:i+batch]).long()


def chunk_ce(logits, targets, chunk=2500):
    """Chunk only CE to keep the linear backward reduction order."""
    logits = logits.reshape(-1, logits.shape[-1])
    targets = targets.reshape(-1)
    if len(logits) != len(targets):
        raise ValueError("Expected one target for every logit row")
    return torch.cat(
        [
            F.cross_entropy(a.float(), b, reduction="none")
            for a, b in zip(logits.split(chunk), targets.split(chunk))
        ]
    )


def configure_inductor_cache():
    """Reuse compiled kernels across runs unless the caller chose another directory."""
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", str(ROOT / "resultados/cache/perf_inductor"))
