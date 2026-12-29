"""One local FIFO consumer for Cauce Next. Run from the repository root.

python -m experimentos.runner enqueue --name d512 --stage 1.5 --family dense --args "--width 512"
python -m experimentos.runner run
python -m experimentos.runner status

Enqueue the same name at a later stage with the same training options to resume.
The queue adds EMA-only through 2% and omits diagnostic HF exports below 10%.
Only use --fork-from (and optional --fork-final-scale) on the first child stage.
"""
import argparse
import fcntl
import json
import math
import os
import re
import shlex
import sqlite3
import subprocess
import sys
import tempfile
import time
from contextlib import closing, contextmanager
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "resultados/experimentos"
LOCK = Path.home() / ".cache/parametro-golfo/runner.lock"
TRAIN = (sys.executable, "-m", "experimentos.train")
CONTROLS = ("p1_ctrl_d768", "p1_d512")
LANGS = ("es", "ca", "gl", "eu")
STAGES = (1, 1.5, 2, 5, 10, 15, 25, 50, 75, 80, 90, 100)


def connect():
    RESULTS.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(RESULTS/"queue.db", timeout=15)
    db.row_factory = sqlite3.Row
    db.executescript("""
        PRAGMA journal_mode=WAL;
        PRAGMA synchronous=FULL;
        CREATE TABLE IF NOT EXISTS jobs (
            id INTEGER PRIMARY KEY, name TEXT NOT NULL, family TEXT NOT NULL,
            stage REAL NOT NULL, args TEXT NOT NULL, state TEXT NOT NULL DEFAULT 'queued',
            started REAL, finished REAL, exit_code INTEGER
        );
        CREATE UNIQUE INDEX IF NOT EXISTS active ON jobs(name, stage)
            WHERE state IN ('queued', 'running', 'completed');
    """)
    return db


def enqueue(db, name, family, stage, args):
    if not all(re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]*", s) for s in (name, family)):
        raise ValueError("Invalid run name or family")
    if name in {"queue_logs", "queue.db", "scoreboard.md"} or (RESULTS/name).is_symlink():
        raise ValueError("Run must have its own local directory")
    if not 0 < stage <= 100:
        raise ValueError("Stage must be in (0, 100]")
    argv = shlex.split(args)
    reserved = {"--salida", "--hasta", "--hasta-pct", "--dry-run", "--help", "-h", "--"}
    if any(arg.split("=")[0] in reserved or arg.startswith("-h") for arg in argv):
        raise ValueError("Pass training options only. The runner owns the output and stop")
    with db:
        cursor = db.execute("INSERT INTO jobs(name,family,stage,args) VALUES (?,?,?,?)",
                            (name, family, stage, json.dumps(argv)))
    return cursor.lastrowid


def command(job):
    argv = json.loads(job["args"])
    if job["stage"] <= 2:
        argv.append("--proxy-ema-only")
    if job["stage"] < 10:
        argv.append("--skip-hf-export")
    return [*TRAIN, *argv, "--hasta-pct", str(job["stage"]), "--salida", str(RESULTS/job["name"])]


@contextmanager
def owner():
    # Keep one inode across worktrees. A surviving worker also holds the lock.
    LOCK.parent.mkdir(parents=True, exist_ok=True)
    with LOCK.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("Another runner or worker owns the queue") from None
        yield lock.fileno()


def check_unmanaged():
    """Catch pre-queue trainers on this Linux host without opening a CUDA context."""
    for cmdline in Path("/proc").glob("[0-9]*/cmdline"):
        try:
            argv = cmdline.read_bytes().split(b"\0")
        except OSError:
            continue
        if b"experimentos.train" in argv or any(a.endswith(b"experimentos/train.py") for a in argv):
            raise RuntimeError(f"Unmanaged trainer active (PID {cmdline.parent.name})")


def claim(db):
    with db:
        db.execute("BEGIN IMMEDIATE")
        job = db.execute("SELECT * FROM jobs WHERE state='queued' ORDER BY id LIMIT 1").fetchone()
        if job:
            db.execute("UPDATE jobs SET state='running', started=? WHERE id=?", (time.time(), job["id"]))
    return job


def run(db):
    env = os.environ.copy()
    env.setdefault("TORCHINDUCTOR_CACHE_DIR", str(ROOT/"resultados/cache/perf_inductor"))
    env.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "4")
    logs = RESULTS/"queue_logs"
    logs.mkdir(exist_ok=True)
    failed = False
    with owner() as fd:
        check_unmanaged()
        # A previous supervisor died. Never replay a possibly committed cut.
        with db:
            db.execute("UPDATE jobs SET state='interrupted', finished=? WHERE state='running'", (time.time(),))
        publish(db)
        while job := claim(db):
            print(f"#{job['id']} {job['name']} {job['stage']:g}% running", flush=True)
            publish(db)
            code, state = None, "interrupted"
            try:
                with (logs/f"{job['id']}.log").open("ab") as log:
                    try:
                        child = subprocess.run(command(job), cwd=ROOT, env=env, pass_fds=(fd,),
                                               stdout=log, stderr=subprocess.STDOUT, check=False)
                        code = child.returncode
                    except (OSError, ValueError) as exc:
                        log.write(f"{exc}\n".encode())
                state = "completed" if code == 0 else "failed"
                failed |= state == "failed"
            finally:
                with db:
                    db.execute("UPDATE jobs SET state=?, finished=?, exit_code=? WHERE id=?",
                               (state, time.time(), code, job["id"]))
                publish(db)
                print(f"#{job['id']} {state} (exit {code})", flush=True)
    return int(failed)


def read_json(path):
    data = json.loads(path.read_text())
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object")
    return data


def score(path, recipe):
    """Match EMA on the same cut, data, context/seam policy and evaluation batch."""
    data = read_json(path)
    plan, model = recipe["plan"], recipe["model"]
    step, extra = divmod(data["trained_rows"], plan["batch_rows"])
    start, end = data["rows"]
    counts = tuple(data["tokens"][lang] for lang in LANGS)
    if (extra or not 0 < step <= plan["steps"] or not data["trained_rows"] <= start < end <= 2_000_000
            or min(counts) <= 0 or sum(counts) != 1000*(end-start)):
        raise ValueError("Invalid proxy rows")
    stage = data.get("stage")
    if stage is None:
        # Legacy scores only record rows. Recover a standard rung when its
        # floored stop identifies it uniquely (e.g. 2994/59885 is the 5% cut).
        matches = [p for p in STAGES if plan["steps"]*Fraction(str(p))//100 == step]
        stage = matches[0] if len(matches) == 1 else 100*step/plan["steps"]
    elif not 0 < stage <= 100 or (stage != 100*step/plan["steps"]
                                 and plan["steps"]*Fraction(str(stage))//100 != step):
        raise ValueError("Score does not match the requested cut")
    if path.parent.name.startswith("ck_"):
        pct = int(path.parent.name[3:])
        if plan["cuts"][str(pct)]["step"] != step:
            raise ValueError("Wrong official checkpoint")
        stage = pct
    elif path.parent.name.startswith("prueba_") and path.parent.name != f"prueba_{step}":
        raise ValueError("Wrong diagnostic checkpoint")
    context = model.get("context", model.get("max_position_embeddings", 1000))
    key = (stage, recipe["seed"], start, end, counts, recipe["revision"], recipe["tokenizer"],
           recipe["precision"], context, context == 2000 and bool(model.get("local_window")),
           data.get("micro", min(recipe["micro"], 8)))
    hash(key)  # Reject malformed nested metadata before indexing the controls.
    ema = data["ema"]["weighted_bits_per_token"]
    raw = data.get("raw", {}).get("weighted_bits_per_token")
    if not math.isfinite(ema) or (raw is not None and not math.isfinite(raw)):
        raise ValueError("Nonfinite score")
    return key, ema, raw


def leaderboard():
    rows, warnings = [], []
    for path in sorted(RESULTS.glob("*/receta.json")):
        folder = path.parent
        try:
            recipe = read_json(path)
            cuts = [p for p in folder.glob("*/proxy_eval.json")
                    if re.fullmatch(r"(ck|prueba)_\d+", p.parent.name)]
            if not cuts and (folder/"proxy_eval.json").exists():
                cuts = [folder/"proxy_eval.json"]
            for cut in cuts:
                try:
                    rows.append((folder.name, *score(cut, recipe)))
                except (KeyError, ValueError, TypeError, AttributeError, ArithmeticError, OSError) as exc:
                    warnings.append(f"Skipped {cut.relative_to(RESULTS)} ({exc})")
            if not cuts and (folder/"resumen.json").exists():
                warnings.append(f"{folder.name} completed without a proxy")
        except (ValueError, OSError) as exc:
            warnings.append(f"Skipped {folder.name} ({exc})")
    controls = {(name, key): ema for name, key, ema, raw in rows if name in CONTROLS}
    lines = ["## Proxy scores (weighted bits/token, lower is better)", "",
             "| Run | Stage | Seed | Window | Raw | EMA | Δ p1_ctrl_d768 | Δ p1_d512 |",
             "|---|---:|---:|---|---:|---:|---:|---:|"]
    for name, key, ema, raw in sorted(rows, key=lambda row: (row[1][0], row[2], row[0])):
        stage, seed, start, end = key[:4]
        raw_text = "—" if raw is None else f"{raw:.5f}"
        deltas = [f"{ema-controls[c, key]:+.5f}" if (c, key) in controls else "—" for c in CONTROLS]
        lines.append(f"| {name} | {stage:g}% | {seed} | {start}–{end} | {raw_text} | {ema:.5f} | "
                     + " | ".join(deltas) + " |")
    return lines + ["", "Δ = EMA minus matched control. — means unavailable.", "", *warnings]


def progress(name):
    """Report the latest complete log entry, even during a buffered write."""
    folder = RESULTS/name
    try:
        steps = read_json(folder/"receta.json")["plan"]["steps"]
        with (folder/"log.jsonl").open("rb") as log:
            log.seek(max(0, os.fstat(log.fileno()).st_size-4096))
            for line in reversed(log.readlines()):
                if line.endswith(b"\n"):
                    rec = json.loads(line)
                    return f"{rec['step']}/{steps} ({100*rec['step']/steps:.2f}%)"
    except (OSError, ValueError, KeyError, TypeError, ArithmeticError):
        pass
    return "starting"


def publish(db):
    lines = ["# Cauce Next", "", *leaderboard(), "", "## Queue", "",
             "| ID | Run | Family | Stage | State | Exit | Wall (s) | Live progress |",
             "|---:|---|---|---:|---|---:|---:|---|"]
    for job in db.execute("SELECT * FROM jobs ORDER BY id"):
        elapsed = (job["finished"] or time.time()) - job["started"] if job["started"] else None
        wall = "—" if elapsed is None else f"{elapsed:.1f}"
        code = "—" if job["exit_code"] is None else job["exit_code"]
        live = progress(job["name"]) if job["state"] == "running" else "—"
        lines.append(f"| {job['id']} | {job['name']} | {job['family']} | {job['stage']:g}% | "
                     f"{job['state']} | {code} | {wall} | {live} |")
    board = "\n".join(lines) + "\n"
    with tempfile.NamedTemporaryFile(dir=RESULTS, mode="w", delete=False) as tmp:
        tmp.write(board)
        tmp.flush()
        os.fsync(tmp.fileno())
    Path(tmp.name).replace(RESULTS/"scoreboard.md")
    return board


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="action", required=True)
    add = sub.add_parser("enqueue")
    add.add_argument("--name", required=True)
    add.add_argument("--stage", type=float, required=True)
    add.add_argument("--family", default="other")
    add.add_argument("--args", default="")
    sub.add_parser("run")
    sub.add_parser("status")
    # argparse otherwise treats a single training flag as a runner option.
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--args" in argv:
        i = argv.index("--args")
        if i+1 < len(argv):
            argv[i:i+2] = ["--args=" + argv[i+1]]
    args = parser.parse_args(argv)
    try:
        with closing(connect()) as db:
            if args.action == "enqueue":
                job_id = enqueue(db, args.name, args.family, args.stage, args.args)
                print(f"Queued #{job_id} {args.name} at {args.stage:g}%")
            elif args.action == "run":
                return run(db)
            else:
                print(publish(db), end="")
    except (ValueError, RuntimeError, sqlite3.Error) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    sys.exit(main())
