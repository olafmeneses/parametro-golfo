"""Offline queue, crash and historical score checks. No CUDA or trainer import."""
import io
import json
import os
import sqlite3
import sys
import tempfile
import unittest
from contextlib import closing, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

from . import runner


WORKER = """
import json, os, pathlib, sys
out = pathlib.Path(sys.argv[sys.argv.index('--salida')+1])
assert os.environ['CUDA_VISIBLE_DEVICES'] == ''
assert 'running' in (out.parent/'scoreboard.md').read_text()
assert any(os.path.samefile(fd, out.parent/'owner.lock')
           for fd in pathlib.Path('/proc/self/fd').glob('*') if fd.exists())
with (out.parent/'trace').open('a') as trace:
    print(json.dumps([out.name, sys.argv[1:], os.environ['TORCHINDUCTOR_CACHE_DIR']]), file=trace)
if out.name == 'oom':
    print('out of memory', file=sys.stderr)
    sys.exit(137)
if out.name == 'crash':
    os._exit(22)
"""


class QueueTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.enterContext(patch.object(runner, "RESULTS", self.root))
        self.enterContext(patch.object(runner, "LOCK", self.root/"owner.lock"))
        self.enterContext(patch.object(runner, "TRAIN", (sys.executable, "-c", WORKER)))
        self.enterContext(patch.object(runner, "check_unmanaged"))
        self.enterContext(patch.dict(os.environ, CUDA_VISIBLE_DEVICES="", TORCHINDUCTOR_CACHE_DIR="/test/cache"))
        self.output = self.enterContext(redirect_stdout(io.StringIO()))
        self.enterContext(redirect_stderr(io.StringIO()))

    def test_fifo_status_crash_and_export_policy(self):
        for name, stage in (("crash", 1), ("oom", 2), ("next", 1.5), ("next", 5), ("next", 10)):
            self.assertEqual(runner.main(["enqueue", "--name", name, "--family", "dense",
                                          "--stage", str(stage), "--args", "--width 512"]), 0)
        self.assertEqual(runner.main(["run"]), 1)
        trace = [json.loads(line) for line in (self.root/"trace").read_text().splitlines()]
        self.assertEqual([x[0] for x in trace], ["crash", "oom", "next", "next", "next"])
        self.assertEqual({x[2] for x in trace}, {"/test/cache"})
        self.assertIn("--proxy-ema-only", trace[2][1])
        self.assertNotIn("--proxy-ema-only", trace[3][1])
        self.assertIn("--skip-hf-export", trace[3][1])
        self.assertNotIn("--skip-hf-export", trace[4][1])
        self.assertIn("out of memory", (self.root/"queue_logs/2.log").read_text())
        board = (self.root/"scoreboard.md").read_text()
        self.assertIn("crash | dense | 1% | failed | 22", board)
        self.assertIn("oom | dense | 2% | failed | 137", board)
        self.assertIn("next | dense | 1.5% | completed | 0", board)
        self.assertEqual(runner.main(["run"]), 0)
        self.assertEqual(len((self.root/"trace").read_text().splitlines()), 5)
        self.assertEqual(runner.main(["status"]), 0)
        self.assertIn(board, self.output.getvalue())

    def test_owner_recovery_and_duplicate(self):
        with closing(runner.connect()) as db, closing(runner.connect()) as other:
            runner.enqueue(db, "parent", "dense", 1.5, "")
            with self.assertRaises(sqlite3.IntegrityError):
                runner.enqueue(other, "parent", "dense", 1.5, "")
            with runner.owner():
                self.assertEqual(runner.claim(db)["name"], "parent")
                with self.assertRaisesRegex(RuntimeError, "owns"):
                    runner.run(other)
                self.assertEqual(other.execute("SELECT state FROM jobs").fetchone()[0], "running")
            self.assertEqual(runner.run(db), 0)
            self.assertEqual(other.execute("SELECT state FROM jobs").fetchone()[0], "interrupted")
            self.assertFalse((self.root/"trace").exists())

    def test_live_progress_ignores_partial_log(self):
        self.fixture("screen", 5.)
        (self.root/"screen/log.jsonl").write_text('{"step": 1920}\n{"step":')
        with closing(runner.connect()) as db:
            runner.enqueue(db, "screen", "dense", 15, "")
            runner.claim(db)
            self.assertIn("1920/38400 (5.00%)", runner.publish(db))

    def test_bad_arguments(self):
        for flag, value in (("--stage", "nan"), ("--stage", "101"), ("--name", "../escape"),
                            ("--args", "--salida=foo"), ("--args", "--hasta 2"), ("--args", "--dry-run")):
            with self.subTest(value=value), self.assertRaises(SystemExit):
                runner.main(["enqueue", "--name", "a", "--stage", "1", flag, value])
        runner.main(["enqueue", "--name", "a", "--stage", "1", "--args", "--scaled-ema"])
        with closing(runner.connect()) as db:
            self.assertIn("--scaled-ema", runner.command(runner.claim(db)))

    def fixture(self, name, ema, *, seed=101, start=100000, steps=38400, stage=5, raw=None):
        step = int(steps*stage/100)
        folder = self.root/name
        cut = folder/f"prueba_{step}"
        cut.mkdir(parents=True)
        recipe = dict(seed=seed, model=dict(max_position_embeddings=1000), precision="bf16", micro=25,
                      revision="r1", tokenizer="tok", plan=dict(steps=steps, batch_rows=25))
        (folder/"receta.json").write_text(json.dumps(recipe))
        data = dict(rows=[start, start+512], trained_rows=step*25,
                    tokens=dict.fromkeys(runner.LANGS, 128000), ema=dict(weighted_bits_per_token=ema))
        if raw is not None:
            data["raw"] = dict(weighted_bits_per_token=raw)
        for directory in (cut, folder):
            (directory/"proxy_eval.json").write_text(json.dumps(data))
        return cut/"proxy_eval.json"

    def test_paired_legacy_and_live_scores(self):
        self.fixture("p1_ctrl_d768", 5.27785, steps=20000, raw=5.48944)
        self.fixture("p1_d512", 5.04254)
        self.fixture("p1b_bitri", 5.04728)
        self.fixture("p2_d384", 4.96653, steps=59885)
        self.fixture("different_seed", 4., seed=102)
        self.fixture("different_window", 4., start=250000)
        self.fixture("different_stage", 4., stage=1.5)
        self.fixture("invalid", 4.).write_text("{")
        self.fixture("nan", float("nan"))
        self.fixture("expired", 4., start=1)
        (self.root/"p2_d384/proxy_eval.json").write_text("{}")
        self.assertEqual(runner.main(["status"]), 0)
        board = self.output.getvalue()
        self.assertIn("5.48944 | 5.27785", board)
        self.assertIn("5.04728 | -0.23057 | +0.00474", board)
        self.assertIn("p2_d384 | 5% | 101 | 100000–100512 | — | 4.96653 | -0.31132 | -0.07601", board)
        self.assertEqual(board.count("| p2_d384 |"), 1)
        self.assertEqual(board.count("4.00000 | — | —"), 3)
        for name in ("invalid", "nan", "expired"):
            self.assertIn(f"Skipped {name}/", board)
        self.assertEqual(board, (self.root/"scoreboard.md").read_text())


if __name__ == "__main__":
    unittest.main()
