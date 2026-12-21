"""Run with PYTHONPATH=tests uv run --extra dev python benchmarks/cpu_batch.py.

Fresh project and SQLite store per trial. Sample summed resident memory
(including shared pages) for the dispatcher and its children on macOS/Linux.
"""
from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def trial(workers):
    from test_batch import configs
    from neurotemplate.batch import run_batch

    with tempfile.TemporaryDirectory() as tmp:
        previous = Path.cwd()
        try:
            os.chdir(tmp)
            cfg, _ = configs(Path(tmp))
            rows = run_batch([("fixture", replace(cfg, seed=s)) for s in range(4)],
                             workers, Path("out"))
            print("threads", [r["threads"] for r in rows],
                  "failures", sum(r["status"] != "complete" for r in rows), flush=True)
        finally:
            os.chdir(previous)


def measure(workers):
    start = time.perf_counter()
    process = subprocess.Popen([sys.executable, __file__, str(workers)])
    peak = 0
    while process.poll() is None:
        lines = subprocess.check_output(["ps", "-axo", "pid=,ppid=,rss="], text=True)
        memory = 0
        for line in lines.splitlines():
            pid, parent, rss = map(int, line.split())
            if process.pid in (pid, parent):
                memory += rss
        peak = max(peak, memory)
        time.sleep(.1)
    print(workers, "workers", round(time.perf_counter() - start, 2), "s",
          round(peak / 1024), "MiB", "exit", process.returncode, flush=True)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        trial(int(sys.argv[1]))
    else:
        for _ in range(3):
            for workers in (1, 2, 4):
                measure(workers)
