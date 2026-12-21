# NeuroTemplate

Learn a dynamics model of a system from its time-series record, train a
controller against that model, and ship either one as a small package that
runs without this library. Built on PyTorch; its rollout and training
core began as a copy of [Neuromancer](https://github.com/pnnl/neuromancer)'s.

**Before preparing data**, align each row with the physical interval. For the
step from 13:00 to 13:05, use the command, disturbance and tariff at 13:00
with the meter, temperature and comfort band at 13:05. A movement penalty
also needs the command actually applied before 13:00. See
[interval timing and command history](src/neurotemplate/docs/CONTROL.md#interval-timing).

**Choose consistent units and scales for your project.** Column names may
include labels like `Heat [kW]` for plots and exported metadata. Calculations
use the supplied numbers. Control integrals use elapsed hours.

```bash
uv init my_app && cd my_app
uv add "NeuroTemplate @ git+https://github.com/pnnl/NeuroTemplate"
uv run nt init                     # data.yaml, hook menus, configs, data/, guides/ (a minute)
uv run python guides/make_data.py  # a practice record, to try the guides on first
# then open guides/1-first-model.md
```

That installs the tip of `main`, which is kept stable to develop against; `uv.lock`
keeps the application on that commit until `uv lock --upgrade-package neurotemplate`.
[INSTALL.md](src/neurotemplate/docs/INSTALL.md) has the details. The command is `nt`; the
Python package is `neurotemplate`, so `import neurotemplate`, not `import nt`.

**Start with `guides/1-first-model.md`**, which `nt init` writes into your
project ([the same files](src/neurotemplate/template/guides/)). Each guide is a
few minutes of steps for one thing: a first model, an RC network for a zone, a
thermostat, several zones, a first controller, an export, physics checks, a
controller that pays for energy. The references are `nt docs`, the same text as
[src/neurotemplate/docs/](src/neurotemplate/docs/).

## CPU batches and ensembles

From an initialized project, supply config names or paths and explicit base seeds.
Each control config needs its own learned plant ID (`sysid_run_id`).

```sh
nt model batch --configs lssm nssm rc --seeds 0,1,2 --workers 4 --output comparison
nt control batch --configs comfort economic --seeds 0,1,2 --workers 4
nt model train --config example --set ensemble_seeds=8 --set ensemble_workers=4
```

The last command fits eight members, up to four at once. A batch uses a single
`--workers` limit across all configs, seeds and members, overriding individual
`ensemble_workers` budgets. Both limits default to one. Parallel jobs require
CPU. Each process uses one Torch thread by default (`--set threads=2` changes
it). With `threads: null`, a batch divides the CPU count by the worker limit,
rounded down to at least one thread per process. A standalone parallel ensemble
uses the smaller of the worker limit and the member count as the divisor.
Use a Python main guard when launching processes from scripts.

The batch prints the expanded seeds before launch. Each base seed owns one
tracking run, checkpoint and report. Additional members use consecutive seeds
and contribute to the spread in seed order. Use `-1` for a random base seed.
Overlapping seeds for the same config produce a warning.

The output directory must be new and defaults to `batch-<random id>`.
It holds one log per fit and an updated `summary.json` with run IDs, seeds,
timings, metrics, units and failures. A null unit means it was unspecified. A failed member fails its ensemble.
Other jobs continue and the batch exits unsuccessfully. Ctrl-C stops the pool
and records unfinished jobs. Startup and tracking costs can outweigh parallel
speedups for short fits. Measure with `benchmarks/cpu_batch.py`.

For open-loop `nssm` training, `--set batch_known_inputs=true` computes the
command and disturbance networks across time before predicting outputs.
This is independent of worker count. It defaults to false. Feedback,
predicted-output hinges, upstream-driven blocks, custom networks and other
model families keep the ordinary rollout. See the
[CPU measurements](src/neurotemplate/docs/cpu-throughput.md) for limitations.
