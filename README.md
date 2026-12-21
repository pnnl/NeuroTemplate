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

## CPU batches

Use config names or paths and comma-separated seeds. Each controller config
must specify its learned plant (`sysid_run_id`).

```sh
nt model batch --configs lssm nssm rc --seeds 0,1,2 --workers 4 --output comparison
nt control batch --configs comfort economic --seeds 0,1,2 --workers 4
```

Each combination of config and seed gets an independent MLflow run, checkpoint,
reportcard and log. The first command runs nine fits, up to four at once.
Each training process uses one Torch CPU thread. The worker limit defaults
to one. Use `-1` for a random seed. Duplicate seeds within a config are
rejected. Use a Python main guard in scripts.

The output directory must be new and defaults to `batch-<random id>`.
The batch updates `summary.json` as runs finish. A failed run leaves unrelated
jobs running and causes a nonzero exit. Ctrl-C stops the pool and records
unfinished jobs.

For each config with multiple seeds, the batch writes a comparison to
`summary.md` and the `aggregates` list in `summary.json`. Each metric includes
its minimum, median, maximum and sample count. Model summaries include channel
RMSE, physics pass counts and slow thermal time constants where available.
Only successful runs with finite values contribute. Incomplete groups show
the number of completed runs out of the requested total. A null unit means
the metric has no registered unit.

When migrating old YAML files, remove `ensemble_seeds`, `ensemble_workers`,
`threads` and `batch_known_inputs`. Pass the full seed list to `--seeds` and
set the concurrency limit with `--workers`. Previously tracked MLflow models
still load with the retired fields ignored.

Open-loop `nssm` training automatically evaluates the command and disturbance
networks across time before predicting outputs, independent of worker count.
Feedback, predicted-output hinges, upstream-driven blocks, custom networks and
other model families keep the ordinary rollout. See the
[CPU measurements](src/neurotemplate/docs/cpu-throughput.md) for limitations.
