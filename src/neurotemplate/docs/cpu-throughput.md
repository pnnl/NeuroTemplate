# CPU measurements

Apple M4 Pro, CPython 3.12.11, one Torch thread per fit. These synthetic tests
measure the cost of the specific fixtures. They do not predict a production
workload's speedup.

## Independent fits

Run `PYTHONPATH=tests uv run --extra dev python benchmarks/cpu_batch.py`.
Each timed process builds the fixture, opens a new SQLite store and runs four
four-iteration MLP fits with seeds 0–3 including MLflow and reportcards.
The columns show three trials, including interpreter and worker startup.
Memory is the maximum observed sum of dispatcher and child RSS sampled about
every 100 ms. Shared pages can be counted more than once.

| Workers | Seconds | Peak MiB | Failed fits |
|---|---|---|---|
| 1 | 9.95, 9.89, 10.06 | 854, 864, 864 | 0 |
| 2 | 10.23, 10.24, 10.60 | 1319, 1326, 1150 | 0 |
| 4 | 11.48, 11.33, 11.83 | 1945, 1924, 1989 | 0 |

One worker was fastest on this small job. Measure longer fits on the target
machine before increasing concurrency.
