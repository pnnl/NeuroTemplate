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

## Known inputs in one NSSM rollout

Run each mode in a fresh interpreter.

```sh
PYTHONPATH=tests uv run --extra dev python benchmarks/rollout.py
PYTHONPATH=tests uv run --extra dev python benchmarks/rollout.py --batch
```

The fixture uses seed 7, batch size 32, a five-minute cadence, two hidden layers
of width 32 and value prediction. Each row shows the median and range of five
trials after a warmup. The fit includes ten training iterations and dev scoring.
Trajectory timings include forward and backward. Process peak RSS was 360.4 MiB
for stepwise execution and 359.8 MiB for batched execution.

| Work | Stepwise ms | Batched ms |
|---|---|---|
| Fit | 123.97 (121.81–126.90) | 72.11 (69.06–73.03) |
| 1 h | 3.53 (3.52–3.59) | 1.96 (1.92–2.01) |
| 8 h | 28.90 (28.30–29.75) | 13.82 (13.56–14.10) |
| 24 h | 86.21 (85.75–89.13) | 41.38 (40.93–42.53) |

`tests/test_known_inputs.py` compares all outputs with absolute tolerance
1e-5, parameter and input gradients with absolute and relative tolerance
1e-5, and weights after one Adam update with absolute tolerance 1e-6 and
relative tolerance 1e-5. It also verifies an ONNX package. These checks use
a trained reference model. Changing the matrix batch size can alter rounding,
which unstable recurrent systems can amplify. The optimization stays opt-in.
Linear models retain the existing behavior pending separate measurements.
