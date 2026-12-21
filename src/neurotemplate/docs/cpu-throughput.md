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

One worker was fastest on this small job. In a separate review measurement
on the same hardware, eight independent MLP fits of 1,500 iterations each
benefited from more workers. Those trials used fresh interpreters, SQLite
tracking, reportcards, plots and one Torch thread per process. Memory is
sampled process-tree RSS.

| Workers | Seconds for eight fits | Peak MiB | Failed fits |
|---|---|---|---|
| 1 | 72.2, 68.0 | 936, 1310 | 0 |
| 2 | 51.9, 40.6 | 1904, 2059 | 0 |
| 4 | 29.7, 29.9 | 2935, 3085 | 0 |

Four workers cut the mean time from 70.1 to 29.8 seconds for these longer
fits, at higher memory cost. The two workloads also differ in fit count and
plotting. Measure the intended workload on the target machine before choosing
a worker count.

## Known inputs in one NSSM rollout

The library automatically batches eligible open-loop inputs. The benchmark
uses a test-only reference loop for comparison. Run each in a fresh interpreter.

```sh
PYTHONPATH=tests uv run --extra dev python benchmarks/rollout.py --reference
PYTHONPATH=tests uv run --extra dev python benchmarks/rollout.py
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
which unstable recurrent systems can amplify. The library falls back to the ordinary loop when inputs depend on predictions.
Linear models retain the existing behavior pending separate measurements.
