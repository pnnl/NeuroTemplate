# Exporting

`nt export model` ships a trained surrogate and `nt export policy` a trained
policy, as a standalone package that runs without NeuroTemplate or the
training code. The export serializes the trained network
rather than reimplementing it. A trained model and policy already take
physical units in and give physical units out; whatever they do inside
(normalisation, the window layout, hidden state) is inside the exported
graphs.

```bash
nt export model  --run_id <model_run> --data data/test.csv \
                 --out delivery --format onnx
nt export policy --run_id <policy_run> --out delivery --format onnx
```

Both may write to the same `--out`, giving one package with a model and a
policy. `nt export model --help` lists the remaining flags.

## Three formats

The format decides what the recipient has to install. A package holds one
format, so a model and a policy sharing a package share it too.

| `--format` | The package needs | Runs from |
|---|---|---|
| `onnx` (default) | numpy and onnxruntime | Python |
| `torch` | numpy and torch | Python, or torch directly |
| `c` | a C compiler; numpy for the Python runner | C, or Python over the compiled C |

**`onnx` is the general-purpose choice.** ONNX is an open standard, and the
graphs use only a small, audited set of its operators.

**`torch` is for people who already have torch.** Each graph is a torch
program (`torch.export`, a `.pt2` file), which loads in plain torch with no
model code and is an ordinary differentiable module. Use it to plan through
the model with gradients, embed it in a larger model, or hand a model to a
collaborator who should not have to install NeuroTemplate at a matching
version. On Linux, a plain `pip install torch` pulls the CUDA build, several
GB; a CPU-only recipient installs from PyTorch's CPU index.

**`c` is for the smallest and fastest deployment.** The graphs are compiled
to plain C by [onnx2c](https://github.com/kraiskil/onnx2c): weights as
constant arrays, the forward pass as straight-line functions, no heap and
no I/O. The package carries a C runner around them, which suits a
microcontroller as well as a host, and a Python runner that calls the same
compiled C through ctypes. The batch is fixed at 1.

Measured on one model and one policy (macOS arm64, Python 3.11): a
grey-box zone plus an MLP power block, 13,897 parameters, history 12,
hidden state width 1, and a linear policy. Rollouts ran over a 2,004-step test
split. Installed sizes exclude the interpreter.

| | onnx | torch | c, from Python | c, from C |
|---|---|---|---|---|
| Installed to run it | 99 MB | 598 MB | 22 MB (numpy) | nothing |
| Model graphs as shipped | 195 KB | 620 KB | 600 KB of C source | 127 KB compiled |
| Model, per rollout step | 48 µs | 343 µs | 13 µs | 9 µs |
| Policy, per command | 16 µs | 93 µs | 5.5 µs | 0.3 µs |

From Python, the runner's own windowing in numpy is most of every step. A
model is small arithmetic, and the rest is per-call overhead, which C
removes. Treat these as orders of magnitude for your own models, not as
figures to quote.

## The C format needs onnx2c

The export calls onnx2c, which you build from source and put on PATH, or
name with `--onnx2c`. It also compiles the generated C with the host's
compiler (`cc`, or `CC`) to verify it. The export never installs either one.

Build onnx2c from upstream's default branch; it needs cmake and protobuf
(`brew install cmake protobuf`, or your platform's packages):

```bash
git clone https://github.com/kraiskil/onnx2c && cd onnx2c
git submodule update --init
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target onnx2c
```

Then put `build/onnx2c` on PATH. A build older than upstream commit
`3e6e214` (the fix for reductions with `keepdims=0`) generates C that disagrees
with the model on graphs that use such a reduction; the export's agreement
check refuses it, and a fresh build fixes it.

## What the package holds

```
delivery/
  README.md        what it is, what to install, how to run it
  runtime.py       the Python runner: Model, Policy
  example.py       runs the model and the policy, and times them
  validate.py      reproduces reference/ on this machine (verified exports only)
  model/           warm_start and step graphs, model.json, reference/
  policy/          the policy graph, policy.json, reference/
```

A C package adds `Makefile`, the C runner (`nt_model.c/.h`,
`nt_policy.c/.h`), `example.c`, `validate.c`, and a generated `model.h` and
`policy.h` holding each artifact's contract as C constants. `make` builds
`./example`, `./validate`, and the library `runtime.py` loads. Nothing is
compiled before it reaches the recipient.

Every file around the artifact directories is regenerated on each export.
Anything else you keep in the package directory is left alone. The graphs
ship without the debugging record torch's exporter attaches to every node,
which carried the exporting machine's file paths.

## Checked before anything is written

- **The timestep.** Each interval must match the model's step within the
  saved tolerance (default ±10 seconds). Both export commands accept
  `--timestep_tolerance_seconds`. For example, use `--timestep_tolerance_seconds 0`
  for exact spacing. In Python, `export_model(..., timestep_tolerance_seconds=2)`
  allows two seconds of deviation for each interval and the optional
  `timestep_seconds` argument. The package always records the trained step.
- **A model** is rolled out over every row of `--data`, a held-out split,
  once by the trained system and once by the staged package through its
  own runtime. For C, that means the generated code, compiled. The export
  refuses to write unless the two agree.
- **A policy** is run through the trained closed loop on the control run's
  test split. The exported policy must issue the same command for every
  window the trained one saw.
- **An MPC run** (`policy: mpc`) exports with `--format torch` and carries
  its surrogate as `model/`: it has no policy graph, and the package's
  `Policy` plans through the model at every call, as training did. A
  surrogate with a latch or a clamp is piecewise, so a one-ulp difference
  can send a window's Adam steps down another branch: the export requires
  95% of windows to plan the trained command, and `validate` the same of
  the fixture. An export that is wrong disagrees on most of them.
- **Scheduled and command-dependent bounds** (`control_bounds`) work in
  ONNX, Torch and C graph policies. Supply the current schedule in the
  reference window on every call. If limits cross, the graph marks the
  command with NaN and Python's `Policy` raises `ValueError`.
  In C, `nt_policy_act` returns 0 on success. For any nonfinite command
  it leaves the entire output array unchanged and returns the first
  invalid command's index plus one. Check the status before using the
  array. Re-export and recompile callers that used the old void signature.

Before any of these comparisons, the export and `validate` refuse what
cannot be compared: a NaN or infinity in either side, outputs or hidden
states of another shape or channel count, and a normalisation scale or
tolerance that is not positive and finite. The refusal names the graph,
the step or window, and the column or state index.

The Python validator checks each fixture's row count and column names
before comparing results. Only MPC policies can specify an agreement
share, which must be greater than zero and at most one. If the fixture
or its tolerances are damaged, regenerate the package from the saved run.

The shipped `reference/` fixtures come from the trained torch model, not
from the exported graphs. So `validate`, on the recipient's machine, checks
the whole chain: trained model, export, runtime and platform. The fixture
holds the whole of `--data` by default; `--fixture_steps` ships a shorter
one, and it is the largest part of most packages.

A model whose own rollout blows up on `--data` cannot be verified, because
float round-off grows with it. The export asks whether to write it anyway,
and with no terminal to ask on the answer is no. Such a model says
`verified: false`, warns when loaded, and ships no fixture and no
`validate`. A model that diverges on held-out data is the thing to worry
about, so the check is not loosened to fit one.

ONNX packages have been verified on Linux aarch64 and x86-64 and on macOS
arm64. Torch and C packages have been verified on macOS arm64 only.

## Using a package

```python
from runtime import Model, Policy

model = Model("model")
# {output column: array}, open loop after warm-up
forecast = model.predict(frame)
# the last history_steps rows of every column
state = model.warmup(history)
# one step; inputs holds every u and d column
state = model.step(state, inputs)

policy = Policy("policy")
# {u column: value}; it reads only the inputs policy.json lists
command = policy.act(y, u_history, d, r)
```

That is the same in every format. A policy that reads past commands takes
`u_history`, the commands applied over its last `steps` steps, ending the step before
the current one. Supply the actual applied values, including overrides, from the
first call onward. See [first moves and command history](CONTROL.md#first-moves-and-command-history).
The generated
README states each input's columns, window length and units, and covers the C
runner (C) or direct use from torch (torch).

## From Python

`neurotemplate.export.dynamics.export_model` and
`neurotemplate.export.policy.export_policy` take the objects
`load_trained_dynamics` and `load_trained_policy` return, with the same
options as the command line (`graph_format`, `exporter`, `onnx2c`, ...).
[export/cli.py](../export/cli.py) shows the calls.

## Extending the library

- **The operator list is a contract.** `ALLOWED_OPS` in
  [export/trace.py](../export/trace.py) lists every ONNX
  operator the template's models trace to, and an export using any other
  fails. A new entry is a new requirement on every recipient's runtime, and
  for C, onnx2c has to implement it, along with any casts it brings. That is
  why the ordinal head looks its levels up in floats only.
- **A new stateful family exports for free** if it implements
  `rollout_state()` and `set_rollout_state(state)`, exposing its hidden
  state as one `[batch, width]` tensor, the way `RCZone` and `GRUBlock` do.
- **`--exporter legacy`** traces ONNX with TorchScript instead of
  `torch.export`, for the onnx and c formats. Torch has deprecated it. It
  traces much faster, which the test suite uses.
