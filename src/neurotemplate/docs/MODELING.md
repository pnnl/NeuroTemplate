# Modeling

`nt model train` learns a surrogate of your system from its record: given a
window of recent outputs `y`, controls `u` and disturbances `d`, predict the
next output, then feed that prediction back to forecast as far as you need.
A controller is later trained against that rollout, so the surrogate is
judged on how it behaves over many steps, and in states the data never
visited, not only on its one-step error.

The column roles are yours to set, in `data.yaml`. `Y` is what a controller or its
objective needs, `U` is what a controller can command, and `D` is what you could know
without the plant, such as weather or schedules, since a policy is later fed
`D` from a forecast. `R` declares controller references such as prices and comfort limits.
The model ignores both R and unassigned columns.

**Timing, by role.** `Y` at row t is sampled at t, or measured over the step
that ends at t (a meter). `U` and `D` at row t are held over the step that
starts at t, `[t, t+1)`: the command applied, the weather in force. The
library assumes this and never shifts a column; a column recorded the other
way is shifted in your prep script. See [interval timing](CONTROL.md#interval-timing)
for prices, meters, comfort bands and the first command.

## What you provide

Column roles, in `data.yaml`. That is all a run needs: the default black box runs on them.
`nt docs hooks` lists the hooks, all optional, where you change the model; `nt docs config`
every setting. Each run prints what you set apart from the defaults it used.

```bash
nt model train --set iters=6000 --set ensemble_seeds=3   # one-off overrides
nt model train --config debug                            # 4 steps, to the end
```

A misnamed column or a bad hook stops any run in its first seconds. `debug.yaml` is for
code that runs only at the end, after training: a `sub_plot` hook, the physics scenarios
a `synth_cfg` sets up, or the library's own plotting and saving.

## What the model reads: `past` and `spinup`

`past` is how far before the current step the model reads: one time for every column, or
a table, a column it does not name reading the current row only. Unset, 3 steps.

```yaml
past:
  "Tank Temperature [degC]": 1h      # syntax, not values
  "Ambient Temperature [degC]": 15m
```

Windows are times everywhere, `5h`, `20m`, `1h30m`, `6s`, `100ms`, `10us`: one that is not a whole
number of the data's steps is a loud error, once the data has loaded. A table says what learned
maps read, each column at its own lag. A `gru` reads one lag for every column it reads,
because its window is its warm-up. The build refuses a lag no block actually reads, and a hinged
setpoint lagged further back than its zone. The reportcard lists the lags each block reads.

`spinup` is the record a model that keeps state starts from, beyond what `past` asks: an
`rc_network`'s filter places its hidden nodes from it. Unset, a day for a model with an
`rc_network` block, nothing otherwise. The thermal blocks are not in the table.

The deeper of the two is the seeded history before the first prediction, and the rows an exported
model takes. Rollouts then predict `horizon` past it in training and on dev, and `test_horizon` on
test. Training windows start at any row of the records, drawn afresh at every step; dev windows
start `dev_stride` apart, a whole horizon by default; test windows `test_stride`, a whole test horizon.

## Model families

| `model` | Kind | What it is |
|---|---|---|
| `mlp` | black box | one network over the flattened `[y, u, d]` window |
| `nssm` | black box | separable: `fy(y) + fu(u) + fd(d)`, each a network |
| `lssm` | black box | the same, linear |
| `gru` | black box | recurrent, with memory that outlives the input window |
| `rc_network` | grey box | a thermal zone: a declared RC network, driven by a commanded input or another block's output, all physical |
| `thermostat` | grey box | setpoints to heat: a tracker or latch with physical parameters, a block of its own |

`nssm` and `lssm` give each history its own map. `fy` reads only the Y rows of the window,
`fu` only the U rows, `fd` only the D rows, each at the lags `past` sets, and the step is
their sum, plus the newest Y at `predicts: increment`. In `nssm` each map is a network, so
the step is nonlinear in each history but has no cross terms: a command whose effect depends
on the zone's state (a `u·y` product) cannot be expressed. In `lssm` each map is linear with
a bias, so the step is a linear autoregressive model with exogenous inputs (ARX) over those
lags, `Σ A_k y[t−k] + Σ B_k u[t−k] + Σ C_k d[t−k] + c`, in the model's normalised units.

The black boxes are fully legitimate, particularly with gradient constraints (`grad_path`),
and often fit best. Nothing bounds their long rollouts, so read the stability and physics
sections of the reportcard before planning against one.

### rc_network and thermostat: a thermal zone you can read

```
setpoints ─[thermostat block]→ heat ─[rc_network block]→ zone temperature
                heat from a U ───────[rc_network block]→ zone temperature
```

Two blocks, each one signal, neither knowing the other exists. What the zone is
driven by is data prep: delivered heat (metered from supply flow and temperature,
or estimated from the stage and the equipment's capacity), in kW, positive heating,
or metered electric power through a gain that is its COP.

- **`rc_network`.** `Y` is the zone temperature alone. Its network's inputs are a
  `driven_by` column (the heat a thermostat block produced this step), a `U` (a
  commanded heat) or a `D`. `ambient` is the outdoor temperature it conducts to.
- **`thermostat`.** `Y` is the heat, `U` the setpoints it follows, `reads` the zone,
  `D` and `ambient` the outdoor temperature, which some of its forms read.

**RC input scale.** The model uses the columns you assign. It does not check
that a column represents heat or infer a conversion from its name. For example,
a column named `Price` assigned as the sole heat input enters the equations
with the same default gain as `Heat [kW]`. You choose physically meaningful
inputs and scales.

Scaling every C and gain up and every R down by the same
factor leaves every prediction where it was, so temperature alone places only
gain / C. A zone's one heat input (its `driven_by` column, else its one U) is
therefore taken as kW reaching the zone, its gain pinned at 1, which makes C (kWh/K)
and R (K/kW) physical; a heat off by a fifth puts C and R off by a fifth. `scale`
overrides it: `{"Power [kW]": 3.0}` for a power behind a known COP of 3,
`{"C_Ti": ...}` for a capacitance from design data (the power's gain is then fitted,
as a COP), and any zone with more than one heat candidate must declare it. The
fit's starting values assume kW, so keep the heat in kW rather than rescaling it
here. A network that pins nothing is refused.
Everything inside is physical:

- **The network** is capacitances (kWh/K) and resistances (K/kW) between the
  zone air, hidden nodes such as the building's mass or envelope, and the
  outdoors, with each input entering one node. Stable for any positive
  values, and its time constants read in hours.
- **The thermostat** maps each setpoint and the zone to the heat delivered:
  a tracker with a gain, an offset and a capacity per side, optionally
  capacity linear in outdoor temperature, a second stage, or a latch. Its
  gain is held under its `gain_limit`, `C_zone / dt`, the bound past which the
  discrete loop would ring.
- **The hidden nodes are filtered, not guessed.** The first call of a rollout runs
  a Kalman filter over the `spinup` window, driven by the recorded inputs,
  and leaves every node where the record puts it. After that the zone needs one
  row: the nodes carry over.

Two commands write the declarations, so they come from the data rather than
from guesses:

- `nt data ladder` fits a ladder of networks (Bacher & Madsen 2011) to the
  record by maximum likelihood at a coarse step, 30 min by default, and
  picks one by likelihood-ratio tests. It prints the chosen network, its time constants and the file it saved; with `-v`, its card prints every rung's
  likelihood, BIC, whiteness and 24 h error on dev, and the snippet it saves
  holds each C and R as a box from its error bar. An agent's own network
  (`--candidate file.json`) goes through the same tests. It fits every block
  whose `params` names an `rc_network` file, and needs no setpoints. It does not select a node the record cannot place: an infinite error bar,
  or a time constant longer than the record. Each zone is selected on its
  own, so zones can end up with different networks. Every gain
  input is fitted ≥ 0: give it as non-negative indicators or schedules.
- `nt data thermostat --cooling COL --heating COL` fits the thermostat's
  forms one step at a time and rolls each out 24 h on dev through the
  declared network, with the error split by regime (satisfied, tracking,
  saturated).

```python
"hvac": {"Y": ["Delivered Heat [kW]"], "U": ["Cooling SP", "Heating SP"],
         "D": ["Outdoor Temp"], "ambient": "Outdoor Temp",
         "reads": ["Zone Temp"], "model": "thermostat",
         "params": {"thermostat": "ladder/hvac.thermostat.json"}},
"zone": {"Y": ["Zone Temp"], "U": [],
         "D": ["Outdoor Temp", "Solar", "Occupied"],
         "driven_by": ["Delivered Heat [kW]"], "model": "rc_network",
         "ambient": "Outdoor Temp", "solar": "Solar",
         "params": {"rc_network": "ladder/zone.json"}},
# commanded: the heat is the zone's U, and there is no thermostat block
"zone": {"Y": ["Zone Temp"], "U": ["Heat Command [kW]"],
         "D": ["Outdoor Temp", "Solar", "Occupied"], "model": "rc_network",
         "ambient": "Outdoor Temp", "solar": "Solar",
         "params": {"rc_network": "ladder/zone.json"}},
```

`ladder/zone.json`, what `nt data ladder` writes and `params: {rc_network: ...}` takes. Each
parameter is a number (pinned) or `[low, high]` (a box); C in kWh/K and R in K/kW for a heat in kW:

```json
{"nodes":  {"Ti": [1.5, 1.6], "Tm": [19, 21]},
 "edges":  {"Ti-Tm": [0.39, 0.41], "Ti-ambient": [2.9, 3.1]},
 "inputs": {"Heat [kW]": {"Ti": 1.0}, "Solar": {"Ti": [0.003, 0.005]}},
 "noise":  {"Ti": 0.01, "Tm": 0.01, "sensor": 0.05},
 "time_constants_h": [[0.5, 0.01], [40, null]]}
```

`Ti` is the node the zone temperature reads, `ambient` is the block's `ambient` column, and an
input may enter several nodes. `noise` is the Kalman filter's. `time_constants_h` is a record, not a
declaration: the fit's `[value, error bar]`, null where the record does not place one, which the
reportcard holds a later fit against.

Training then fits every parameter inside its box by the rollout loss. That
is the fine fit: the likelihood at 5 min chases sensor noise and cycling and
shortens the slow mode, the rollout loss seeded by the filter does not. The
reportcard prints the time constants beside the ladder's and flags one the
training moved outside three of its error bars.

### Blocks: one model, a family per group of outputs

A block is a group of `Y` columns with its own sub-model: its own
parameters, family and hidden state. Declaring blocks in `block_mapping` is
how one model holds, for example, a thermostat, an `rc_network` zone and an
`mlp` power meter on the heat the thermostat delivers:

```python
def block_mapping(nm_mapping, cfg):
    return {
        "hvac":  {"Y": ["Delivered Heat"], "U": ["Cooling Setpoint"],
                  "reads": ["Zone Temperature"], "model": "thermostat", ...},
        "zone":  {"Y": ["Zone Temperature"], "U": [],
                  "driven_by": ["Delivered Heat"], "model": "rc_network", ...},
        "power": {"Y": ["Total Power"], "U": [],
                  "driven_by": ["Delivered Heat"],
                  "model": "mlp", "predicts": "value"},
    }
```

- `Y` must partition exactly: every output in one block, none twice.
- A `U` column no block claims is shared by all of them, as one air handler
  serving several zones is. `D` has no partition rule.
- `reads` lets a block see another block's output as of the row before the step.
- `driven_by` lets it see that output as of this step: the block runs after its
  producer, and the column's rows mean what a `U`'s do, row j held over the step
  from j to j + 1, the last row what the producer just wrote. A heat is `driven_by`:
  a meter or a zone reading it through `reads` is a step late. A cycle of
  `driven_by` is refused; close a loop through `reads`, as a thermostat does.
- `predicts` lets a block say whether its output is an `increment` on the last row or the
  `value` itself, whatever the run's `predicts` says. A meter says the value: as an
  increment it integrates its own errors.

There is no conduction between blocks: they interact only through shared
inputs, `reads` and `driven_by`.

**Picking a family takes one line.** Without a hook, the model is one block over
every column. With one, a block takes its family from the first of these that
names one, and every run prints which it took and from where:

1. `block_models: {zone: nssm}` in the config;
2. the block's own `model` in `block_mapping`;
3. `model` in the config.

So a hook that names no families swaps every block by changing `model`, and any
one block by a line of `block_models`. Any family can sit in any block. `params`
is keyed by the family that reads it, `{"rc_network": ...}` or `{"thermostat": ...}`,
so a block keeps its priors while it is swapped out of that family. The columns a
family needs still have to be declared: a block swapped into `gru` needs one lag
for every column it reads, and the build says so.

### Declaring what a column is

A block can also say what its input columns are. The model then gets that
physics instead of having to learn it:

| Declaration | Acts in | Does |
|---|---|---|
| `inputs: {setpoint: {target: zone, map: nrelu}}` | every family | the setpoint hinge: replaces a setpoint with the thermostat's clamped error against the block's own state, `relu(zone − setpoint)` for `nrelu` and `relu(setpoint − zone)` for `relu`, computed from the model's own prediction during a rollout. A setpoint above the zone is then free in the surrogate, as it is in the plant. The gradient stays alive on the inactive side, so a controller can learn to leave it. |
| `ambient`, `scale`, `solar` | `rc_network`, `thermostat` | the outdoor temperature the network conducts to, what sets its units (default: its one heat input, in kW), the irradiance the ladder may route into more than one node |

Nothing is inferred from column names. A declaration changes the
physics but not the shapes, so a wrong one shows only in the reportcard.

### Your own model

Any model that fits one contract gets the rest of the library: training,
the reportcard and physics checks, reload, control and export.

```
model(y, u, d) -> y_next
  y  [batch, history_steps, ny]   the last history_steps outputs, oldest first
  u  [batch, history_steps, nu]   the matching inputs; row -1 drives this step
  d  [batch, history_steps, nd]   the matching disturbances
  -> [batch, ny]                  the next outputs
```

Every value is in your data's own units. Register a builder by name in
`nt_model.py` and set `model` to that name:

```python
def custom_models():
    return {"my_zone": lambda cfg, nm_mapping, norm_stats: MyZone(...)}
```

It is the same contract the built-in families are behind: each is a
`stepper.Stepper` (normalise, setpoint hinges, core, increment, heads, physical
units) around a core, and the pieces are yours to use. A short `forward` over
them is the natural way to write what blocks cannot say, such as a signal no
column records:

```python
from neurotemplate.modeling.contract import named_columns
from neurotemplate.modeling.thermal import RCZone, thermostat

class Building(nn.Module):
    def __init__(self, nm_mapping, window, dt_h):
        super().__init__()
        self.columns = nm_mapping
        self.hvac = thermostat(json.load(open("ladder/hvac.thermostat.json")))
        zone = json.load(open("ladder/zone.json"))
        self.zone = RCZone(zone, ["Heat"], window, dt_h)

    def forward(self, y, u, d):
        c = named_columns(self.columns, y, u, d)
        heat = self.hvac(u[:, -1], c["Zone"][:, -1])
        # A meter reports a step late; `heat` is the step being taken.
        held = torch.cat([c["Heat"][:, 1:], heat[:, None]], dim=1)
        zone = self.zone(c["Zone"], c["Outdoor"], held)
        return torch.stack([zone, heat], dim=-1)
```

- It is one `torch.nn.Module` over every column, so `block_mapping` returns
  `None`: blocks are the built-in families' structure. A bound goes inside the
  model, or in a `head_stack` it owns, as a `Stepper` does when handed one; a head
  declared in `output_heads` that the model does not own is refused.
- State that outlives the window (a filtered mass, a latch) goes through two
  methods, `rollout_state()` and `set_rollout_state(state)`, the state one
  `[batch, width]` tensor. When the state is `None` the model is cold and
  seeds it from its window; the library resets it between rollouts and
  lifts it into the exported graphs.
- To fit it from data it must be differentiable: at `lr > 0` training
  refuses a trainable parameter with no gradient path to the loss (freeze
  one on purpose with `requires_grad_(False)`). A controller trains or plans
  through its gradient with respect to U, so `nt control train` refuses a
  model with no gradient path to U. For a fixed model, set `lr: 0`:
  nothing trains, the run is the model as built, and the reportcard says
  so. The training loss scores each output scaled by its
  `norm_stats` stretch. `stepper.Stepper` puts a core that computes in
  normalised units behind the contract, as the built-in families are.
- The sampled gradient penalty differentiates its contract call, from cold.
  Export to ONNX or C needs the operators in `export.trace.ALLOWED_OPS`;
  `--format torch` takes any.
- The run keeps a copy of the hooks file, so the model's code travels with
  it. Keep it in that one file.

## What every run reports

`reportcard.md` opens with a verdict, one line per instrument, then reports
exceptions rather than inventories: healthy channels are counted, the worst
are named. Each instrument's full output is a JSON file in the run's
`results/` folder, and the headline numbers are MLflow metrics. Read each
against the previous run or against persistence, not against a fixed
threshold.

- **Accuracy**: rollout RMSE over `test_horizon` beside persistence
  (holding the last measured state), and skill, 1 − RMSE / persistence. At
  or below 0 the model adds nothing to a copy-forward.
- **Whiteness** of the one-step-ahead residuals, every test step predicted
  from the recorded history before it: the autocorrelation function and the
  cumulated periodogram (Bacher & Madsen 2011). A model that has a channel's
  dynamics leaves white noise; what it leaves instead is grouped by the
  period holding the most residual power. Under an hour is a missing fast
  state or lag, daily is a daily driver no input carries (occupancy,
  internal gains), the longest periods a slow drift.
- **Physics checks**, when `synth_cfg` describes the thermal states. They
  test four things in synthetic states the data never contains:
  equilibrium, step response, reachability and free decay, each answered in
  physical units. A failed step response means not to plan against this
  surrogate. A small equilibrium drift after an honest attempt is worth
  noting and moving past. What the other outputs did in each scenario is in
  `results/readout_channels.json`.
- **Rollout** flags channels that ramp while the observations do not.
  The stability artifact includes descriptive endpoint movement and the
  signed slope of prediction minus observation in channel units per hour.

Test error is measured on the excitation in your data, which is rarely
where a controller will drive the plant. The rollout and physics sections
are the better guide to a surrogate for control.

### Model response to commands

For models with command inputs, open `results/command_response.html` on
the model training run. Select a command and output to see the mean change
in output per unit of command at each delay over the next hour (rounded to
the nearest timestep, at least one step). The plot and `command_response.json`
cover every command and output of the primary model, even with plotting off.

Training samples up to 256 histories across training files. Up and down
pulses change the current command by 1% of its observed training range,
shortened at the limits. Subsequent commands and disturbances hold their
original current values as the model feeds its predictions back. Unsupported
probes are excluded from the mean and counted in the JSON. The JSON also
gives the number of histories sampled from each file in training order.

To check specific control bounds directly, call
`metrics.sensitivity.command_response(system, frames, mapping, device,
outputs=["Zone"], steps=12, bounds=cfg.control_bounds, norm_stats=stats)`.

## Preparing the record

The loader allows **10 seconds of jitter per interval** by default. A
five-minute model accepts 290 through 310 seconds between adjacent rows.
Timestamps must increase strictly. The loader keeps the original timestamps
and elapsed times without filling gaps or resampling.

For a new model, the median interval of the first training file sets the
nominal step for every split. A trained model keeps its saved step. Window
durations must still span a whole number of nominal steps.

Set `timestep_tolerance_seconds: 2` in a model or control config, or pass
`--set timestep_tolerance_seconds=2` when training. Use zero for strict
spacing. Choose a tolerance smaller than your sampling interval to catch
missing samples, especially for high-frequency data.

`neurotemplate.prep` has small functions for cleaning a
record yourself. They work on a pandas Series or DataFrame with a
DatetimeIndex, and the library never calls them:

```python
from neurotemplate.prep import average, expand, fill_gaps, smooth

df = average(raw, "5min")                          # onto an even grid
df = fill_gaps(df, "15min")                        # interpolate short NaN runs
tariff = expand(hourly_tariff, "5min", "hold")     # a held quantity
hourly_oat = hourly_oat.fillna(smooth(hourly_oat, period="1D"))  # longer gaps
oat = expand(hourly_oat, "5min", "quadratic")      # a smooth physical one
```

`smooth` needs the `prep` extra. `nt data plot FILE` shows a record as
recorded, one channel at a time, gaps as breaks in the line; run from the
application directory, its channel list is grouped by `data.yaml`'s roles
(`--column C --output P.png` writes one channel to an image instead). Before
training, `nt data ladder` and `nt data thermostat` report a thermal zone's network and
thermostat (see "rc_network"). All are advice, not checks. Deriving or shifting a column
belongs in your prep script.

## Compare saved models

Run from the project with the source MLflow store.

```bash
nt model compare RUN_A RUN_B RUN_C --test data/october.csv
nt model compare RUN_A RUN_B --test data/a.csv data/b.csv --horizon 6h --stride 1h --name hourly
```

Supply one or more test CSVs. Each checkpoint must load with its saved hooks
and use the same sampling interval. The CSVs must include all required inputs
and outputs. Comparison reloads each model with its own history, spinup and
training normalization and scores shared outputs at identical forecast leads.

The forecast horizon and time between origins each default independently to
24 hours, regardless of the training settings. Both must be whole multiples
of the timestep. Each file starts after the longest initialization. Only
complete windows are scored and no forecast crosses a file boundary.
Lead one ends one interval after the last observed value. Commands and
disturbances apply at interval start. Shift endpoint heat measurements back
one row within each file before using them as a drive. Recorded future
inputs make these diagnostic replays.

Open the new run in the MLflow experiment `model_comparisons`. Under
`comparison/`, start with `summary.html` and select an output. Open
`trajectories.html` to inspect one origin at a time with aligned residuals.
`forecast_errors.html` shows RMSE, MAE and signed bias at each lead across
all origins. Color identifies the model and line style identifies the metric.
Download the HTML files together to use the links and interactive plots
offline if the UI blocks scripts. The data folder contains paired forecasts,
summary scores, per-window scores with signed error growth per hour and
per-lead scores. Overlapping forecasts count separately. A blank
first-hour score means the horizon does not cover an hour. Skill is
one minus RMSE divided by persistence RMSE and is unavailable for an
exact persistence baseline.

For one release `test_rmse` aliases the unitless `test_normalized_rmse`.
Use `metrics.get("test_normalized_rmse", metrics.get("test_rmse"))` to
read either generation. Channel RMSEs retain physical units. The
`results/metric_keys.json` artifact maps tracking keys to raw labels.

## Rescoring, scripting

```bash
# Score a run on other data.
nt model load --run_id <run> --data data/next_week.csv
```

Each interval is checked against the trained timestep. Override the saved
tolerance with `--timestep_tolerance_seconds 2` on `nt model load` or with
`evaluate_run(..., timestep_tolerance_seconds=2)`. Older runs default to
10 seconds. Resample data on a different grid in your prep script.

From Python, each command is one call, and a training call opens and closes
its own MLflow run:

```python
from neurotemplate.common.config import load_config
from neurotemplate.modeling.config import ModelingConfig
from neurotemplate.modeling.load import evaluate_run, load_trained_dynamics
from neurotemplate.modeling.train import train_model

cfg = load_config("model_configs/modeling.yaml", ModelingConfig, {"iters": 500})
run = train_model(cfg)                           # run.run_id, run.test_results
results = evaluate_run(run.run_id, ["data/next_week.csv"])
dyn_sys, cfg, nm_mapping, norm_stats = load_trained_dynamics(run.run_id)
```

`load_config` is `--config` plus `--set`. Scoring always uses the run's own
normalization, never statistics fitted to the new data.

Anyone can search over `train_model` themselves: it is one call. A training call sets two
process-wide torch settings from its config, as the command line does: the CPU thread count
(`threads`, 1 unless set; `null` means one per core) and, off the CPU, the default device.
Importing the package first starts OpenMP at one thread (`OMP_NUM_THREADS`, unless you set it),
because `threads: 1` alone leaves its workers spinning. A reload runs on
this machine, not wherever the run trained: `load_trained_dynamics(run_id,
device="cuda")`, or no `device` for CUDA if present and the CPU otherwise.

A script that retrains on a schedule, or across several sites, should know
three things:

- **A run records data paths, not data.** Write each pull to its own file;
  a file overwritten in place leaves earlier runs pointing at data they
  never saw.
- **A run copies its hooks file only.** Code the hooks import from an
  installed package is not copied, so a reload uses whatever version is
  installed then.
- **A hooks file is imported once per path per process.** Rewriting one
  file between sites keeps the first version; give each site's hooks their
  own path.
