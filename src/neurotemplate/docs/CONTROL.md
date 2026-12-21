# Control

`nt control train` trains a differentiable predictive control (DPC) policy.
The policy is a small network, or a saturated linear law, that reads recent
outputs, disturbances and any reference columns, and commands the `U`
columns. It is trained by rolling the closed loop through a frozen surrogate
from [MODELING.md](MODELING.md) and following the gradient of an objective
you declare. After training it runs alone: one cheap call per control step,
with no optimizer online.

Everything it learns, it learns from the surrogate. A policy is only as
good as the surrogate is about the actuators, and the surrogate's own
scores for a policy are facts about the surrogate. Judge controllers
against each other on the same surrogate, and judge the winner on the plant.
A user who wants to compare to a rule can do that themselves.

## Interval timing

Training, scoring, plots and exported MPC use the same interval. A command at
row `k` drives the transition to row `k+1`. For a five-minute step starting at 13:00:

| Row | What it supplies |
|---|---|
| 12:55 (`k−1`) | Last applied command, used to price the first move |
| 13:00 (`k`) | New command, disturbances, price or other weight, and power cap for 13:00–13:05 |
| 13:05 (`k+1`) | Meter reading for the completed interval, resulting temperature and its comfort limits |

For example, a 12 kW average reading at 13:05 covers 1 kWh. At $0.10/kWh
at 13:00 the interval costs $0.10, even if the price jumps at 13:05.
A power hook receives the endpoint outputs and the starting commands and
disturbances. A reference used as both a band and a weight is read at each
role's time. The trajectory CSV timestamps each transition at its end.

Prepare the data once per file. If a tariff is stamped at the end, move its
values one row earlier. If a meter is stamped at the start, move its values
one row later. Drop incomplete boundary rows. The library assumes this
alignment. Forecast visibility still follows `policy_window`.

## First moves and command history

A `first_difference` on a command requires at least one step of `past` for
**that command**. At five-minute cadence this policy reads only the current
temperature and the last applied setpoint:

```yaml
policy_window:
  "Zone Temperature": {past: 0}
  "Cooling Setpoint": {past: 5m}
```

The default window includes the previous command for every actuator. With a
custom window, omitting a penalized command or giving it `past: 0` is an error.
History on a different signal or in the surrogate cannot satisfy the requirement.
The objective never expands the window. If a controller cannot observe a
command's history, remove its movement term.

Each sampled DPC window starts with its own recorded commands. The first
policy action is compared with the last recorded action in that window.
Later actions are compared with the preceding applied action. MPC repeats
this calculation at each solve. At deployment, supply actual commands in
`u_history`, including any overrides. At a fresh start, collect the required
history before the first call.

With previous command 0 and actions [1, 1], the changes are [1, 0]. The
unweighted norm-1 mean is 0.5. P commands give P changes, including when
P is one. A weight on each change comes from the new action's row.
A difference of a tracking error (`column − target`), output, disturbance
or `power` uses the P − 1 changes inside the window and requires P ≥ 2.

**Existing projects.** Remove the old objective version and `power_unit` settings
from configs. If you relied on automatic conversion to kW, convert the meter or
the tariff explicitly. Use `weighted_energy` in place of the separate `bill` field.
Recompute historical scores that used endpoint tariffs or skipped the first
move. Retrain affected policies and regenerate exports before comparing runs.

## What you provide

An objective and the model run to control against (`sysid_run_id`), in
`control_configs/custom.yaml`, run with `nt control train --config custom`.
Those and the column roles are all a run needs: there is no default surrogate, and
everything else is a default it prints. `nt docs config`
lists every setting; `nt docs hooks` the hooks, all optional, of which `power_channels` is the one
a `power` term needs. The frozen surrogate supplies Y, U and D. Declare references under
`columns.R` in `data.yaml` alongside those roles. A project might use the following mapping.

```yaml
columns:
  Y: [Zone Temperature]
  U: [Cooling Setpoint]
  D: [Outdoor Temperature]
  R: [Band Low, Band High, Tariff]
```

You can add references after training the model. Older projects must declare
their references before training a controller. Train a new policy to save
the input mapping used for reload and export.

```bash
nt control train --config custom --set sysid_run_id=<model run id>
# 4 steps, to the end:
nt control train --config debug --set sysid_run_id=<model run id>
```

## The objective is a table over named columns

```yaml
losses:
  low:    {column: "Band Low",  target: "Zone Temperature", map: relu,  norm: 2}
  high:   {column: "Band High", target: "Zone Temperature", map: nrelu, norm: 2}
  moves:  {column: "Cooling Setpoint", map: first_difference, norm: 1}
  cost:   {column: power, norm: 1, weight: "Tariff"}
gains: {low: 1.0, high: 1.0, moves: 1.0, cost: 1.0}    # syntax, not values
```

Each row reads in one order: the operand `column − target`, then the `map`,
then the `norm` over the window, then its gain. Nothing else is in the
objective. `relu` makes a lower bound and `nrelu` an upper one, so the same
column on both sides is a tracked schedule. The reductions do not depend on
the horizon, and terms are in physical units by default, so a gain is an
exchange rate per °C or per W. Gains therefore do not port between plants.

**`norm` is a power mean per window**, `(mean_t |h|^q)^(1/q)`, then averaged
over the batch's windows. With `norm: 2`, a window whose two scored steps sit
3 °C and 4 °C below the band scores √((3² + 4²)/2) = √12.5 ≈ 3.54 °C: not the
raw 2-norm, 5, and not the mean, 3.5, that `norm: 1` gives. Being a mean, the
value stays in the operand's units and does not grow with the window: a gain
tuned on 48-step windows means the same on 96, where a raw 2-norm would grow
by √2. A larger `norm` moves the value toward the window's worst step, 4 here,
so at the same gain it weighs peaks more. Gains from an MPC formulation that
sums squares over the horizon do not carry over.

The set of regulated outputs is derived from the `relu` and `nrelu` rows,
and the reportcard scores bands and band changes against exactly those.

The controller uses the subset of R named by the objective, policy window or
control bounds, in declaration order. Unassigned CSV columns are ignored.
The policy reads a reference when its window lists it. A reference bounding
a Y column uses that target's normalization. Other references use
`reference_scale`, which defaults to the largest training magnitude.

## Signed power and weighted energy

Column names identify signals. A trailing label like `[kW]` is optional display
metadata. You choose the units of each input, the weights and the gains. The
library adds the columns in `power_channels` as supplied. If you define
`power_metric`, its output replaces that sum. Use data preparation or the
hook for any conversions.

```yaml
losses:
  cost: {column: power, norm: 1, weight: Price, signed: true}
```

Let `p` be the power signal, `w` the weight aligned to each interval and
`dt` the step duration in hours. The report averages these values over windows.

| Quantity per window | Calculation |
|---|---|
| Default norm-1 power term before gain | `mean(w × abs(p))` |
| Signed norm-1 power term before gain | `mean(w × p)` |
| `total_energy` | `sum(p) × dt` |
| `weighted_energy["Price"]` | `sum(w × p) × dt` |

The integral always retains the sign of the signal, even for a magnitude
objective. A signed term's mean times the window duration equals the
weighted integral. The objective gain only scales the term in the loss.

For example, over one hour, 1 kW at $0.20/kWh gives $0.20. A meter reading
of 1,000 W needs a matching price of $0.0002/Wh for that same result.
Supplying 1,000 and 0.20 directly gives 200 regardless of the labels.
The same calculation works for a flow in kg/h and a price per kg.

`signed: true` takes a weighted `power` row with norm 1 and no target or map.
A negative weight is valid for norm 1. Higher norms require nonnegative
weights because they take a root. Training divides the loss by the magnitude
of its first batch loss, or by 1 when that loss is zero.

The report includes minimum power and the fraction of steps below zero.
Plots show raw meters and the aggregate used by the objective. A custom
hook can change the scale, so its trace carries no inferred unit.
When a reference doubles as a band edge and a weight or power cap, plots
and CSVs show both the endpoint band and the start-held reference.

## What the policy reads: `policy_window`

```yaml
policy_window:                       # syntax, not values
  "Zone Temperature": {past: 15m}
  "Cooling Setpoint": {past: 5m}
  "Outdoor Temperature": {past: 0, future: 1h}
  "Tariff":           {past: 0, future: 4h, stride: 30m}
```

The policy reads what this lists, for any role, and nothing else: each run prints what it leaves
unread, and the exported package takes only what is listed, so nobody has to rebuild a column it
does not use. Unset, it reads the regulated outputs and the `D` columns 3 steps back, the last
command, and each `D` and reference column a horizon ahead. `past` is how far before the current
step; `future` how far after it, and only a forecast has one. No `future` may exceed `horizon`,
since nothing past a training rollout is scored. A `D` or reference column requires one, and a `Y`
column cannot take one. A forecast's `stride` thins its future to every so many steps: the tariff
above is read now and at 8 points ahead, rather than at all 48 rows. Unset, every row is read.
Every step's preview reads real rows of the record, to the rollout's last
step, so a file needs those rows. A `U` column's window ends at the previous step, the last command
applied: `past: 0` there means the policy does not read it; with `past: 5m` it sees the move a
`first_difference` row is pricing. The deepest `past`, with the surrogate's history, sets how many
recorded steps seed each rollout. Training windows start at any row of the records, drawn afresh at
every step, and dev windows `dev_stride` apart, a whole horizon by default. The reportcard lists the
table and the input width it gives.

Beside what it lists, the network reads one more input: the steps its rollout has left. In training
it counts down over the horizon, so the policy learns what the end of a rollout does to the
objective. On dev, on test and when exported it stays a whole horizon, as for a controller that
decides again at every step; the exported package takes no input for it.

## Where training starts: `start_box`

```yaml
start_box:                 # syntax, not values
  "Zone 1 [°C]": [16, 32]  # drawn in this box
  "Zone 2 [°C]": records   # drawn over its range in the training records
```

Each training and dev rollout takes its weather, references and command history from a window of the
record. A column `start_box` lists starts somewhere else: its history is shifted by a constant so its last
row lands uniform in the box, whatever that window's weather, which puts the controller in states the
record never visited. Unset, every `rc_network` zone is drawn over its recorded range;
`{}` starts every rollout as recorded. List only states: a temperature, not the heat or power a
thermostat or meter produces from it, which stay as recorded. A black-box model's columns are drawn only
if listed. Test always starts as recorded, as a deployed controller does. Some physical inconsistency
between a drawn state and its recorded neighbours is the price; for a system highly sensitive to its
initial conditions, set `{}`.

## Grid response: energy, cost and peak

Energy, cost and peak are three reductions of one signal, `power`, which
the `power_metric` hook computes: a mean, a tariff-weighted mean, and a
power mean that approaches the maximum. Because all three read the same
hook on the same steps, they cannot end up pricing different quantities.
`power_metric` can sum metered channels the surrogate predicts well, or be
a physics proxy that grows with the demand on the equipment. What the
policy learns from is its gradient, and its scale is what has cost
campaigns, so read the objective balance before training: printed in full at
`progress: live` or `log`, and as its warnings alone at `summary`.

Shifting load in time takes more than a cost term. The worked case is
pre-cooling: drive the zone down through cheap hours, then coast through
the expensive ones on the building's own mass. It appears only when all of
these hold:

- **The policy sees the expensive period coming.** The tariff's `future`
  in `policy_window` covers the run-up to it. A policy that sees only the current price can
  react, not shift.
- **There is somewhere to store it.** A narrow band leaves no room, and
  then "no price response" is a measurement of the band.
- **One training rollout holds the action and its payoff**, the dip and the
  coast (`horizon`).
- **The power side is a cost term, not an energy term.** Energy rewards
  using less at every hour, and its cheapest answer is to stop: load
  shedding, with comfort going backwards.

What it looks like when it works: below where the data sat through the cheap hours,
then at the band edge, not past it, through the expensive ones.

**Confirm that the policy reads the price and not the clock.** A tariff
that repeats daily can be learned as time of day, which the disturbances
already carry. Train on draws of a real price record sliced at random offsets. Then
evaluate against a test file with the peak moved (see below) and check that the load moves
with it, and compare against the same config with the cost gain at 0.

## Train on several draws of the price

A policy trained against one tariff learns that tariff's hours as much as its prices. `draws` lists
files against the same record, each with another band or tariff, which makes it read the price instead,
and it then holds the band better on a tariff it has not seen:

```yaml
draws: [data/tariff_later.csv, data/tariff_earlier.csv]
```

Each file contains timestamps and one or more declared R columns. It replaces only those
references and adds a pass over the training windows. Its timestamps must match one
training record exactly. Dev and test use the original records. To score a held-out
tariff, point `test` at a file holding it.

## Bounds: where each command may go

`control_bounds` is the one mechanism. A column not listed takes its recorded range. A listed one is
`{column: [low, high]}`, each side a number in the column's units, a reference column the policy reads, or
another command:

```yaml
control_bounds:                     # syntax, not values
  "Cooling Setpoint": ["Comfort Low", ["Comfort High", -0.5]]
  "Heating Setpoint": [15.0, "Comfort Low"]
```

A side `[column, offset]` is that column plus a signed offset in the command's
units: `["Comfort High", -0.5]` is half a degree under the ceiling,
`["Comfort Low", -1.0]` a degree under the floor. Equipment that starts only once the state is past its
setpoint (a latching thermostat) overshoots a setpoint held at the band edge, so keep the
command a margin inside it. A numeric side also sets what "at a bound" means on the reportcard; a side
naming a column is read at each step, so the policy's whole output range is mapped onto `[low, high]`, every
command in it reachable and none outside it. Bounding cooling inside the band and heating under its floor
keeps the two from crossing; where no band separates them, a side naming the other command orders them directly:

```yaml
control_bounds:
  "Heating Setpoint": [15.0, 22.0]
  # at least 1 above heating
  "Cooling Setpoint": [["Heating Setpoint", 1.0], 30.0]
```

Bounds that read other commands are mapped after them, in whatever order
they are declared; bounds that read each other in a cycle are refused. A column a bound reads must be
in `policy_window`, so the deployed policy is handed it.

A low above its high leaves no command, and nothing picks a side. A record whose bounds cross whatever
is commanded is refused before training, naming the split, file, time and both limits. A crossing that
depends on what is commanded (cooling 2 °C above a heating setpoint that may reach the ceiling) stops
the rollout or plan with `ValueError`, naming the step, the windows and both limits; the exported
`Policy` raises `ValueError` the same way, before returning any command. In C, check
that `nt_policy_act` returned zero before using the commands (see [EXPORT.md](EXPORT.md)).
Equal sides force the command. The reportcard counts "at a bound" against the limits in force at each step, forced steps
apart, and commands outside the training record's range separately.

Nothing is rounded to an actuator's resolution; that is the building
management system's job. Smoothness comes from a `first_difference` row.

## MPC: planning through the surrogate at every step

`policy: mpc` trains nothing, a one-line toggle. At every step it plans the next `horizon` of
commands through its own copy of the surrogate, inside `control_bounds`, against the same objective,
with Adam from its previous plan, and commands the first. Its forecast is every D and reference
column over that horizon. DPC is at best MPC; a policy's purpose is to be faster, easier and more
flexible, and MPC stays as a comparator and as a tool for those who want it.

Each command is held as its share of its range, in [0, 1]; Adam steps the share by about the `solver`'s
`lr` of the range and clamps it back into the box. A window's solve stops once
`patience` steps pass without its objective improving by more than `rtol` of it. It keeps the best plan
it saw. `max_iters` caps it, so a solve always ends, and ends the same way on any machine. The reportcard
gives the steps the test windows' solves took and how often one hit the cap; a cap hit means a window was
still improving. A deadline belongs to deployment: the exported `Policy.act(..., time_s=)` stops planning
at it.

Only a finite objective scores a plan. A window whose objective is NaN or infinite at every step has
failed: it issues no command (NaN in the rollout; the reportcard counts these), never its unscored start,
and its batch-mates plan as they would alone. A window that went nonfinite after a finite plan commands
that earlier plan, and the reportcard says how often. Exported, `Policy.act` raises `RuntimeError`;
`Policy.act_batch` returns NaN for a failed window, and `Policy.status` gives each window's
`patience`, `max_iters`, `deadline` or `failed` (`Policy.diverged` the earlier-plan case).

A missing command or nonfinite comfort outcome makes the pooled violation rate unavailable.
`nt control gap` compares only windows with finite controller commands, a finite controller
objective and at least one finite plan. It reports how many windows both rows share and counts
controller and plan failures separately. If no pairs remain, the comparison stops with an error.

Training stops at a NaN or infinite training loss or gradient before the update, naming the step, with the
weights from the step before (`RuntimeError`). A nonfinite dev loss, -inf included, is never kept as best.

A trained policy is one forward pass per step and MPC is a solve, so the choice is compute against what
`nt control gap` says a policy leaves on the table. Both are scored the same way, and both export (MPC with
`--format torch`, see [EXPORT.md](EXPORT.md)).

## What every run reports

`control_reportcard.md` opens with a verdict: comfort and a warning
for each check below that fired.
The rest reports exceptions rather than inventories; each instrument's full
output is a JSON file in the run's `results/` folder, and the headline
numbers are MLflow metrics. The surrogate is described on its own run's
reportcard. These are instruments, read against a previous run or the best plan.

**Before training:**

- **Command connectivity** retains the share of sampled histories with zero
  one-step autograd gradient across all lags and outputs. Gradient-based
  control requires a path to U. A softened hinge can carry a gradient
  even while the actual output stays flat.
- **Objective balance**: each term's share of the objective on one real
  batch, with a warning when one term outweighs the rest combined. It is
  taken at the starting point, so it says a term is present, not that it is
  strong enough. The same print after training says more.
- **Power clamped to zero**: the share of steps where power is exactly 0
  and gives no gradient. Those are often the cheap hours that load should
  move into.
- **Objective notes**: legal configurations that cannot do what they were
  switched on for: a weight column the policy does not preview, and power
  terms that are all peak.

**After the closed-loop evaluation on the test split:**

- **Actuation**: mean step change per control, and time spent at each
  bound.
- **Reference sensitivity** for learned policies. Each curve shows the mean
  change in the current command per unit change in one reference sample,
  holding the rest of the policy window fixed. Preview zero is now. Up and
  down probes use 1% of the observed reference range, clipped to that range.
  Crossed bands are excluded. Constant references have no supported probes.
  See `results/reference_response.png` and the counts in `control_metrics.json`.
  These local slopes describe the controller, not the plant.

**On demand, `nt control gap --run_id <run>`:** the policy beside the best open-loop plan on the same
test windows, term by term, written to the run's `results/control_gap.md`. The plan is a free command per
step through the same surrogate, bounds and objective, optimised with every step ahead known, so nothing
commanding through those bounds does better on this surrogate. The gap between them is the controller's:
its inputs, structure or training. What the plan does not do either (a pre-cool, riding the band edge) the
surrogate or the objective does not reward, and no controller will find it. It cannot see where the surrogate
is wrong about the plant. It is solved as MPC's plans are (the `solver` block) from `--starts` starts, the
controller's own commands and random ones, each window keeping its best; the report says how far the starts
landed apart and whether every window stopped before the cap.

A project's `guides/10-saving-money.md` walks the run-by-run ladder: the band terms only, the full
objective, its price-blind twin.

Each optional capability is off until you ask for it:

| Want | Implement | Then declare |
|---|---|---|
| an energy objective, and the energy section of the reportcard | `power_channels` (or a proxy in `power_metric`) | a `{column: power, norm: 1}` row |
| price-driven load shifting | `power_channels`, and a tariff column in the record | a `{column: power, norm: 1, weight: <tariff>}` row, a `future` on the tariff in `policy_window` |
| peak shaving | `power_channels` | a `{column: power, norm: 4}` row |

## From Python

```python
from neurotemplate.common.config import load_config
from neurotemplate.control.config import ControlConfig
from neurotemplate.control.load import load_trained_policy
from neurotemplate.control.train import train_control

cfg = load_config("control_configs/custom.yaml", ControlConfig,
                  {"sysid_run_id": model_run_id})
run = train_control(cfg)  # run.run_id, run.results (the test closed loop)
policy_node, cl_system, cfg, sysid_cfg, nm_mapping, norm_stats = (
    load_trained_policy(run.run_id))
```

As in modeling, `train_control` sets torch's thread count from `threads` and
the default device for the process, and `load_trained_policy` takes the same
`device=` as `load_trained_dynamics`: this machine's, never the run's.

To evaluate a trained policy against another record without retraining,
for example the same week with the price peak moved, point its `data_file` at a
`data.yaml` whose `test` holds it:

```python
from neurotemplate.control.pipeline import evaluate_closed_loop
from neurotemplate.control.windows import load_control_splits

_, cl_system, cfg, sysid_cfg, nm_mapping, norm_stats = (
    load_trained_policy(run_id))
cfg.data_file = "data_shifted.yaml"
_, _, test_dfs = load_control_splits(cfg, nm_mapping)
results, _ = evaluate_closed_loop(cfg, sysid_cfg, cl_system, test_dfs,
                                  nm_mapping, norm_stats)
# one entry per weight a power term names
results.energy.weighted_energy["Tariff"]
```

### Model response to commands

Control training saves `command_response.json`. Each entry gives the mean
one-sided numerical slope in output units per command unit, starting at
delay one and continuing for up to an hour within the training horizon.
Up and down use separate pulses of 1% of the available command range,
shortened at limits. Only the current command changes. Subsequent inputs
hold their original current values and the surrogate feeds its predictions
back. The report includes window counts in training file order and excludes
unsupported probes from each mean. This measures model response only.

For a direct check, call `metrics.sensitivity.command_response(system, frames,
mapping, device, outputs=["Zone"], steps=12, bounds=cfg.control_bounds,
norm_stats=stats)`. The underlying `numerical_sensitivity` accepts a function
from current inputs to batched predictions by delay and output.
