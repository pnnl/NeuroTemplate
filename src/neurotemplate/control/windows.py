"""
Closed-loop training/eval data.

A lean control-specific windower. Per window:

    H_sys  = sysid_cfg.history_steps  (frozen thermal model's history window)
    H_ctrl = cfg.history_steps        (policy's deepest `past`, plus the current step)
    Hmax   = max(H_sys, H_ctrl)
    P      = pure prediction length (`horizon` for train, `test_horizon` for eval)
    F      = the deepest `future` in policy_window (`forecast_tail`): every step's
             preview reads real rows of the record, to the rollout's last step
    W      = Hmax + P + F

    yn   : seed = first Hmax real Y steps   [n, Hmax,   ny]  (grows in rollout)
    U    : seed = first Hmax-1 real U steps [n, Hmax-1, nu]  (policy appends)
    D    : full real disturbances           [n, W,   nd]
    t    : full sec_elapsed (for plots)     [n, W,   1]
    R    : the reference columns            [n, W,   n_ref]  (only when the
           objective names one, see control.losses)

Every key is in physical units: the policy normalises its own inputs, and the
surrogate is behind the model contract (`modeling.contract`).

D, t and R run F rows past the rollout so the policy's preview at the last
steps reads real rows, not SystemPreview's `nearest` copy of the final one.
The closed loop trims them back to Hmax + P after the rollout
(`closed_loop.ForecastSystem`), so everything downstream sees P scored steps.

R is the record's columns no role claims that the run names, windowed by the same
`sliding_windows` call as the rest. It is a key the rollout never writes, so it passes
through SystemPreview untouched and never reaches the dynamics, whose Node reads only
yn, U and D. A draw (`cfg.draws`) is the record again with some columns replaced, one
more record in the pool training windows are drawn from (`common.sampler`).

The closed-loop System rolls out with start_iter = Hmax - 1 and an explicit
nsteps = P, so predicted yn occupies indices [Hmax : Hmax+P].

U is seeded one step shorter than yn because of where each is written within a
rollout step. SystemPreview reads every key at index i but appends each output
at the end of its buffer. yn is written last and read at the start of the next
step, so it needs Hmax seeded steps. U is written by the policy and read by the
dynamics within the same step, so it needs Hmax - 1: the command the policy
chooses at step i then lands at U[i], and the dynamics applies it immediately
rather than one step late. See `scored_steps` for the resulting alignment.
"""

from __future__ import annotations

import torch
from pandas import DataFrame

from neurotemplate.common.data_utils import (
    check_complete, get_data, get_data_splits, sliding_windows,
)
from neurotemplate.common.sampler import WindowSampler, fixed_batches
from neurotemplate.modeling.dynamics import rc_network_zones
from neurotemplate.control.losses import (
    POWER, ROLE_KEYS, Objective, check_weights, resolve_objective,
)

from neurotemplate._typing import beartype


@beartype
def horizons(cfg, sysid_cfg) -> tuple[int, int, int]:
    """(H_sys, H_ctrl, Hmax). Seeding Hmax - 1 recorded commands is what lets
    a policy read `past` of them."""
    h_sys = sysid_cfg.history_steps
    h_ctrl = cfg.history_steps
    # A version-2 `first_difference` starts from the last applied command, which a
    # window holds only from Hmax = 2 on.
    differences = any(entry.get("map") == "first_difference" for entry in cfg.losses.values())
    floor = 2 if differences and cfg.objective_version >= 2 else 1
    return h_sys, h_ctrl, max(h_sys, h_ctrl, floor)


@beartype
def scored_steps(key: str, hmax: int, held: bool = False, lead: int = 0) -> slice:
    """Time slice of `key` covering the P scored steps of a closed-loop rollout.

    Scored step k is the transition from index hmax - 1 + k into hmax + k. yn and t
    are read at its end, hmax + k: the output, or a meter over the step. U is read at
    its start: U[hmax - 1 + k] is the command the policy chose from the signals at
    hmax - 1 + k, and the dynamics applied it in that same rollout step to produce
    yn[hmax + k]. A D or reference column is read at the end, unless `held`: a
    start-held signal (a price, a cap, what a power hook reads) is in force over the
    step that starts at its row, so it is read at the start too.

    D, t and R hold hmax + P rows after the rollout (`ForecastSystem`), so a held
    slice stops one row short of their end. `lead` prepends that many earlier rows,
    the value a version-2 `first_difference` starts from.
    Works on tensors and on neuromancer variables alike.
    """
    start, end = (hmax - 1, None) if key == "U" else (hmax - 1, -1) if held else (hmax, None)
    if start - lead < 0:
        raise ValueError(f"{key} holds no row before its first scored step (hmax {hmax}).")
    return slice(start - lead, end)


@beartype
def scored_series(objective: Objective, name: str, data: dict, hmax: int,
                  nm_mapping: dict[str, list[str]], held: bool = False,
                  lead: int = 0) -> torch.Tensor:
    """One named Y, U, D or reference column over the scored horizon, [b, P + lead].
    `held` reads a D or reference column at each step's start, in version 2 only."""
    role = objective.roles[name]
    key = ROLE_KEYS[role]
    j = objective.columns_of(role, nm_mapping).index(name)
    held = held and objective.version >= 2
    return data[key][:, scored_steps(key, hmax, held, lead), j]


@beartype
def power_inputs(data: dict, hmax: int, version: int) -> tuple:
    """(yn, U, D) over the scored horizon, as a power hook reads them: the meter at
    each step's end, the command and (version 2) the disturbances held over it."""
    return (data["yn"][:, scored_steps("yn", hmax), :],
            data["U"][:, scored_steps("U", hmax), :],
            data["D"][:, scored_steps("D", hmax, held=version >= 2), :])


def _with_draw(path: str, records: list[DataFrame]) -> DataFrame:
    """The record `path`'s timestamps match, with every column they share replaced: the
    same weeks against another band or tariff. Matching no record is a refusal, and so
    is a column the record does not have, which could only be a typo."""
    draw, _ = get_data(path)
    for record in records:
        if record.index.equals(draw.index):
            stray = sorted(set(draw.columns) - set(record.columns))
            if stray:
                raise ValueError(f"draw {path} has column(s) {stray} that its record does not.")
            return record.assign(**{c: draw[c] for c in draw.columns if c != "sec_elapsed"})
    spans = [f"{r.index[0]} to {r.index[-1]} ({len(r)} rows)" for r in records]
    raise ValueError(f"draw {path} covers {draw.index[0]} to {draw.index[-1]} ({len(draw)} rows), "
                     f"which matches no training record: {spans}. A draw carries exactly its "
                     "record's timestamps.")


@beartype
def load_control_splits(
    cfg,
    nm_mapping: dict[str, list[str]],
) -> tuple[list[DataFrame], list[DataFrame], list[DataFrame]]:
    """(train, dev, test) plant frames with their reference columns joined on.

    One list per split, one frame per plant file, physical units.
    """
    objective = resolve_objective(cfg, nm_mapping)
    train, dev, test, _ = get_data_splits(cfg)
    train = train + [_with_draw(path, train) for path in cfg.draws]
    read = [c for role in ("Y", "U", "D") for c in nm_mapping[role]] + objective.r_columns
    for split, frames in (("train", train), ("dev", dev), ("test", test)):
        missing = [c for c in objective.r_columns if c not in frames[0].columns]
        if missing:
            raise ValueError(
                f"{missing} are not columns of the surrogate (Y {nm_mapping['Y']}, U "
                f"{nm_mapping['U']}, D {nm_mapping['D']}) or `{POWER}`, and the {split} "
                f"record has no such column. It has: "
                f"{[c for c in frames[0].columns if c != 'sec_elapsed']}")
        check_complete(frames, read, split)
        check_weights(objective, frames, split)
    return train, dev, test


def shortest_test_rollout(cfg, sysid_cfg, frames: list[DataFrame]) -> int:
    """How many steps the shortest test file holds after a rollout's history and the
    forecast its last step reads."""
    _, _, hmax = horizons(cfg, sysid_cfg)
    return min(len(frame) for frame in frames) - hmax - forecast_tail(cfg)


def forecast_tail(cfg) -> int:
    """F: how far past the rollout's last step the controller reads a forecast. MPC
    previews every D and reference column over its whole horizon."""
    tail = max((entry.get("future", 0) for entry in cfg.window_steps.values()), default=0)
    return max(tail, cfg.horizon_steps) if cfg.policy == "mpc" else tail


def window_keys(cfg, sysid_cfg, nm_mapping: dict[str, list[str]], P: int) -> tuple[dict, int]:
    """Each key of a closed-loop window as its columns and how many of the window's
    rows it holds (see the module docstring), and W, the window's length."""
    _, _, hmax = horizons(cfg, sysid_cfg)
    W = hmax + P + forecast_tail(cfg)
    keys = {
        "yn": (nm_mapping["Y"], hmax),
        "U": (nm_mapping["U"], hmax - 1),   # one shorter: see module docstring
        "D": (nm_mapping["D"], W),
        "t": (nm_mapping["t"], W),
    }
    r_columns = resolve_objective(cfg, nm_mapping).r_columns
    if r_columns:
        keys["R"] = (r_columns, W)
    return keys, W


@beartype
def build_window_dict(
    df: DataFrame,
    cfg,
    sysid_cfg,
    nm_mapping: dict[str, list[str]],
    P: int,
    stride: int,
) -> dict:
    """Lean closed-loop window dict for one frame (see the module docstring
    for the keys)."""
    keys, W = window_keys(cfg, sysid_cfg, nm_mapping, P)
    return {key: sliding_windows(df, columns, W, stride, sysid_cfg.device)[:, :rows, :].contiguous()
            for key, (columns, rows) in keys.items()}


@beartype
def build_window_dict_multi(
    dfs: list[DataFrame],
    cfg,
    sysid_cfg,
    nm_mapping: dict[str, list[str]],
    P: int,
    stride: int,
) -> dict:
    """Per-file windows pooled into one dict, with a `source_idx` lookup.

    No window crosses a file boundary because each df is windowed in
    isolation. Single-file inputs (a length-1 list) produce identical
    tensors to `build_window_dict`, plus an all-zeros `source_idx`.
    """
    if not dfs:
        raise ValueError("build_window_dict_multi requires at least one dataframe")
    device = sysid_cfg.device

    parts = [
        build_window_dict(df, cfg, sysid_cfg, nm_mapping, P, stride)
        for df in dfs
    ]
    out = {k: torch.cat([p[k] for p in parts], dim=0) for k in parts[0]}
    out["source_idx"] = torch.cat([
        torch.full((p["yn"].shape[0],), i, dtype=torch.long, device=device)
        for i, p in enumerate(parts)
    ])
    return out


def fill_start_box(cfg, dyn_sys, nm_mapping: dict[str, list[str]], frames: list[DataFrame]) -> None:
    """`cfg.start_box` as `{column: [low, high]}`, written back so the run logs it: unset,
    every `rc_network` zone; `records`, the column's range in the training frames."""
    if cfg.start_box is None:
        cfg.start_box = {column: "records" for column in rc_network_zones(dyn_sys)}
    wrong = [column for column in cfg.start_box if column not in nm_mapping["Y"]]
    if wrong:
        raise ValueError(f"start_box names {wrong}, which are not the surrogate's Y columns "
                         f"{nm_mapping['Y']}: only a measured output has a start to draw.")

    def recorded(column: str) -> list[float]:
        return [min(float(frame[column].min()) for frame in frames),
                max(float(frame[column].max()) for frame in frames)]
    cfg.start_box = {column: recorded(column) if side == "records" else [float(v) for v in side]
                     for column, side in cfg.start_box.items()}


def box_start(batch: dict, y_names: list[str], box: dict[str, list[float]],
              generator: torch.Generator) -> dict:
    """`batch` with each window's history of a boxed column shifted by a constant, so
    that its last row lands uniform in the box, whatever that window's weather. The history
    keeps its recorded shape, so a filter places the hidden nodes from it as from a real one.
    Heat, power, weather, references and the command history stay as recorded: the draw
    pushes the controller into states the records never visited, at the price of some
    physical inconsistency between them.

    For a system highly sensitive to its initial conditions, that price may be too high:
    set `start_box: {}` and every start is read from the records.
    """
    yn = batch["yn"].clone()
    for name, (low, high) in box.items():
        j = y_names.index(name)
        target = low + (high - low) * torch.rand(yn.shape[0], generator=generator,
                                                 device=yn.device)
        yn[:, :, j] += (target - yn[:, -1, j])[:, None]
    return {**batch, "yn": yn}


@beartype
def build_loaders(
    cfg,
    sysid_cfg,
    nm_mapping: dict[str, list[str]],
    train_dfs: list[DataFrame],
    dev_dfs: list[DataFrame],
):
    """(train_batches, dev_batches): random windows of the training records, drawn
    afresh at every step, and the dev records' windows `cfg.dev_stride` apart, fixed.
    Both start where `cfg.start_box` says (`fill_start_box` has resolved it).

    With multiple files per split, no window spans two files.
    """
    keys, W = window_keys(cfg, sysid_cfg, nm_mapping, cfg.horizon_steps)
    sampler = WindowSampler(train_dfs, keys, W, cfg.batch_size, cfg.seed, sysid_cfg.device)
    dev = build_window_dict_multi(dev_dfs, cfg, sysid_cfg, nm_mapping, P=cfg.horizon_steps,
                                  stride=cfg.dev_stride_steps)
    dev.pop("source_idx")
    dev_batches = fixed_batches(dev, cfg.batch_size, "dev")
    if cfg.start_box is None:
        raise ValueError("start_box is unresolved: call fill_start_box first.")
    if not cfg.start_box:
        return sampler, dev_batches
    # Dev draws its starts once, from its own seed, so every evaluation scores the same ones.
    dev_generator = torch.Generator(device=sysid_cfg.device)
    dev_generator.manual_seed(cfg.seed + 1)
    dev_batches = [box_start(batch, nm_mapping["Y"], cfg.start_box, dev_generator)
                   for batch in dev_batches]
    train = (box_start(batch, nm_mapping["Y"], cfg.start_box, sampler.generator)
             for batch in sampler)
    return train, dev_batches
