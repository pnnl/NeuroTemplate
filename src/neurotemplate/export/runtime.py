"""
Run exported NeuroTemplate models: a dynamics model, a control policy, or both.

This file ships verbatim inside every exported package. It depends on numpy
and the standard library, plus whatever runs the package's graphs
(`graph_format` in the json): onnxruntime for `.onnx` files, torch for `.pt2`
programs, or, for C, the library the package's Makefile builds, through
ctypes. It imports only that one. No neuromancer, no neurotemplate, no
pandas. It knows nothing about RC networks, MLPs or GRUs. Everything
numeric — normalisation, window layout, the network, the hidden state's
seeding — lives inside the graphs; this file only moves windows of physical
values in and out of them.

    model/warm_start.*      (y, u, d)          -> (y_next[, state])
    model/step.*            (y, u, d[, state]) -> (y_next[, state])
    model/model.json        columns, units, history length, state width
    policy/policy.*         (y, d[, r]) -> u
    policy/policy.json      each input's columns and window length
    policy/power.pt2        MPC only: (y, u, d) trajectories -> power

A policy exported from an MPC run has no policy graph: `policy.json` says how
it plans (`mpc`), and it plans through the model graphs beside it, in torch.

Every window is `[batch, steps, n]` in physical units, oldest row first. For
the dynamics model, row -1 of `u`/`d` is the input that drives this step; the
first step of a rollout runs `warm_start`, which seeds any hidden state from
the window, and every later step runs `step` with the state passed explicitly.
"""

from __future__ import annotations

import csv
import json
import sys
import time
import warnings
from dataclasses import dataclass
from numbers import Real
from pathlib import Path
from typing import Mapping, Optional

import numpy as np

#: The `model.json` layout this runtime reads. Bumped on any change to it.
FORMAT = 3

#: The file inside a `.pt2` that ties it to the json beside it.
STAMP = "neurotemplate_stamp.json"


#: Said on loading a model exported unverified.
UNVERIFIED = ("model/ was exported UNVERIFIED: the trained model blew up on "
              "the verification data, so these graphs were never checked "
              "against it and no reference/ ships.")


@dataclass(frozen=True)
class State:
    """Everything the model needs to take one more step.

    `outputs` is the latest prediction (or, straight after `warmup`, the last
    measured row), keyed by column. The rest is the model's memory: the
    output window, the inputs that preceded this step, and the hidden state
    (`None` until the first step has run). Treat it as opaque and pass it
    back to `step`.
    """
    outputs: dict[str, float]
    y_window: np.ndarray          # [history_steps, ny]
    u_history: np.ndarray         # [history_steps - 1, nu]
    d_history: np.ndarray         # [history_steps - 1, nd]
    hidden: Optional[np.ndarray]  # [1, state_width], None when cold


def _limits(entry: dict, side, where: str):
    """(low, high) of one `control_bounds` entry, `side(spec)` reading each side's
    values; a crossing raises `ValueError`, naming the first window (and step).
    Works on numpy arrays and torch tensors alike."""
    low, high = side(entry["low"]), side(entry["high"])
    crossed = np.asarray(low > high)
    if crossed.any():
        first = tuple(int(i) for i in np.argwhere(crossed)[0])
        values = [np.broadcast_to(np.asarray(getattr(x, "detach", lambda: x)(), dtype=float),
                                  crossed.shape)[first] for x in (low, high)]
        raise ValueError(
            f"control_bounds for {entry['column']!r} cross in {where} at "
            f"(window{', step' if len(first) > 1 else ''}) {first}: low {entry['low']} = "
            f"{values[0]:.6g} > high {entry['high']} = {values[1]:.6g}. No command meets "
            "both; none is returned.")
    return low, high


def _load_spec(path: Path) -> dict:
    spec = json.loads(Path(path).read_text(encoding="utf-8"))
    if spec["format"] != FORMAT:
        raise ValueError(
            f"{path} is format {spec['format']}; this runtime reads format "
            f"{FORMAT}. Use the runtime.py shipped alongside it, or re-export.")
    return spec


def _graph(directory: Path, name: str, spec: dict):
    """One graph, as `run({input: array}) -> [output arrays]`. It must come
    from the same export as `spec`."""
    if spec["graph_format"] == "onnx":
        return _onnx_graph(directory / f"{name}.onnx", spec)
    if spec["graph_format"] == "torch":
        return _torch_graph(directory / f"{name}.pt2", spec)
    if spec["graph_format"] == "c":
        return _c_graph(directory, name, spec)
    raise ValueError(f"unknown graph_format {spec['graph_format']!r}.")


def _onnx_graph(path: Path, spec: dict):
    import onnxruntime as ort

    options = ort.SessionOptions()
    # One thread: these graphs are small enough that thread handoff costs
    # more than it saves at batch 1.
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    # Basic optimizations only. The default level fuses Gemm + Relu into a
    # Microsoft-specific operator, which an onnxruntime built with only the
    # graphs' own operators does not have; basic keeps to standard ONNX.
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    sess = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    _check_stamp(path, sess.get_modelmeta().custom_metadata_map,
                 {"export_id": spec["export_id"], "opset": str(spec["opset"])})
    return lambda feed: sess.run(None, feed)


def _torch_module(path: Path, spec: dict):
    """A `.pt2` program as a torch module, checked against `spec`."""
    import torch

    stamp = {STAMP: ""}
    with warnings.catch_warnings():
        # torch's loader reads the weights through a read-only buffer and
        # says so on every load; the weights are copied into the module.
        warnings.filterwarnings("ignore", message="The given buffer is not writable")
        module = torch.export.load(str(path), extra_files=stamp).module()
    _check_stamp(path, json.loads(stamp[STAMP] or "{}"),
                 {"export_id": spec["export_id"]})
    return module


def _torch_graph(path: Path, spec: dict):
    import torch

    module = _torch_module(path, spec)

    def run(feed):
        with torch.no_grad():
            out = module(**{name: torch.from_numpy(x) for name, x in feed.items()})
        return [x.numpy() for x in (out if isinstance(out, tuple) else (out,))]
    return run


def _c_graph(directory: Path, name: str, spec: dict):
    """A generated C graph, from the library the package's Makefile builds.

    The C graphs take one window at a time, so a batch runs row by row."""
    import ctypes

    root = directory.resolve().parent
    library_path = root / ("libnt.dylib" if sys.platform == "darwin" else "libnt.so")
    if not library_path.exists():
        raise FileNotFoundError(f"{library_path} not found: run `make` in {root} first.")
    library = ctypes.CDLL(str(library_path))
    stamp = ctypes.c_char_p.in_dll(library, f"nt_{directory.name}_export_id").value
    _check_stamp(library_path, {"export_id": stamp.decode()},
                 {"export_id": spec["export_id"]})
    function = getattr(library, f"nt_{name}_graph")
    function.restype = None
    if "inputs" in spec:                                     # a policy
        shapes = {k: (e["steps"], len(e["columns"])) for k, e in spec["inputs"].items()}
        widths = [len(spec["u_columns"])]
    else:
        h, width = spec["history_steps"], spec["state"]["width"]
        shapes = {k: (h, len(spec[f"{k}_columns"])) for k in ("y", "u", "d")}
        shapes["state"] = (width,)
        widths = [len(spec["y_columns"])] + ([width] if width else [])
    pointer = ctypes.POINTER(ctypes.c_float)

    def run(feed):
        # C reads whatever memory it is pointed at, so check what onnxruntime
        # and torch would: every window's shape.
        for key, x in feed.items():
            if np.shape(x)[1:] != shapes[key]:
                raise ValueError(f"input {key!r} has windows of shape "
                                 f"{np.shape(x)[1:]}; this graph takes {shapes[key]}.")
        inputs = [np.ascontiguousarray(x, dtype=np.float32) for x in feed.values()]
        outputs = [np.empty((len(inputs[0]), width), np.float32) for width in widths]
        for row in range(len(inputs[0])):
            function(*(x[row].ctypes.data_as(pointer) for x in inputs + outputs))
        return outputs
    return run


def _check_stamp(path: Path, stamp: Mapping[str, str], expected: dict) -> None:
    found = {key: stamp.get(key) for key in expected}
    if found != expected:
        raise ValueError(f"{path.name} does not belong to the json beside it: "
                         f"graph has {found}, json expects {expected}. Re-export, "
                         "or for C, rebuild with `make`.")


class Model:
    """An exported dynamics model. `Model("model")` loads a model directory.

      `warmup(history)`      recent measurements -> a State
      `step(state, inputs)`  one timestep -> a new State (the old one is untouched)
      `rollout(frame)`       warm up on the first history_steps rows, then run
                             open loop over the rest -> (outputs, hidden states)
      `predict(frame)`       `rollout`, as {column: array}
    """

    def __init__(self, model_dir: str | Path = "model"):
        model_dir = Path(model_dir)
        self.spec = _load_spec(model_dir / "model.json")
        self.y_columns: list[str] = self.spec["y_columns"]
        self.u_columns: list[str] = self.spec["u_columns"]
        self.d_columns: list[str] = self.spec["d_columns"]
        self.history_steps: int = self.spec["history_steps"]
        self.timestep_seconds: float = self.spec["timestep_seconds"]
        self.state_width: int = self.spec["state"]["width"]
        self.verified: bool = self.spec["verified"]
        self._warm_start = _graph(model_dir, "warm_start", self.spec)
        self._step = _graph(model_dir, "step", self.spec)
        if not self.verified:
            warnings.warn(UNVERIFIED, stacklevel=2)

    # ── one step ─────────────────────────────────────────────────

    def warmup(self, history: Mapping[str, np.ndarray]) -> State:
        """A State from the last `history_steps` rows of recent measurements.

        `history` maps every y, u and d column to a 1-D array, oldest first
        (a pandas DataFrame works). The u and d values in the final row are
        not used: they are the inputs to the first `step`.
        """
        s = self.history_steps
        y = self._columns(history, self.y_columns, "history")
        u = self._columns(history, self.u_columns, "history")
        d = self._columns(history, self.d_columns, "history")
        if len(y) < s:
            raise ValueError(f"warmup needs at least {s} rows of history; got {len(y)}.")
        return self._state(y[-s:], u[-s:-1], d[-s:-1], hidden=None)

    def step(self, state: State, inputs: Mapping[str, float]) -> State:
        """Advance one timestep under this step's inputs (every u and d column)."""
        missing = [c for c in self.u_columns + self.d_columns if c not in inputs]
        if missing:
            raise KeyError(f"step() is missing input column(s) {missing}.")
        u_now = np.array([inputs[c] for c in self.u_columns], dtype=np.float32)
        d_now = np.array([inputs[c] for c in self.d_columns], dtype=np.float32)
        return self._advance(state, u_now, d_now)

    def _advance(self, state: State, u_now: np.ndarray, d_now: np.ndarray) -> State:
        u_window = np.vstack([state.u_history, u_now[None]])
        d_window = np.vstack([state.d_history, d_now[None]])
        feed = {"y": state.y_window[None], "u": u_window[None], "d": d_window[None]}
        cold = state.hidden is None
        if self.state_width and not cold:
            feed["state"] = state.hidden
        outputs = (self._warm_start if cold else self._step)(feed)
        hidden = outputs[1] if self.state_width else np.zeros((1, 0), np.float32)
        y_window = np.vstack([state.y_window[1:], outputs[0]])
        return self._state(y_window, u_window[1:], d_window[1:], hidden)

    def _state(self, y_window, u_history, d_history, hidden) -> State:
        return State(
            outputs={c: float(v) for c, v in zip(self.y_columns, y_window[-1])},
            y_window=y_window, u_history=u_history, d_history=d_history,
            hidden=hidden,
        )

    # ── a whole rollout ──────────────────────────────────────────

    def rollout(self, frame: Mapping[str, np.ndarray],
                steps: Optional[int] = None) -> tuple[np.ndarray, np.ndarray]:
        """Warm up on the first `history_steps` rows, then run open loop.

        After the warm-up the model feeds on its own predictions and reads
        only the u and d columns, so this is a genuine multi-step forecast.
        Step k predicts row `history_steps + k` from the inputs in the row
        before it. Returns `(outputs [steps, ny], hidden [steps, state_width])`.
        """
        s = self.history_steps
        y = self._columns(frame, self.y_columns, "frame")
        u = self._columns(frame, self.u_columns, "frame")
        d = self._columns(frame, self.d_columns, "frame")
        n = len(y) - s if steps is None else steps
        if n < 1 or s + n > len(y):
            raise ValueError(
                f"frame has {len(y)} rows; cannot predict {n} step(s) after "
                f"{s} rows of warm-up.")
        state = self._state(y[:s], u[:s - 1], d[:s - 1], hidden=None)
        outputs, hidden = [], []
        for k in range(n):
            state = self._advance(state, u[s + k - 1], d[s + k - 1])
            outputs.append(state.y_window[-1])
            hidden.append(state.hidden[0])
        return np.array(outputs), np.array(hidden).reshape(n, self.state_width)

    def predict(self, frame: Mapping[str, np.ndarray],
                steps: Optional[int] = None) -> dict[str, np.ndarray]:
        """`rollout`'s outputs as `{y column: array}`."""
        outputs, _ = self.rollout(frame, steps)
        return {c: outputs[:, i] for i, c in enumerate(self.y_columns)}

    # ── helpers ──────────────────────────────────────────────────

    def _columns(self, frame: Mapping[str, np.ndarray], columns: list[str],
                 what: str) -> np.ndarray:
        """`[rows, len(columns)]` float32, in `columns` order."""
        missing = [c for c in self.y_columns + columns if c not in frame]
        if missing:
            raise KeyError(f"{what} is missing column(s) {missing}.")
        rows = len(frame[self.y_columns[0]])
        return np.array([np.asarray(frame[c], dtype=np.float32) for c in columns],
                        dtype=np.float32).reshape(len(columns), rows).T

    def describe(self) -> str:
        s = self.spec
        minutes = self.history_steps * self.timestep_seconds / 60
        return (
            f"{s['description'] or 'NeuroTemplate model'}  "
            f"(run {s['trained_from']['run_id'][:8]}, {s['trained_from']['model']})\n"
            f"  {len(self.y_columns)} outputs, {len(self.u_columns)} controls, "
            f"{len(self.d_columns)} disturbances\n"
            f"  timestep {self.timestep_seconds:g} s, warm-up {self.history_steps} "
            f"steps ({minutes:g} min), hidden state width {self.state_width}"
            + ("" if self.verified else "\n  " + UNVERIFIED)
        )


class Policy:
    """An exported control policy. `Policy("policy")` loads a policy directory.

    Stateless: one graph, one call per control step. Each input is a window
    of physical values, oldest row first, whose length, columns and alignment
    `policy.json` states (`inputs.<name>.steps` / `.columns` /
    `.current_row`), the columns the policy reads and nothing else:
    `y` and `d` end at the current step, and `d` and `r` may
    run past it into the known future (forecast weather; the reference
    columns — a comfort band, a setpoint schedule, a tariff). `u_history`,
    for a policy that reads past commands, holds the commands applied over
    the last `steps` steps and ends the step before the current one.
    """

    def __init__(self, policy_dir: str | Path = "policy"):
        policy_dir = Path(policy_dir)
        self.spec = _load_spec(policy_dir / "policy.json")
        self.inputs: dict[str, dict] = self.spec["inputs"]
        self.u_columns: list[str] = self.spec["u_columns"]
        if "mpc" in self.spec:
            self._planner = _Planner(policy_dir, self.spec)
        else:
            self._graph = _graph(policy_dir, "policy", self.spec)
        self._previous = None   # MPC's last plan, between `act` calls
        # MPC only: each window's solve status and `diverged` from the last call.
        self.status: list[str] = []
        self.diverged: list[bool] = []

    def act(self, y, u_history=None, d=None, r=None,
            time_s: Optional[float] = None) -> dict[str, float]:
        """The command for one step: `{u column: value}`.

        Each argument is `[steps, n]` for that input (see `self.inputs`);
        only the inputs `self.inputs` names are read. `time_s`, for an MPC policy
        only, is the step's deadline: planning stops once that many seconds
        have passed, if it has not converged first. An MPC plan that never scored
        finitely raises `RuntimeError`; `self.status` and `self.diverged` describe the solve.
        """
        windows = {"y": y, "u_history": u_history, "d": d, "r": r}
        feed = self._feed({name: None if windows[name] is None
                           else np.asarray(windows[name])[None] for name in self.inputs})
        if "mpc" in self.spec:
            u, self._previous, self.status, self.diverged = self._planner.plan(
                feed, self._previous, time_s)
            if self.status[0] == "failed":
                raise RuntimeError("the MPC plan never scored a finite objective "
                                   "(NaN or infinite at every Adam step): no command.")
        elif time_s is not None:
            raise ValueError("time_s is an MPC policy's planning deadline; this "
                             "policy is one graph call and does not plan.")
        else:
            u = self._run(feed)
        return {c: float(v) for c, v in zip(self.u_columns, u[0])}

    def act_batch(self, windows: Mapping[str, np.ndarray]) -> np.ndarray:
        """Commands for a batch of windows, `{input: [batch, steps, n]}` ->
        `[batch, n_u]`. For scoring many scenarios at once. An MPC policy
        plans each from scratch here; `act` starts from its last plan. A window
        whose plan failed is NaN, its `self.status` entry "failed"."""
        feed = self._feed(windows)
        if "mpc" in self.spec:
            u, _, self.status, self.diverged = self._planner.plan(feed, None)
            return u
        return self._run(feed)

    def _run(self, feed: dict[str, np.ndarray]) -> np.ndarray:
        """The graph's commands, once each is checked against the limits in force at
        this step (`control_bounds`, absent from packages exported before the check)."""
        u = self._graph(feed)[0]
        columns = list(u.T)
        u_index = {c: i for i, c in enumerate(self.u_columns)}

        def side(spec):
            if "value" in spec:
                return spec["value"]
            if spec["column"] in u_index:
                return columns[u_index[spec["column"]]] + spec["offset"]
            r = self.inputs["r"]
            return feed["r"][:, r["current_row"], r["columns"].index(spec["column"])] \
                + spec["offset"]

        for entry in self.spec.get("control_bounds", []):
            _limits(entry, side, "the policy's commands")
        return u

    def reset(self) -> None:
        """Forget MPC's last plan, as at the start of a new episode."""
        self._previous = None

    def _feed(self, windows: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
        missing = [name for name in self.inputs if windows.get(name) is None]
        if missing:
            raise KeyError(f"policy input(s) {missing} not supplied.")
        return {name: np.asarray(windows[name], dtype=np.float32) for name in self.inputs}

    def describe(self) -> str:
        s = self.spec
        shapes = ", ".join(f"{name} {spec['steps']}x{len(spec['columns'])}"
                           for name, spec in self.inputs.items())
        plans = ("" if "mpc" not in s else
                 f"\n  plans {s['mpc']['horizon']} steps ahead through model/, "
                 f"until {s['mpc']['patience']} Adam steps pass without the objective "
                 f"improving by {s['mpc']['rtol']:g} of it (at most "
                 f"{s['mpc']['max_iters']} steps)")
        return (f"{s['description'] or 'NeuroTemplate policy'}  "
                f"(run {s['trained_from']['run_id'][:8]}, {s['trained_from']['policy']})\n"
                f"  commands {len(self.u_columns)} controls from windows {shapes}" + plans)


class _Planner:
    """MPC, as `policy: mpc` runs it in training (`control.mpc`).

    For each window: a free command per step over the next `horizon` steps,
    held as its share of the actuation range in [0, 1], `umin + share *
    (umax - umin)` mapped onto `control_bounds`, rolled through the model
    graphs beside the policy and scored by the run's objective table. Adam
    at `lr` steps the share, clamped back into [0, 1] after every step,
    starting from the last plan shifted by one step (or, without one, from
    the last command applied). Each window stops once `patience` steps pass
    without its objective improving by more than `rtol` of it, and keeps
    the best plan it saw; the solve ends when every window has stopped, at
    `max_iters` steps, or at a deadline the caller passes. The first step's
    command is the action.

    Only a finite objective scores a plan. A window that never scored finitely has
    "failed" and its command is NaN, never the unscored start; the others are
    "patience", "max_iters" or "deadline". `diverged` marks a window that kept an
    earlier finite plan after its objective went nonfinite.
    """

    def __init__(self, policy_dir: Path, spec: dict):
        import torch

        self.torch = torch
        m = spec["mpc"]
        self.horizon, self.lr, self.hmax = m["horizon"], m["lr"], m["hmax"]
        self.rtol, self.patience, self.max_iters = m["rtol"], m["patience"], m["max_iters"]
        self.umin, self.umax = torch.tensor(m["umin"]), torch.tensor(m["umax"])
        self.bounds, self.terms = m["control_bounds"], m["terms"]
        u_columns = set(spec["u_columns"])
        for t in self.terms:
            if t["map"] != "first_difference":
                continue
            if self._from_applied(t, t["column"] in u_columns):
                if self.hmax < 2:
                    raise ValueError("a first_difference of a command needs the "
                                     "last applied command: hmax must be at least 2.")
            elif self.horizon < 2:
                raise ValueError(f"the first_difference {t['name']!r} over a one-step "
                                 "horizon has no difference to score.")
        model_dir = policy_dir.parent / "model"
        model = _load_spec(model_dir / "model.json")
        if model["graph_format"] != "torch":
            raise ValueError("an MPC policy plans with gradients, through torch "
                             "model graphs; model/ is not torch.")
        self.history, self.stateful = model["history_steps"], model["state"]["width"] > 0
        self.warm_start = _torch_module(model_dir / "warm_start.pt2", model)
        self.step = _torch_module(model_dir / "step.pt2", model)
        self.power = _torch_module(policy_dir / "power.pt2", spec) if m["power"] else None
        columns = {"y": spec["inputs"]["y"]["columns"], "u": spec["u_columns"],
                   "d": spec["inputs"]["d"]["columns"],
                   "r": spec["inputs"]["r"]["columns"] if "r" in spec["inputs"] else []}
        self.where = {c: (role, i) for role, cs in columns.items() for i, c in enumerate(cs)}

    def plan(self, feed: dict[str, np.ndarray], previous, time_s: Optional[float] = None):
        """(first commands [batch, nu], NaN where a window failed; the plan to start the
        next step from; each window's status; each window's `diverged`).
        `time_s` stops the solve once that many seconds have passed."""
        torch = self.torch
        deadline = None if time_s is None else time.perf_counter() + time_s
        y, d = torch.from_numpy(feed["y"]), torch.from_numpy(feed["d"])
        applied = torch.from_numpy(feed["u_history"])
        if applied.shape[1] != self.hmax - 1:
            raise ValueError(f"u_history holds {applied.shape[1]} applied commands; the "
                             f"planner needs the last {self.hmax - 1}.")
        r = torch.from_numpy(feed["r"]) if "r" in feed else None
        if previous is None:
            start = applied[:, -1:].expand(-1, self.horizon, -1)
            share = ((start - self.umin) / (self.umax - self.umin).clamp_min(1e-9)).clamp(0, 1)
        else:
            share = torch.cat([previous[:, 1:], previous[:, -1:]], dim=1)
        share = share.clone().requires_grad_(True)
        optimizer = torch.optim.Adam([share], lr=self.lr)
        n = len(share)
        best = torch.full((n,), torch.inf)
        reference = best.clone()
        best_share = share.detach().clone()
        wait = torch.zeros(n, dtype=torch.long)
        stopped = torch.zeros(n, dtype=torch.bool)
        finite = torch.ones(n, dtype=torch.bool)
        steps, ended = 0, "max_iters"
        while True:          # the library's `control.solver.solve`, step for step
            values = self._objective(share, y, applied, d, r)
            with torch.no_grad():
                v = values.detach()
                finite = torch.where(stopped, finite, torch.isfinite(v))
                better = ~stopped & finite & (v < best)
                best = torch.where(better, v, best)
                best_share[better] = share[better]
                improved = ~stopped & finite & (
                    torch.isinf(reference) | (v < reference - self.rtol * reference.abs()))
                reference = torch.where(improved, v, reference)
                wait = torch.where(improved, torch.zeros_like(wait), wait + 1)
                stopped |= wait >= self.patience
            if stopped.all() or steps == self.max_iters:
                break
            if deadline is not None and time.perf_counter() >= deadline:
                ended = "deadline"
                break
            optimizer.zero_grad()
            # Summed over windows: each is its own problem (control.solver).
            values.sum().backward()
            optimizer.step()
            steps += 1
            with torch.no_grad():
                share.clamp_(0, 1)
                share[stopped] = best_share[stopped]
        failed = ~torch.isfinite(best)
        status = ["failed" if bad else "patience" if halted else ended
                  for bad, halted in zip(failed.tolist(), stopped.tolist())]
        with torch.no_grad():
            u = self._commands(best_share, r)[:, 0].masked_fill(failed[:, None], torch.nan)
        return u.numpy(), best_share, status, (~finite & ~failed).tolist()

    @staticmethod
    def _from_applied(term: dict, is_command: bool) -> bool:
        """Difference a command from the last one applied
        (`control.losses.differences_from_applied`)."""
        return term["map"] == "first_difference" and is_command and term["target"] is None

    def _commands(self, share, r):
        """The plan's commands, [batch, horizon, nu], inside every bound."""
        u = self.umin + share * (self.umax - self.umin)
        columns = list(u.unbind(-1))
        for entry in self.bounds:          # in the order the sides read each other
            j = self.where[entry["column"]][1]
            low, high = _limits(entry, lambda side: self._side(side, columns, r), "the plan")
            share = (columns[j] - self.umin[j]) / (self.umax[j] - self.umin[j])
            columns[j] = low + share * (high - low)
        return self.torch.stack(columns, dim=-1)

    def _side(self, side: dict, columns: list, r):
        if "value" in side:
            return self.torch.full_like(columns[0], side["value"])
        role, i = self.where[side["column"]]
        # A command's bound reads the reference at the command's own step.
        x = columns[i] if role == "u" else r[:, self.hmax - 1:self.hmax - 1 + self.horizon, i]
        return x + side["offset"]

    def _rollout(self, u, y, applied, d):
        """The model's outputs after each planned command, [batch, horizon, ny]."""
        torch, h = self.torch, self.history
        ys = list(y.unbind(1))
        us = torch.cat([applied, u], dim=1)
        state, outputs = None, []
        for k in range(self.horizon):
            now = self.hmax - 1 + k
            feed = {"y": torch.stack(ys[now - h + 1:now + 1], dim=1),
                    "u": us[:, now - h + 1:now + 1], "d": d[:, now - h + 1:now + 1]}
            if state is not None:
                feed["state"] = state
            out = (self.warm_start if k == 0 else self.step)(**feed)
            y_next, state = out if self.stateful else (out, None)
            ys.append(y_next)
            outputs.append(y_next)
        return torch.stack(outputs, dim=1)

    def _objective(self, share, y, applied, d, r):
        """The run's objective per window, [batch], timed as training times it
        (`control.windows.scored_steps`): outputs at each step's end; commands and
        held signals from its start; bands at the end, like their target."""
        torch, hmax, horizon = self.torch, self.hmax, self.horizon
        u = self._commands(share, r)
        outputs = self._rollout(u, y, applied, d)
        held_start = hmax - 1

        def named(name, held, lead=False):
            if name == "power":
                return self.power(y=outputs, u=u, d=d[:, held_start:held_start + horizon])
            role, i = self.where[name]
            if role == "y":
                return outputs[..., i]
            if role == "u":     # lead: the last command applied
                return torch.cat([applied[:, -1:, i], u[..., i]], 1) if lead else u[..., i]
            start = held_start if held else hmax
            return (d if role == "d" else r)[:, start:start + horizon, i]

        total = 0.0
        for term in self.terms:
            band = term["target"] is not None and self.where.get(term["target"], ("",))[0] == "y"
            is_command = self.where.get(term["column"], ("",))[0] == "u"
            lead = self._from_applied(term, is_command)
            h = named(term["column"], not band, lead)
            if term["target"] is not None:
                h = h - named(term["target"], not band)
            if term["map"] == "relu":
                h = torch.relu(h)
            elif term["map"] == "nrelu":
                h = torch.relu(-h)
            elif term["map"] == "first_difference":
                h = h[:, 1:] - h[:, :-1]
            weight = None if term["weight"] is None else named(term["weight"], True)
            if weight is not None and term["map"] == "first_difference" and not lead:
                weight = weight[:, 1:]
            signed = term.get("signed", False)
            total = total + term["gain"] * _power_mean(torch, h, term["norm"], weight, signed)
        return total


def _power_mean(torch, h, q: float, weight, signed: bool = False):
    """Per window `(mean_t w·|h|^q)^(1/q)`, [batch]: the training
    objective's reduction (`control.losses.window_power_mean`); `signed` keeps
    h's sign (q = 1)."""
    a = h if signed else h.abs() if q == 1 else h.abs() ** q
    if weight is not None:
        a = a * weight
    per_window = a.mean(dim=1)
    if q != 1:
        positive = per_window > 0
        safe = torch.where(positive, per_window, torch.ones_like(per_window))
        per_window = torch.where(positive, safe ** (1.0 / q), torch.zeros_like(per_window))
    return per_window


# ── reproducing the shipped reference ────────────────────────────


def max_differences(name: str, expected, actual, labels: list[str],
                    row: str = "step") -> np.ndarray:
    """Each column's largest |actual - expected| over two `[rows, len(labels)]`
    arrays, after refusing what cannot be compared: another shape (one that
    would broadcast included), or a non-finite value or difference, named by
    its row and column."""
    expected = np.asarray(expected, dtype=np.float64)
    actual = np.asarray(actual, dtype=np.float64)
    shape = (len(expected), len(labels))
    if expected.shape != shape or actual.shape != shape:
        raise ValueError(f"{name}: cannot compare {actual.shape} with the expected "
                         f"{expected.shape}: both must be [{row}s, {len(labels)}].")
    with np.errstate(over="ignore", invalid="ignore"):   # refused just below
        difference = np.abs(actual - expected)
    for what, values in (("expected", expected), ("got", actual),
                         ("difference", difference)):
        bad = np.argwhere(~np.isfinite(values))
        if len(bad):
            i, j = bad[0]
            raise ValueError(f"{name}: {what} is {values[i, j]} at {row} {i}, "
                             f"{labels[j]} ({len(bad)} non-finite value(s)).")
    return difference.max(axis=0, initial=0.0)


def check_scales(name: str, scales: Mapping[str, float]) -> None:
    """Refuse a normalisation scale or tolerance that is not positive and finite."""
    bad = {c: s for c, s in scales.items() if not (
        isinstance(s, Real) and not isinstance(s, bool) and np.isfinite(s) and s > 0)}
    if bad:
        raise ValueError(f"{name} must be positive and finite; got {bad}.")


def state_labels(width: int) -> list[str]:
    return [f"state[{i}]" for i in range(width)]


#: The model graphs a rollout runs, for naming where a comparison failed.
MODEL_GRAPHS = "model (warm_start graph at step 0, step graph after)"


def read_csv(path: str | Path) -> tuple[list[str], dict[str, np.ndarray]]:
    """A CSV whose first column is an index -> (index, {column: float64 array}).
    Refuses a repeated column name or a row of another length than the header."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    if not rows or not rows[0]:
        raise ValueError(f"{path} has no header.")
    header, body = rows[0], rows[1:]
    if len(set(header)) != len(header):
        raise ValueError(f"{path} repeats a column name: {header}.")
    ragged = [i for i, row in enumerate(body) if len(row) != len(header)]
    if ragged:
        raise ValueError(f"{path}: row {ragged[0]} has a different number of cells than "
                         f"the header ({len(ragged)} such row(s)).")
    index = [row[0] for row in body]
    columns = {name: np.array([float(row[i]) for row in body])
               for i, name in enumerate(header) if i > 0}
    return index, columns


def window_columns(name: str, entry: Mapping) -> list[str]:
    """The fixture columns holding one `[steps, n]` window of input `name`
    (a `policy.json` input entry), time-major: `y[0].zone T`, ... The C
    validate.c reads them in this order."""
    return [f"{name}[{t}].{column}"
            for t in range(entry["steps"]) for column in entry["columns"]]


def _read_fixture(path: str | Path, columns: list[str], rows: int) -> dict[str, np.ndarray]:
    """Check the fixture before selecting columns or reshaping windows."""
    index, table = read_csv(path)
    missing = [c for c in columns if c not in table]
    extra = sorted(table.keys() - set(columns))
    if missing or extra:
        raise ValueError(f"{path} is missing column(s) {missing} and has unexpected "
                         f"column(s) {extra}.")
    if type(rows) is not int or rows <= 0 or len(index) != rows:
        raise ValueError(f"{path} has {len(index)} rows; its REFERENCE.json promises {rows}.")
    return table


def _read_expected(path: Path, columns: list[str], rows: int) -> np.ndarray:
    table = _read_fixture(path, columns, rows)
    return np.column_stack([table[c] for c in columns])


def read_windows(path: str | Path, inputs: Mapping[str, Mapping],
                 rows: Optional[int] = None) -> dict[str, np.ndarray]:
    """Policy windows stored one per row (`policy/reference/inputs.csv`) ->
    `{input: [windows, steps, n]}` float32, ready for `Policy.act_batch`."""
    columns = {name: window_columns(name, entry) for name, entry in inputs.items()}
    if rows is None:
        _, table = read_csv(path)
    else:
        table = _read_fixture(path, [c for group in columns.values() for c in group], rows)
    return {name: np.column_stack([table[c] for c in columns[name]])
                    .astype(np.float32).reshape(-1, entry["steps"], len(entry["columns"]))
            for name, entry in inputs.items()}


@dataclass(frozen=True)
class ReferenceCheck:
    """This machine's answers against the trained model's own, per column."""
    name: str                     # "model" or "policy"
    error: dict[str, float]
    tolerance: dict[str, float]
    state_error: float = 0.0
    state_tolerance: float = 0.0
    # MPC only: the share of windows whose every command is within tolerance,
    # and the share required. Planning through a surrogate with a latch or a
    # clamp can take another path from a one-ulp difference, on a few windows.
    share: Optional[float] = None
    required_share: Optional[float] = None

    @property
    def ok(self) -> bool:
        if self.share is not None:
            return self.share >= self.required_share
        return (all(self.error[c] <= self.tolerance[c] for c in self.error)
                and self.state_error <= self.state_tolerance)

    def report(self) -> str:
        worst = max(self.error, key=lambda c: self.error[c] / self.tolerance[c])
        lines = [f"  {self.name}: worst column {worst}: {self.error[worst]:.2e} "
                 f"(tolerance {self.tolerance[worst]:.0e})"]
        if self.name == "model":
            lines.append(f"  {self.name}: hidden state max |difference| "
                         f"{self.state_error:.2e} (tolerance {self.state_tolerance:.0e})")
        bad = [c for c in self.error if self.error[c] > self.tolerance[c]]
        if bad:
            where = "on some windows" if self.share is not None else ""
            lines.append(f"  {self.name}: out of tolerance {where}: {bad}".replace("  :", ":"))
        if self.state_error > self.state_tolerance:
            lines.append("  the hidden state disagrees: warm-up or step is wrong, "
                         "not just the output layer")
        if self.share is not None:
            lines.append(f"  {self.name}: {self.share * 100:.1f}% of windows within "
                         f"tolerance (required {self.required_share * 100:.0f}%)")
        return "\n".join(lines)


def check_reference(root: str | Path = ".") -> list[ReferenceCheck]:
    """Reproduce every shipped `<artifact>/reference/` with this machine's
    runtime. An artifact without one (a model exported unverified) has
    nothing to reproduce and is not checked.

    The expected files were written by the trained torch model at export
    time, not by these graphs, so passing means the whole chain — trained
    model, export, this runtime, this platform — reproduces the model.
    """
    root = Path(root)
    if not ((root / "model").is_dir() or (root / "policy").is_dir()):
        raise FileNotFoundError(f"{root} holds neither model/ nor policy/.")
    checks = []
    if (root / "model" / "reference").is_dir():
        checks.append(_check_model(root / "model"))
    if (root / "policy" / "reference").is_dir():
        checks.append(_check_policy(root / "policy"))
    return checks


def _check_model(model_dir: Path) -> ReferenceCheck:
    model = Model(model_dir)
    reference_dir = model_dir / "reference"
    reference = json.loads((reference_dir / "REFERENCE.json").read_text(encoding="utf-8"))
    tolerance = reference["tolerance"]
    check_scales("model/reference output tolerance", tolerance["y"])
    check_scales("model/reference hidden tolerance", {"state": tolerance["state"]})
    steps = reference["steps"]
    frame = _read_fixture(reference_dir / "example_input.csv",
                          model.y_columns + model.u_columns + model.d_columns,
                          model.history_steps + steps)
    expected = _read_expected(reference_dir / "expected_output.csv", model.y_columns, steps)
    outputs, hidden = model.rollout(frame, steps)

    worst = max_differences(f"{MODEL_GRAPHS} outputs", expected, outputs, model.y_columns)
    error = dict(zip(model.y_columns, map(float, worst)))
    state_error = 0.0
    if model.state_width:
        names = [f"{slot['block']}[{i}]" for slot in model.spec["state"]["slots"]
                 for i in range(slot["width"])]
        target = _read_expected(reference_dir / "expected_state.csv", names, steps)
        state_error = float(max_differences(f"{MODEL_GRAPHS} state", target, hidden,
                                            state_labels(model.state_width)).max())
    return ReferenceCheck("model", error, tolerance["y"], state_error, tolerance["state"])


def _check_policy(policy_dir: Path) -> ReferenceCheck:
    reference_dir = policy_dir / "reference"
    reference = json.loads((reference_dir / "REFERENCE.json").read_text(encoding="utf-8"))
    policy = Policy(policy_dir)
    tolerance = reference["tolerance"]
    check_scales("policy/reference tolerance", tolerance["u"])
    if "mpc" in policy.spec:
        share = tolerance.get("share")
        if type(share) not in (int, float) or not 0 < share <= 1:
            raise ValueError(f"MPC agreement share must be in (0, 1], got {share!r}.")
    elif "share" in tolerance:
        raise ValueError("Only an MPC policy can specify an agreement share.")

    count = reference["windows"]
    expected = _read_expected(reference_dir / "expected_actions.csv", policy.u_columns, count)
    windows = read_windows(reference_dir / "inputs.csv", policy.inputs, count)
    actions = policy.act_batch(windows)
    worst = max_differences("policy commands", expected, actions, policy.u_columns, "window")
    error = dict(zip(policy.u_columns, map(float, worst)))
    if "share" not in tolerance:
        return ReferenceCheck("policy", error, tolerance["u"])
    differences = np.abs(actions - expected)
    within = (differences <= np.array([tolerance["u"][c] for c in policy.u_columns])).all(1)
    return ReferenceCheck("policy", error, tolerance["u"], share=float(within.mean()),
                          required_share=tolerance["share"])
