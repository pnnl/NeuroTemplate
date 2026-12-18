"""
Splitting a multi-output model into independent per-block sub-models.

A *block* is a group of Y channels that gets its own sub-model: its own
parameters, its own architecture, and (for stateful families like
`rc_network` and `gru`) its own hidden state. Blocks hold their own parameters and
hidden state. Inter-block conduction is deliberately out of scope; `reads`
and `driven_by` below are the two kinds of coupling that are in scope.

What a block owns
==================

  Y      its own channels, and only its own. Every Y channel belongs to
         exactly one block.
  U      its own actuation, plus any U channel no block claimed. Unclaimed
         U channels are treated as *shared* and handed to every block,
         which is what you want for a single air handler serving several
         blocks.
  D      all of it by default. A block may instead name a subset — D has
         no partition requirement, since it is exogenous and shared by
         nature: two blocks may each claim the same column, or all of it,
         with no conflict.
  reads  other blocks' Y channels this block may also see as an ordinary
         input, as of the row before the step (see `Block.y_in_idx`).
  model  the family this block builds under (e.g. "mlp", "rc_network"). The
         config's `block_models` wins over it, and without either the block
         takes `cfg.model`: a spec that never sets `model` swaps every block's
         family from the config, by one line.
  inputs the setpoints it reads as a thermostat's error against one of its own Y
         channels (`hinge`). Anything undeclared is an ordinary network input.
  ambient
         the one D column that is the outdoor temperature, if any. Only the
         thermal families act on it (conduction to the outdoors, a capacity
         that follows it); others see the column as an ordinary input.
  scale  what sets a thermal zone's units: `{input or parameter: value}`, what
         `nt data ladder` pins. Temperature alone places only gain / C. Absent,
         the zone's one heat input (its `driven_by` column, else its one U) is
         a heat in kW, pinned at 1 (`zone_scale`); declare it for anything else,
         e.g. `{"Power [kW]": 3.0}` for a power behind a COP of 3, or
         `{"C_Ti": 2.0}` for a capacitance from design data.
  solar  the one D column that is solar irradiance, if any: the input the
         ladder may also route into the mass or the envelope.
  driven_by
         other blocks' Y channels this block reads *as of this step*: the
         block runs after them, and each such column's rows mean what a U's
         do, row j held over the step from j to j + 1, the last row the
         producer's fresh output. See `dynamics.BlockStack`.
  predicts
         whether this block's output is a change on the last row (`increment`) or
         the `value` itself. Absent means the run's `cfg.predicts`. A meter
         is a value: as an increment it integrates its own errors.
  params the block's physical priors, keyed by the family that reads them:
         `{"rc_network": <nt data ladder's declaration>}`,
         `{"thermostat": <nt data thermostat's>}`. Only the family the block
         takes reads its entry, so a block can keep priors for a family it is
         swapped out of, and a family's missing entry is a loud error.

The setpoint hinge
==================

    "inputs": {
        "Cool SP [°C]": {"target": "Zone Temp [°C]", "map": "nrelu"},
    }

The setpoint reaches the family as `relu(zone − setpoint)` (`nrelu`, cooling) or
`relu(setpoint − zone)` (`relu`, heating), against one of the block's *own* Y channels;
see `hinge`. Pairing with another block's channel is refused: that is what `reads` is
for. A block with a hinge has exactly one Y channel. An `rc_network` block declares none:
a `thermostat` block is the setpoint's physics.

Nothing is inferred: a dataset whose actuator is metered power rather than a setpoint
never writes one.

Where the split comes from
===========================

An optional `block_mapping` hook in the application's modeling hooks file:

    def block_mapping(nm_mapping, cfg):
        return {
            "north": {"Y": ["North Zone Air Temperature [°C]"],
                      "U": ["North Cooling Setpoint [°C]"],
                      "model": "rc_network", ...},
            "power": {"Y": ["Total Power [W]"],
                      "reads": ["North Zone Air Temperature [°C]"],
                      "D": ["Ambient Temperature [degC]"],
                      "model": "mlp"},
        }

With no hook, `build_blocks` returns a single block holding every channel
and reading every D column: one model over everything. The hook is what
restricts *which setpoint drives which block* (and which block reads which
other block's state); you only need it when that restriction matters.

What this module does NOT do
=============================

There is no per-block override of a family's hyperparameters (hidden_size,
num_layers, ...) — `model` is a family name, nothing more. Every block
built from the same family shares cfg's hyperparameters. CLAUDE.md's YAGNI
rule is the reason: nothing today needs a north zone with a bigger MLP
than the south zone, and adding the knob before something does would be
exactly the speculative extension point the rules warn against.

Time constants are the exception, and `params` is where they go: they are
a property of the zone, not a hyperparameter. Two zones with different
envelopes have different priors, and the block is where a zone is declared.
"""

from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

from neurotemplate._typing import beartype
from neurotemplate.modeling.hinge import MAP_SIGNS


@dataclass(frozen=True)
class Block:
    """One independent sub-model's slice of the Y, U and D channel lists.

    `y_idx`, `u_idx` and `d_idx` index into `nm_mapping["Y"]`,
    `nm_mapping["U"]` and `nm_mapping["D"]`. `reads` also indexes into
    `nm_mapping["Y"]`, naming OTHER blocks' channels this block may see.

    `model` is a family name (e.g. "mlp", "rc_network") or None, meaning "use
    cfg.model" — see `dynamics.resolve_family` for how a block's family is
    settled, and the module docstring for why there is no per-block
    hyperparameter override.
    """

    name: str
    y_idx: tuple[int, ...]
    u_idx: tuple[int, ...]
    #: The Y column names behind `y_idx`, carried so a block can label its
    #: per-channel numbers on the reportcard without being handed nm_mapping.
    y_names: tuple[str, ...]
    d_idx: tuple[int, ...] = ()
    reads: tuple[int, ...] = ()
    model: Optional[str] = None
    #: The U and D column names behind `u_idx` / `d_idx`, in the same order,
    #: so per-column declarations can be resolved and labelled without
    #: nm_mapping.
    u_names: tuple[str, ...] = ()
    d_names: tuple[str, ...] = ()
    #: `{U column: {"target": Y column, "map": "relu" | "nrelu"}}`, the block's setpoint
    #: hinges, validated by `build_blocks`. Empty means every column is an ordinary input.
    inputs: dict[str, dict] = field(default_factory=dict)
    ambient: Optional[str] = None
    scale: Optional[dict[str, float]] = None
    solar: Optional[str] = None
    #: The block's physical priors, `{name: value}`, JSON-safe; validated by
    #: the family's builder, which is the one that knows the names.
    params: dict = field(default_factory=dict)
    #: The Y column names behind `reads`, in `y_in_idx` order.
    read_names: tuple[str, ...] = ()
    #: The subset of `read_names` this block reads as of this step.
    driven_by: tuple[str, ...] = ()
    #: "increment" or "value"; None means the run's.
    predicts: Optional[str] = None

    @property
    def ny(self) -> int:
        """Output width: how many Y channels this block predicts."""
        return len(self.y_idx)

    @property
    def nu(self) -> int:
        return len(self.u_idx)

    @property
    def nd(self) -> int:
        return len(self.d_idx)

    @property
    def y_in_idx(self) -> tuple[int, ...]:
        """Y positions this block reads, as opposed to `y_idx` (predicts).

        Own channels first, then anything read from other blocks (sorted),
        so a family that only ever looks at "its own state" keeps reading
        the same leading slice it always has.

        `reads` is an ordinary input that sees the row before; a `driven_by`
        column is the same entry read one row later, its last row what its
        producer wrote this step (see `dynamics.BlockStack`). An `rc_network`
        takes `driven_by` columns only: its network says where each goes.
        """
        return tuple(self.y_idx) + tuple(sorted(self.reads))

    @property
    def y_in_names(self) -> tuple[str, ...]:
        """The Y column names behind `y_in_idx`."""
        return self.y_names + self.read_names

    @property
    def ny_in(self) -> int:
        """Input width: own channels plus anything read from elsewhere."""
        return len(self.y_in_idx)


def _resolve(columns: list[str], names: list[str], block: str, key: str,
             source: Optional[str] = None) -> list[int]:
    """Map column names to their positions in `columns`, or raise.

    `key` names the spec field being validated (e.g. "Y", "reads"); `source`
    names the nm_mapping list the names must come from, when it differs
    from `key` — `reads` names live in nm_mapping["Y"], not a "reads" role.
    """
    source = source or key
    missing = [n for n in names if n not in columns]
    if missing:
        raise ValueError(
            f"block_mapping: block {block!r} lists {key} column(s) {missing} that "
            f"are not in nm_mapping[{source!r}] ({columns})."
        )
    return [columns.index(n) for n in names]


#: Every key a block spec may set. Anything else is a typo: the declaration
#: keys change what the block fits without changing its shape, so a
#: misspelled one has no other way of announcing itself.
BLOCK_KEYS = frozenset({"Y", "U", "D", "reads", "driven_by", "predicts", "model", "inputs",
                        "ambient", "scale", "solar", "params"})


def _resolve_inputs(spec: dict, block: str, y_names: list[str],
                    u_names: list[str], d_names: list[str],
                    ) -> tuple[dict[str, dict], Optional[str]]:
    """Validated `(inputs, ambient)` for one block, every problem named at once."""
    inputs = spec.get("inputs", {})
    ambient = spec.get("ambient")
    problems = []

    if ambient is not None and ambient not in d_names:
        problems.append(f"`ambient` ({ambient!r}) is not one of this block's D "
                        f"columns {d_names}.")
    scale = spec.get("scale")
    if scale is not None and (not isinstance(scale, dict) or not scale or any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0
            for v in scale.values())):
        problems.append(f"`scale` must map an input or parameter to its positive value; "
                        f"got {scale!r}.")
    if spec.get("predicts") not in (None, "increment", "value"):
        problems.append(f"`predicts` must be `increment` or `value`; got {spec['predicts']!r}.")
    if spec.get("solar") is not None and spec["solar"] not in d_names:
        problems.append(f"`solar` ({spec['solar']!r}) is not one of this block's D "
                        f"columns {d_names}.")

    for column, entry in inputs.items():
        if column not in u_names:
            problems.append(f"`inputs` names {column!r}, which is not one of this block's "
                            f"U columns {u_names}: a hinge is a setpoint.")
        if not isinstance(entry, dict) or set(entry) != {"target", "map"}:
            problems.append(f"`inputs[{column!r}]` must be {{target, map}}; got {entry!r}.")
            continue
        if entry["map"] not in MAP_SIGNS:
            problems.append(f"`inputs[{column!r}]` has map {entry['map']!r}; expected one of "
                            f"{list(MAP_SIGNS)}.")
        if entry["target"] not in y_names:
            problems.append(f"`inputs[{column!r}]` targets {entry['target']!r}, which is not "
                            f"one of this block's own Y channels {y_names}. To see another "
                            "block's, use `reads`.")
        if len(y_names) != 1:
            problems.append(f"`inputs[{column!r}]` is a hinge, so this block must have exactly "
                            f"one Y channel; it has {y_names}.")

    if problems:
        raise ValueError(
            f"block_mapping: block {block!r} has an invalid declaration:\n  - "
            + "\n  - ".join(problems)
        )
    return dict(inputs), ambient


@beartype
def build_blocks(
    nm_mapping: dict[str, list[str]],
    block_spec: Optional[dict[str, dict]] = None,
    every_y_claimed: bool = True,
) -> list[Block]:
    """Turn a `block_mapping` hook result into validated index slices.

    `block_spec` is `{block_name: {"Y": [...], "U": [...], "D": [...],
    "reads": [...], "model": "...", "inputs": {...}, "ambient": "...",
    "params": {...}}}`.
    Passing None (no hook) gives one block holding every Y and U channel
    and reading every D column.

    `every_y_claimed=False` is for `nt data ladder` and `nt data thermostat`, which fit one
    part of a model whose other blocks need not exist yet: a Y may then go unclaimed.

    Raises ValueError if:
      - Y is not partitioned exactly: every Y channel in one and only one
        block.
      - a U column is claimed by more than one block. (D has no such
        rule — it is shared by nature, so several blocks may each claim
        the same column, or all of it, with no conflict.)
      - a Y, U, D or `reads` name is not in the corresponding nm_mapping
        list.
      - a `reads` entry names a channel the block already owns as Y
        output — reading your own Y is automatic and needs no declaration.
      - an `inputs` or `ambient` declaration is malformed (see the module
        docstring); every problem in a block is listed in one message.
      - a shared U column is a hinge in more than one block.
      - a block sets a key that is not one of `BLOCK_KEYS`.
    """
    y_cols, u_cols, d_cols = nm_mapping["Y"], nm_mapping["U"], nm_mapping["D"]

    if block_spec is None:
        return [Block("all", tuple(range(len(y_cols))), tuple(range(len(u_cols))),
                      tuple(y_cols), tuple(range(len(d_cols))),
                      u_names=tuple(u_cols), d_names=tuple(d_cols))]

    if not block_spec:
        raise ValueError("block_mapping returned an empty mapping; return None instead.")

    claimed_y: list[int] = []
    claimed_u: list[int] = []
    per_block: list[tuple] = []
    for name, spec in block_spec.items():
        unknown_keys = sorted(set(spec) - BLOCK_KEYS)
        if unknown_keys:
            raise ValueError(
                f"block_mapping: block {name!r} has unrecognized key(s) "
                f"{unknown_keys}; expected some of {sorted(BLOCK_KEYS)}. A "
                "misspelled `inputs` or `ambient` would otherwise sit inert "
                "and silently change the physics the block is fitting."
            )
        y_idx = _resolve(y_cols, spec.get("Y", []), name, "Y")
        u_idx = _resolve(u_cols, spec.get("U", []), name, "U")
        # Absent "D" means all of D; present means exactly the named subset
        # — no partition requirement, D is shared by nature.
        d_idx = (list(range(len(d_cols))) if "D" not in spec
                 else _resolve(d_cols, spec["D"], name, "D"))
        driven = spec.get("driven_by", [])
        reads_idx = _resolve(y_cols, spec.get("reads", []) + driven, name, "reads", source="Y")
        model = spec.get("model")

        if not y_idx:
            raise ValueError(f"block_mapping: block {name!r} claims no Y channels.")
        owned = sorted(set(y_idx) & set(reads_idx))
        if owned:
            raise ValueError(
                f"block_mapping: block {name!r} lists {[y_cols[i] for i in owned]} "
                "in `reads`, but it already owns them as Y output. Reading your "
                "own Y is automatic; only list channels another block produces."
            )

        claimed_y += y_idx
        claimed_u += u_idx
        per_block.append((name, y_idx, u_idx, d_idx, reads_idx, model, spec))

    counts = Counter(claimed_y)
    duplicated = sorted({y_cols[i] for i, n in counts.items() if n > 1})
    if duplicated:
        raise ValueError(
            f"block_mapping: Y column(s) {duplicated} are claimed by more than "
            "one block. Each Y channel belongs to exactly one block."
        )
    unclaimed_y = [c for i, c in enumerate(y_cols) if i not in claimed_y]
    if unclaimed_y and every_y_claimed:
        raise ValueError(
            f"block_mapping: Y column(s) {unclaimed_y} are not claimed by any "
            "block. Every Y channel belongs to exactly one block."
        )
    duplicated_u = sorted({u_cols[i] for i in claimed_u if claimed_u.count(i) > 1})
    if duplicated_u:
        raise ValueError(
            f"block_mapping: U column(s) {duplicated_u} are claimed by more than "
            "one block. Leave a U channel out entirely to share it with all blocks."
        )

    # Whatever no block asked for is shared equipment: hand it to everyone.
    shared_u = [i for i in range(len(u_cols)) if i not in claimed_u]
    blocks = []
    for name, y_idx, u_idx, d_idx, reads_idx, model, spec in per_block:
        u_idx = sorted(u_idx + shared_u)
        y_names = [y_cols[i] for i in y_idx]
        u_names = [u_cols[i] for i in u_idx]
        d_names = [d_cols[i] for i in d_idx]
        inputs, ambient = _resolve_inputs(spec, name, y_names, u_names, d_names)
        params = spec.get("params", {})
        if not isinstance(params, dict):
            raise ValueError(f"block_mapping: block {name!r} has `params` "
                             f"{params!r}; expected a mapping.")
        blocks.append(Block(
            name, tuple(y_idx), tuple(u_idx), tuple(y_names), tuple(d_idx),
            tuple(reads_idx), model, tuple(u_names), tuple(d_names), inputs, ambient,
            spec.get("scale"), spec.get("solar"), dict(params),
            tuple(y_cols[i] for i in sorted(reads_idx)), tuple(spec.get("driven_by", [])),
            spec.get("predicts"),
        ))
    _check_one_hinge_per_column(blocks)
    return run_order(blocks)


def declaration(block: Block, family: str, fit: str) -> dict:
    """The block's `params[family]`. A string is the path of a JSON file
    holding it, such as the one `fit` writes, read now: when the model is
    built, not when `block_mapping` runs, so the fit that writes the file can
    read the same blocks before it exists."""
    where = f"{family} block {block.name!r}"
    decl = block.params.get(family)
    if decl is None:
        raise ValueError(f"{where}: params has no `{family}` entry. Run `{fit}` and "
                         f"give the file it writes: {{{family!r}: 'ladder/....json'}}")
    if not isinstance(decl, str):
        return decl
    path = Path(decl)
    if not path.exists():
        raise ValueError(f"{where}: {decl} not found. Run `{fit}` first; if it ran and "
                         "skipped this block, its data cannot place one, so give the "
                         "block another `model`.")
    return read_json(path, where)


def read_json(path: Path, where: str) -> dict:
    """A declaration file, refusing invalid JSON and any key it lists twice
    (JSON would keep only the last, silently: an edge, say)."""
    try:
        return json.loads(Path(path).read_text(), object_pairs_hook=_unique_keys)
    except json.JSONDecodeError as e:
        raise ValueError(f"{where}: {path} is not valid JSON: {e}") from None
    except _RepeatedKeys as e:
        raise ValueError(f"{where}: {path} lists {e} twice; JSON keeps only the last") from None


class _RepeatedKeys(ValueError):
    pass


def _unique_keys(pairs: list) -> dict:
    keys = [k for k, _ in pairs]
    repeated = sorted({k for k in keys if keys.count(k) > 1})
    if repeated:
        raise _RepeatedKeys(repeated)
    return dict(pairs)


def zone_scale(block: Block) -> tuple[Optional[dict[str, float]], list[str]]:
    """`(scale, candidates)`: the block's declared `scale`, or else its one heat
    input pinned at 1, a heat in kW. The heat is the `driven_by` column (a
    thermostat's output), else the U; with more than one candidate, or none,
    the scale is None and `candidates` says what to choose from."""
    if block.scale is not None:
        return dict(block.scale), []
    candidates = list(block.driven_by) or list(block.u_names)
    return ({candidates[0]: 1.0} if len(candidates) == 1 else None), candidates


def run_order(blocks: list[Block]) -> list[Block]:
    """`blocks` with every block after those that drive it; a stable sort, so
    a spec with no `driven_by` keeps its order. A cycle has no order to run in, and a column
    no block produces yet (`every_y_claimed=False`) holds nothing up."""
    producer = {column: block.name for block in blocks for column in block.y_names}
    ordered: list[Block] = []
    remaining = list(blocks)
    while remaining:
        done = {block.name for block in ordered}
        ready = next((b for b in remaining
                      if all(c not in producer or producer[c] in done for c in b.driven_by)), None)
        if ready is None:
            raise ValueError("block_mapping: `driven_by` forms a cycle among "
                             f"{[b.name for b in remaining]}; close a loop through "
                             "`reads`, which sees the row before.")
        ordered.append(ready)
        remaining.remove(ready)
    return ordered


def _check_one_hinge_per_column(blocks: list[Block]) -> None:
    """A hinge rewrites its column once, for every block that sees it, so a shared column
    declared by two blocks can only mean one of them, and which one would be decided by
    dict order, silently."""
    declared_by: dict[str, list[str]] = {}
    for block in blocks:
        for column in block.inputs:
            declared_by.setdefault(column, []).append(block.name)
    clashes = {column: names for column, names in declared_by.items() if len(names) > 1}
    if clashes:
        raise ValueError(
            f"block_mapping: U column(s) declared a hinge by more than one block: "
            f"{clashes}. A hinge rewrites its column once, against one target, for every "
            "block that sees it; declare it in one block only."
        )

