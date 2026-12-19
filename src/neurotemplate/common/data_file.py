"""
`data.yaml`: where the record is and which column plays which role, once, for both
the model and the controller.

    train: data/train.csv        # one path, or a list: no window spans two files
    dev: data/dev.csv
    test: data/test.csv
    columns:
      Y: [...]                   # what the model predicts
      U: [...]                   # what a controller writes
      D: [...]                   # what is known without the plant
      R: [...]                   # controller references such as bands and tariffs

Only Y, U and D enter the model. Unassigned columns are ignored.

Relative paths are read from the directory the file is in.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Union

import yaml

from neurotemplate.common.config import ConfigError

MODEL_ROLES = ("Y", "U", "D")
ROLES = (*MODEL_ROLES, "R")
SPLITS = ("train", "dev", "test")
#: What the CSV loader adds to every record: elapsed seconds, `t` in every window.
TIME_COLUMN = "sec_elapsed"
#: The names the CSV loader takes as a record's time column, in any case.
TIME_NAMES = ("timestamp", "time", "date", "datetime")


@dataclass(frozen=True)
class DataFile:
    """A parsed `data.yaml`. Every split is a list of one or more paths."""
    path: Path
    train: list[str]
    dev: list[str]
    test: list[str]
    columns: dict[str, list[str]]

    def splits(self) -> dict[str, list[str]]:
        return {"train": self.train, "dev": self.dev, "test": self.test}


def _paths(name: str, value, base: Path, source: Path) -> list[str]:
    values = [value] if isinstance(value, str) else value
    if not isinstance(values, list) or not values or not all(
            isinstance(v, str) and v for v in values):
        raise ConfigError(f"{source}: `{name}` must be a path or a list of paths; got {value!r}.")
    return [str(base / v) for v in values]


def load_data_file(path: Union[str, Path]) -> DataFile:
    """`path` parsed and its shape checked; whether the files and columns exist is for
    whoever reads them."""
    source = Path(path).expanduser()
    if not source.exists():
        raise FileNotFoundError(
            f"{source} not found, in {Path.cwd()}. It says where the record is and which "
            "column plays which role: `nt init` writes one.")
    raw = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    unknown = sorted(set(raw) - {*SPLITS, "columns"})
    missing = [name for name in SPLITS if name not in raw]
    if unknown or missing:
        raise ConfigError(f"{source}: it holds {list(SPLITS)} and `columns`; unknown keys "
                          f"{unknown}, missing {missing}.")
    columns = raw.get("columns") or {}
    if not isinstance(columns, dict):
        raise ConfigError(f"{source}: columns must map roles to lists of column names.")
    for role, names in columns.items():
        if names is None and role in MODEL_ROLES:
            columns[role] = []
            continue
        if not isinstance(names, list) or not all(isinstance(c, str) and c for c in names):
            raise ConfigError(f"{source}: columns.{role} must be a list of column names.")
    stray = sorted(set(columns) - set(ROLES))
    if stray:
        raise ConfigError(f"{source}: `columns` holds the roles {list(ROLES)}; it also has {stray}.")
    references = columns.get("R", [])
    reserved = {TIME_COLUMN, "power"} | {c for role in MODEL_ROLES for c in columns.get(role, [])}
    conflicts = sorted(c for c in set(references) if c in reserved or references.count(c) > 1)
    if conflicts:
        raise ConfigError(f"{source}: columns.R has duplicate, reserved or model columns: {conflicts}")
    return DataFile(source, *(_paths(name, raw[name], source.parent, source) for name in SPLITS),
                    {role: columns.get(role, []) for role in ROLES})


def _no_roles_yet(data_file: DataFile, columns: list[str]) -> str:
    """The record's columns, then what to do with them.

    The names are bare lines, not YAML, so the list cannot be pasted in as a role: a
    model trained on every column in Y is not a first draft worth an hour. The
    instructions come last, where a long column list leaves the screen."""
    return "\n".join([
        f"The record's {len(columns)} columns:", "",
        *(f"  {c}" for c in columns), "",
        f"{data_file.path} assigns no columns yet. In its `columns`, move each column",
        "above into its role, as a list: `Y: [a, b]`.",
        "  Y: what the model predicts",
        "  U: what a controller writes",
        "  D: what is known without the plant, from a schedule or a forecast",
        "  R: controller references such as comfort limits and tariffs",
        "A column you leave out is simply not read.",
    ])


def nm_mapping(data_file: DataFile, record_columns: list[str]) -> dict[str, list[str]]:
    """`{"Y", "U", "D", "R", "t"}` from `data_file`, every name checked against the record's
    columns and every problem listed at once. With no roles assigned at all this is the
    first thing a project hits, so it stops and lists the columns to sort."""
    available = [c for c in record_columns if c != TIME_COLUMN]
    named = [c for role in ROLES for c in data_file.columns[role]]
    if not named:
        raise SystemExit(_no_roles_yet(data_file, available))
    problems = []
    unknown = [c for c in named if c not in record_columns]
    if unknown:
        problems.append(f"columns not in the record: {unknown}")
    repeated = sorted({c for c in named if named.count(c) > 1})
    if repeated:
        problems.append(f"columns in more than one role (or twice in one): {repeated}")
    if not data_file.columns["Y"]:
        problems.append("Y is empty, so the model has nothing to predict")
    if problems:
        raise ValueError(f"{data_file.path}:\n  - " + "\n  - ".join(problems)
                         + f"\nThe record has: {available}")
    return {**data_file.columns, "t": [TIME_COLUMN]}


def _header_columns(path: str) -> Union[list[str], None]:
    """The columns the loader would give `path`, from its header row alone: the time
    column swapped for `TIME_COLUMN`. None when the header leaves that in doubt (no
    file, no time column, a name twice or blank, which pandas renames), so the full
    load reports it its own way."""
    try:
        with open(path, newline="", encoding="utf-8-sig") as f:
            header = next(csv.reader(f))
    except (OSError, UnicodeDecodeError, StopIteration, csv.Error):
        return None
    times = [c for c in header if c.lower() in TIME_NAMES]
    if not times or not all(header) or len(set(header)) != len(header):
        return None
    header.remove(times[0])
    return [*header, TIME_COLUMN]


def check_roles(path: Union[str, Path]) -> None:
    """`data.yaml`'s roles against the training record's header, the way `nm_mapping`
    checks them, before a run imports the libraries it trains with. An unassigned
    record or a misnamed column is the first thing a project hits, and on a fresh
    install those imports take a minute; this answers in a second."""
    data_file = load_data_file(path)
    columns = _header_columns(data_file.train[0])
    if columns is not None:
        nm_mapping(data_file, columns)


def unclaimed(nm: dict[str, list[str]], record_columns: list[str]) -> list[str]:
    """The record's columns no role claims, in file order."""
    claimed = {c for role in ROLES for c in nm.get(role, [])} | {TIME_COLUMN}
    return [c for c in record_columns if c not in claimed]
