"""Bounds shared by command policies and physical gradient sampling."""

from graphlib import CycleError, TopologicalSorter
from typing import Optional


def validate_bounds(bounds: dict, label: str) -> None:
    def side_ok(side) -> bool:
        if isinstance(side, list):
            return (len(side) == 2 and isinstance(side[0], str)
                    and isinstance(side[1], (int, float)) and not isinstance(side[1], bool))
        return isinstance(side, (int, float, str)) and not isinstance(side, bool)

    for column, pair in bounds.items():
        if not (isinstance(pair, list) and len(pair) == 2 and all(map(side_ok, pair))):
            raise ValueError(
                f"{label}[{column!r}] must be a pair [low, high], each a "
                "number in the column's units, a column name, or "
                f"[column, offset] in the column's units, got {pair!r}.")


def bound_side(side) -> tuple[Optional[str], float]:
    """`(column or None, offset)` for one side of a `bounds` pair: a
    number is `(None, value)`, a name `(name, 0)`, `[name, offset]` itself."""
    if isinstance(side, list):
        return side[0], float(side[1])
    if isinstance(side, str):
        return side, 0.0
    return None, float(side)


def bound_order(moving: dict[str, list], columns: list[str], label="control_bounds") -> list[str]:
    """The moving columns, each after the bounded commands its sides name; a cycle is
    refused."""
    after = {column: {name for name, _ in map(bound_side, pair)
                      if name in columns and name in moving}
             for column, pair in moving.items()}
    try:
        return list(TopologicalSorter(after).static_order())
    except CycleError as e:
        raise ValueError(f"{label}: the bounds read each other in a cycle "
                         f"({' -> '.join(e.args[1])}); one of them has to be fixed "
                         "or read from data.") from None
