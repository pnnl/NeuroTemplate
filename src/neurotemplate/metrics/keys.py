"""Allocate complete tracking keys before inserting any channel values."""
from collections import Counter

from neurotemplate.common.data_utils import parse_column_unit
from neurotemplate.metrics.rollout import metric_key


class MetricLog:
    def __init__(self):
        self.rows = []

    def add(self, prefix, label, role, suffix, value, units, *, scenario=None):
        raw = label if scenario is None else f"{scenario} | {label}"
        key = prefix + (metric_key(raw) or "unnamed") + suffix
        if units.startswith("physical"):
            units = units.replace("physical", parse_column_unit(label) or "physical (unspecified)")
        info = dict(label=label, role=role, units=units, scenario=scenario,
                    statistic=prefix + suffix)
        self.rows.append((key, info, value))

    def allocate(self, totals, mapping):
        values = totals.copy()
        counts = Counter(key for key, _, _ in self.rows)
        reserved = set(counts) | set(totals)
        for key, info, value in sorted(self.rows, key=lambda row: (row[0], str(row[1]))):
            if counts[key] > 1 or key in totals:
                base = key
                i = 1
                while f"{base}__{i}" in reserved:
                    i += 1
                key = f"{base}__{i}"
                reserved.add(key)
            mapping[key] = info
            if value is not None:
                values[key] = value
        return values
