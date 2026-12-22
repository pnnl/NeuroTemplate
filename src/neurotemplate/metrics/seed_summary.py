"""Cross-seed comparisons for independent model and controller runs."""
from collections import defaultdict
from statistics import median


def aggregate_seeds(runs):
    """Only completed runs contribute. Keep denominators for optional metrics."""
    groups = defaultdict(list)
    for run in runs:
        groups[run["config"], run["plant"]].append(run)

    summaries = []
    for (config, plant), group in groups.items():
        if len(group) < 2:
            continue
        complete = [r for r in group if r["status"] == "complete"]
        values = defaultdict(list)
        units = {}
        passed = defaultdict(int)
        for run in complete:
            for name, value in run["metrics"].items():
                if value is not None:
                    values[name].append(value)
                    units[name] = run["units"].get(name)
                    if name in run.get("physics_passed", {}):
                        passed[name] += int(run["physics_passed"][name])

        metrics = {}
        for name, samples in values.items():
            stats = dict(count=len(samples), min=min(samples), median=median(samples),
                         max=max(samples), unit=units[name])
            if name in passed:
                stats["passed"] = passed[name]
            metrics[name] = stats
        summaries.append(dict(config=config, plant=plant, seeds=[r["seed"] for r in group],
                              completed=len(complete), total=len(group), metrics=metrics,
                              status="complete" if len(complete) == len(group) else "incomplete"))
    return summaries


def render_summary(summaries):
    lines = ["# Multi-seed evaluation", "",
             "Statistics use completed runs with a finite value for each metric.", ""]
    for group in summaries:
        lines += [f"## {group['config']}", "",
                  f"{group['completed']}/{group['total']} runs complete. "
                  f"Requested seeds {', '.join(map(str, group['seeds']))}.", ""]
        if group["plant"]:
            lines += [f"Plant `{group['plant']}`", ""]
        if not group["metrics"]:
            continue
        lines += ["| Metric | Unit | Count | Min | Median | Max | Physics passes |",
                  "|---|---|---:|---:|---:|---:|---:|"]
        for name, m in group["metrics"].items():
            label = name.replace("|", r"\|")
            passed = f"{m['passed']}/{m['count']}" if "passed" in m else ""
            lines.append(f"| {label} | {m['unit'] or '—'} | {m['count']} | {m['min']:.6g} "
                         f"| {m['median']:.6g} | {m['max']:.6g} | {passed} |")
        lines.append("")
    return "\n".join(lines)
