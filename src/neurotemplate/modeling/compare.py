"""Re-evaluate saved dynamics on identical origins, leads and outputs."""
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from neurotemplate.common.config import time_steps
from neurotemplate.common.data_utils import check_complete, get_sw_dict_multi, load_split
from neurotemplate.modeling.dynamics import describe_dynamics
from neurotemplate.modeling.evaluation import digest, saved_records
from neurotemplate.modeling.load import load_trained_dynamics, resolve_artifacts_dir


def common_windows(length, history, horizon, stride, coverage, requested=None):
    """Choose complete windows inside every run's forecast support."""
    valid = np.arange(length) >= history
    for starts, steps in coverage:
        predicted = np.zeros(length, dtype=bool)
        for start in starts:
            predicted[start:start + steps] = True
        valid &= predicted
    if requested is not None:
        for i in requested:
            if i < history or i + horizon > length or not valid[i:i + horizon].all():
                raise ValueError(f"Cannot honor manifest window starting at row {i}.")
        return list(requested), int(valid.sum())
    starts = []
    i = history
    while i + horizon <= length:
        if valid[i:i + horizon].all():
            starts.append(i)
            i += stride
        else:
            i += 1
    return starts, int(valid.sum())


def comparison_data(ids, test):
    if test:
        return [(digest(Path(p)), p, p, []) for p in sorted(test)]
    saved = [saved_records(resolve_artifacts_dir(None, run)) for run in ids]
    if any(files.keys() != saved[0].keys() for files in saved):
        raise ValueError("Runs were tested on different datasets. Provide --test CSV to "
                         "evaluate every model on a common test set.")
    records = []
    for key in sorted(saved[0]):
        path, info, _ = saved[0][key]
        coverage = [(files[key][1]["first_targets"], files[key][2]) for files in saved]
        records.append((key, path, info["source"], coverage))
    return records


@torch.no_grad()
def forecast(model, cfg, mapping, windows, horizon, repeat=3):
    """Every window ends with the same targets. Give each model its own history."""
    h = cfg.history_steps
    data = get_sw_dict_multi([df.iloc[-h - horizon:] for df in windows], cfg,
                             mapping, h + horizon, 1)
    data.pop("source_idx")
    model.eval()
    times = []
    for _ in range(repeat):
        start = perf_counter()
        out = model(dict(data))
        times.append(perf_counter() - start)
    pred = out["yn"][:, h:-1].cpu().numpy()
    return pred, median(times) * 1000 / len(windows)


def manifest_starts(schedule, records, frames, outputs, steps, rate):
    """Resolve saved origins by file digest and timestamp, independent of file order."""
    if (schedule["outputs"] != outputs or schedule["horizon"] != steps or
            schedule["steps_per_hour"] != rate):
        raise ValueError("Manifest outputs, horizon or cadence do not match.")
    files = {f["id"]: f["sha256"] for f in schedule["files"]}
    if sorted(files.values()) != sorted(r[0] for r in records):
        raise ValueError("Manifest test data changed.")
    requested = {sha: {} for sha in files.values()}
    indices = {r[0]: frame.index for r, frame in zip(records, frames)}
    for w in schedule["windows"]:
        sha = files[w["file"]]
        index = indices[sha]
        start = index.get_loc(pd.Timestamp(w["first_target"]))
        if not start or str(index[start - 1]) != w["origin"] or start in requested[sha]:
            raise ValueError("Invalid or repeated manifest origin.")
        mask = w.get("event_mask")
        if mask is not None and (len(mask) != steps or not all(type(x) is bool for x in mask)):
            raise ValueError("An event mask needs one boolean per lead.")
        requested[sha][start] = mask
    return requested


def compare_runs(ids, test=None, horizon=None, schedule=None):
    if len(set(ids)) != len(ids) or len(ids) < 2:
        raise ValueError("Provide at least two distinct model run IDs.")
    records = comparison_data(ids, test)
    models = [load_trained_dynamics(run, device="cpu") for run in ids]
    configs = [cfg for _, cfg, _, _ in models]
    rate = configs[0].steps_per_hour
    if any(cfg.steps_per_hour != rate for cfg in configs):
        raise ValueError("Runs require different sampling intervals.")
    outputs = sorted(set.intersection(*(set(nm["Y"]) for _, _, nm, _ in models)))
    if not outputs:
        raise ValueError("Runs have no common output channels.")
    steps = (time_steps(horizon, rate, "--horizon") if horizon is not None else
             min(cfg.test_horizon_steps for cfg in configs))
    if schedule is not None and horizon is None:
        steps = schedule["horizon"]
    if not isinstance(steps, int) or steps < 1:
        raise ValueError("--horizon must contain at least one step.")
    history = max(cfg.history_steps for cfg in configs)
    stride = min(steps, min(cfg.test_stride_steps for cfg in configs))
    frames, _ = load_split([p for _, p, _, _ in records], "--test", rate,
                           timestep_tolerance_seconds=min(c.timestep_tolerance_seconds for c in configs))
    for _, _, nm, _ in models:
        check_complete(frames, nm["Y"] + nm["U"] + nm["D"], "--test")

    requested = {}
    if schedule is not None:
        try:
            requested = manifest_starts(schedule, records, frames, outputs, steps, rate)
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Cannot honor manifest field or target {exc}") from exc

    manifest = dict(runs=ids, outputs=outputs, horizon=steps, steps_per_hour=rate,
                    information="Recorded U and realized D, including any measured future heat. "
                                "Diagnostic replay. Last observed Y at origin.",
                    files=[], windows=[])
    windows = []
    for i, (df, (sha, _, source, coverage)) in enumerate(zip(frames, records)):
        starts, eligible = common_windows(len(df), history, steps, stride, coverage,
                                          requested.get(sha))
        manifest["files"].append(dict(id=i, source=source, sha256=sha, rows=len(df),
                                      history=history, outside_common_support=max(0, len(df)-history-eligible),
                                      eligible=eligible, complete_windows=len(starts)))
        for s in starts:
            windows.append(df.iloc[s-history:s+steps])
            manifest["windows"].append(dict(file=i, origin=str(df.index[s-1]),
                                             first_target=str(df.index[s]),
                                             event_mask=requested.get(sha, {}).get(s)))
    if not windows:
        raise ValueError("No complete common forecast windows. Supply --test or a shorter --horizon.")

    rows, profiles, continuous = [], [], []
    for run, (model, cfg, nm, _) in zip(ids, models):
        pred, ms = forecast(model, cfg, nm, windows, steps)
        arch = describe_dynamics(model, cfg)
        profiles.append(dict(run=run, architecture=arch["factory"], history=cfg.deepest_lag + 1,
                             spinup=cfg.spinup_steps, initialization=cfg.history_steps,
                             parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                             evaluation_ms=ms,
                             inputs={key: nm[key] for key in ("Y", "U", "D")}))
        # A second evaluation never restarts within a file. Keep its errors
        # separate from complete, paired forecast windows.
        for file_id, df in enumerate(frames):
            if len(df) <= history:
                continue
            trajectory, _ = forecast(model, cfg, nm, [df], len(df) - history, repeat=1)
            for output in outputs:
                values = trajectory[0, :, nm["Y"].index(output)]
                continuous.append(pd.DataFrame(dict(
                    run=run, output=output, file=file_id, target=df.index[history:],
                    measured=df[output].values[history:], prediction=values)))
        for i, window in enumerate(windows):
            for output in outputs:
                rows.append(pd.DataFrame(dict(
                    run=run, window=i, file=manifest["windows"][i]["file"], output=output,
                    origin=window.index[-steps-1], target=window.index[-steps:],
                    event=manifest["windows"][i]["event_mask"],
                    lead=np.arange(1, steps + 1), measured=window[output].values[-steps:],
                    persistence=window[output].iloc[-steps-1],
                    prediction=pred[i, :, nm["Y"].index(output)])))
    return pd.concat(rows, ignore_index=True), profiles, manifest, pd.concat(continuous)
