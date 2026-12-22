"""Re-evaluate saved dynamics on identical origins, leads and outputs."""
from statistics import median
from time import perf_counter

import numpy as np
import pandas as pd
import torch

from neurotemplate.common.config import steps_as_time, time_steps
from neurotemplate.common.data_utils import check_complete, get_sw_dict_multi, load_split
from neurotemplate.modeling.dynamics import describe_dynamics
from neurotemplate.modeling.load import load_trained_dynamics


@torch.no_grad()
def forecast(model, cfg, mapping, windows, horizon):
    """Every window ends with the same targets. Give each model its own history."""
    h = cfg.history_steps
    data = get_sw_dict_multi([df.iloc[-h - horizon:] for df in windows], cfg,
                             mapping, h + horizon, 1)
    data.pop("source_idx")
    model.eval()
    times = []
    for _ in range(3):
        start = perf_counter()
        out = model(dict(data))
        times.append(perf_counter() - start)
    pred = out["yn"][:, h:-1].cpu().numpy()
    return pred, median(times) * 1000 / len(windows)


def compare_runs(ids, test, horizon="24h", stride="24h"):
    if len(set(ids)) != len(ids) or len(ids) < 2:
        raise ValueError("Provide at least two distinct model run IDs.")
    paths = list(map(str, test))
    models = [load_trained_dynamics(run, device="cpu") for run in ids]
    configs = [cfg for _, cfg, _, _ in models]
    rate = configs[0].steps_per_hour
    if any(cfg.steps_per_hour != rate for cfg in configs):
        raise ValueError("Runs require different sampling intervals.")
    outputs = sorted(set.intersection(*(set(nm["Y"]) for _, _, nm, _ in models)))
    if not outputs:
        raise ValueError("Runs have no common output channels.")
    steps = time_steps(horizon, rate, "--horizon")
    interval = time_steps(stride, rate, "--stride")
    if steps < 1 or interval < 1:
        raise ValueError("--horizon and --stride must each contain at least one step.")
    history = max(cfg.history_steps for cfg in configs)
    frames, _ = load_split(paths, "--test", rate,
                           timestep_tolerance_seconds=min(c.timestep_tolerance_seconds for c in configs))
    for _, _, nm, _ in models:
        columns = nm["Y"] + nm["U"] + nm["D"]
        for path, df in zip(paths, frames):
            missing = set(columns).difference(df.columns)
            if missing:
                raise ValueError(f"{path} is missing required columns {sorted(missing)}")
        check_complete(frames, columns, "--test")

    windows, files, sources = [], [], []
    for i, df in enumerate(frames):
        starts = range(history, len(df) - steps + 1, interval)
        files.append(dict(id=i, source=paths[i], rows=len(df), complete_windows=len(starts)))
        for start in starts:
            windows.append(df.iloc[start-history:start+steps])
            sources.append(i)
    if not windows:
        raise ValueError("No complete common forecast windows. Supply longer data or a shorter --horizon.")

    rows, profiles = [], []
    for run, (model, cfg, nm, _) in zip(ids, models):
        pred, ms = forecast(model, cfg, nm, windows, steps)
        arch = describe_dynamics(model, cfg)
        profiles.append(dict(run=run, architecture=arch["factory"],
                             history=steps_as_time(cfg.deepest_lag + 1, rate),
                             spinup=steps_as_time(cfg.spinup_steps, rate),
                             initialization=steps_as_time(cfg.history_steps, rate),
                             parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                             evaluation_ms=ms,
                             inputs={key: nm[key] for key in ("Y", "U", "D")}))
        for i, window in enumerate(windows):
            for output in outputs:
                rows.append(pd.DataFrame(dict(
                    run=run, window=i, file=sources[i], output=output,
                    origin=window.index[-steps-1], target=window.index[-steps:],
                    lead=np.arange(1, steps + 1), measured=window[output].values[-steps:],
                    persistence=window[output].iloc[-steps-1],
                    prediction=pred[i, :, nm["Y"].index(output)])))
    settings = dict(steps_per_hour=rate, horizon_steps=steps, stride_steps=interval)
    return pd.concat(rows, ignore_index=True), profiles, files, settings
