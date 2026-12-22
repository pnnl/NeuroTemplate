"""Physical-unit comparison statistics for matched targets."""
import numpy as np
import pandas as pd


def rmse(error):
    return np.sqrt(np.mean(np.square(np.asarray(error, dtype=float))))


def trend(error, hours):
    """Signed slope, in output units per hour."""
    if len(hours) < 2:
        return None
    x = np.asarray(hours, dtype=float)
    x = x - x.mean()
    y = np.asarray(error, dtype=float)
    return float(x @ (y - y.mean()) / (x @ x))


def statistics(rows, rate):
    """Keep failed forecasts visible. Never give an incomplete run a ranking."""
    summary, windows, leads = [], [], []
    for (output, run), frame in rows.groupby(["output", "run"], sort=False):
        error = (frame.prediction - frame.measured).replace([np.inf, -np.inf], np.nan)
        baseline = frame.persistence - frame.measured
        window_scores = {}
        for i, w in frame.groupby("window"):
            e = error.loc[w.index]
            score = rmse(e)
            window_scores[i] = score
            hours = (w.target - w.origin).dt.total_seconds() / 3600
            windows.append(dict(output=output, run=run, window=i, origin=w.origin.iloc[0],
                                count=len(e), rmse=score, mae=np.mean(np.abs(e.to_numpy())),
                                endpoint=e.iloc[-1],
                                trend_per_hour=trend(e, hours), nonfinite=int(e.isna().sum()),
                                persistence_rmse=rmse(baseline.loc[w.index])))
        for lead, group in frame.groupby("lead"):
            e = error.loc[group.index]
            ref = baseline.loc[group.index].to_numpy()
            leads.append(dict(output=output, run=run, lead=lead, count=len(e), rmse=rmse(e),
                              mae=np.mean(np.abs(e.to_numpy())), bias=np.mean(e.to_numpy()),
                              nonfinite=int(e.isna().sum()), persistence_rmse=rmse(ref),
                              persistence_mae=np.mean(np.abs(ref)), persistence_bias=np.mean(ref)))
        failed = int(error.isna().sum())
        first = error[frame.lead <= rate]
        last = error[frame.lead == frame.lead.max()]
        score, ref = rmse(error), rmse(baseline)
        worst = max(window_scores, key=lambda i: (not np.isfinite(window_scores[i]), window_scores[i]))
        summary.append(dict(output=output, run=run, count=len(error), nonfinite=failed,
                            rmse=score, mae=np.mean(np.abs(error.to_numpy())),
                            bias=np.mean(error.to_numpy()), final_rmse=rmse(last),
                            first_hour_rmse=rmse(first) if len(first) and frame.lead.max() >= rate else None,
                            p95=np.percentile(error.abs(), 95), peak=error.abs().max(),
                            worst_window=worst, skill=1 - score / ref if ref else None))
    return pd.DataFrame(summary), pd.DataFrame(windows), pd.DataFrame(leads)
