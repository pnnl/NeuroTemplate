"""Three offline HTML documents for a comparison run."""
from html import escape

import pandas as pd
from plotly.colors import qualitative

from neurotemplate.metrics.forecast import statistics
from neurotemplate.metrics.interactive import STYLE, plot_html


ERROR_GUIDE = """<p><b>Bias</b> shows whether the model systematically overpredicts (+)
or underpredicts (−). <b>MAE</b> shows the average size of its errors, regardless of
direction. <b>RMSE</b> gives greater weight to large errors.</p>
<ul>
<li><b>Absolute bias ≈ MAE ≈ RMSE</b> – Errors are consistent in magnitude and direction.</li>
<li><b>Absolute bias ≪ MAE</b> – Positive and negative errors are cancelling.</li>
<li><b>RMSE ≫ MAE</b> – Error magnitudes vary considerably, and a few large misses may dominate the score.</li>
</ul>"""


def _trajectories(frame, styles):
    traces = []
    for run, group in frame.groupby("run", sort=False):
        x = group.target.tolist()
        if not traces:
            traces.append(dict(x=x, y=group.measured, name="Measured", line=dict(color="#26323b")))
        style = dict(name=styles[run]["name"], legendgroup=run, line=dict(color=styles[run]["color"]))
        traces.append(dict(x=x, y=group.prediction, **style))
        traces.append(dict(x=x, y=group.prediction - group.measured, **style,
                           yaxis="y2", showlegend=False))
    return traces


def _errors(frame, rate, styles):
    traces = []
    for run, group in frame.groupby("run", sort=False):
        series = [("", styles[run])]
        if not traces:
            series.append(("persistence_", dict(name="Persistence", color="#667681")))
        for prefix, style in series:
            for key, label, dash in [("rmse", "RMSE", "solid"), ("mae", "MAE", "dash"),
                                     ("bias", "Bias", "dot")]:
                traces.append(dict(x=group.lead / rate, y=group[prefix + key],
                                   name=f"{style['name']} · {label}",
                                   line=dict(color=style["color"], dash=dash)))
    return traces


def write_report(folder, rows, profiles, files, settings):
    data = folder / "data"
    rate = settings["steps_per_hour"]
    summary, windows, leads = statistics(rows, rate)
    for name, table in [("summary", summary), ("windows", windows), ("metrics", leads)]:
        table.to_csv(data / f"{name}.csv", index=False)
    styles = {}
    for i, p in enumerate(profiles):
        run = p["run"]
        styles[run] = dict(name=f"{p['name'] or 'Model'} · {run[:8]}",
                           color=qualitative.Dark24[i % 24])
    trajectories = {}
    errors = {}
    body = [STYLE, "<h1>Model comparison</h1>",
            f"<p>Files {len(files)} · Paired windows {windows.window.nunique()} · "
            f"{settings['horizon_steps']/rate:g} h horizon · "
            f"{settings['stride_steps']/rate:g} h stride · {60/rate:g} min per step</p>",
            "<p>Each forecast starts with the last observed output and uses recorded commands "
            "and disturbances, including any measured future heat.</p>",
            '<a href="trajectories.html">Trajectories</a> · '
            '<a href="forecast_errors.html">Forecast errors</a><h2>Accuracy by output</h2>']
    labels = {run: style["name"] for run, style in styles.items()}
    for i, (output, frame) in enumerate(rows.groupby("output")):
        errors[output] = {"": _errors(leads[leads.output == output], rate, styles)}
        for file, group in frame.groupby("file"):
            label = f"{output} · file {file} · {files[file]['source']}"
            trajectories[label] = {str(origin): _trajectories(window, styles)
                                   for origin, window in group.groupby("origin")}
        scores = summary[summary.output == output].set_index("run").rename(index=labels).rename_axis(None)
        table = scores[["rmse", "mae", "first_hour_rmse", "final_rmse", "bias", "p95", "skill", "nonfinite"]]
        table.columns = ["RMSE", "MAE", "First hour RMSE", "Final RMSE", "Bias",
                         "P95 |error|", "Skill", "Failed samples"]
        body.append(f"<details {'open' if i == 0 else ''}><summary>{escape(output)}</summary>"
                    + table.to_html(border=0, na_rep="—", float_format="{:.4g}".format) + "</details>")
    body.append("<h2>Model profile</h2><p>Initialization is the longer of history and spinup. "
                "Evaluation time is the median CPU batch time per window over three passes.</p>")
    profile = pd.DataFrame(profiles).set_index("run").rename(index=labels)
    profile["channels"] = profile.inputs.map(lambda m: sum(map(len, m.values())))
    profile = profile[["architecture", "history", "spinup", "initialization", "channels",
                       "parameters", "training_s", "evaluation_ms"]]
    profile.columns = ["Architecture", "History", "Spinup", "Initialization", "Channels",
                       "Parameters", "Training (s)", "Evaluation (ms)"]
    body.append(profile.rename_axis(None).to_html(border=0, na_rep="—", float_format="{:.3g}".format))
    inputs = {labels[p["run"]]: {c: role for role, cols in p["inputs"].items() for c in cols}
              for p in profiles}
    body.append("<details><summary>Input roles · Y history, U commands, D disturbances</summary>"
                + pd.DataFrame(inputs).fillna("—").to_html(border=0) + "</details>")
    body.append("<details><summary>Coverage and source runs</summary>"
                + pd.DataFrame(files).to_html(index=False, border=0))
    for p in profiles:
        body.append(f'<p><a href="/#/experiments/{p["experiment"]}/runs/{p["run"]}">'
                    f'{escape(labels[p["run"]])}</a> · {p["run"]}</p>')
    body.append("</details>")
    (folder / "summary.html").write_text("".join(body), encoding="utf-8")
    trajectory_layout = dict(
        height=650, hovermode="x unified", xaxis=dict(title="Target time", anchor="y2"),
        yaxis=dict(title="Measured and predicted", domain=[.52, 1]),
        yaxis2=dict(title="Prediction − measurement", domain=[0, .44]))
    html = plot_html("Trajectories", trajectories, trajectory_layout, "Output and file", "Forecast origin")
    (folder / "trajectories.html").write_text(html, encoding="utf-8")
    error_layout = dict(height=550, hovermode="x unified", xaxis=dict(title="Forecast hours"),
                        yaxis=dict(title="Error", rangemode="tozero", zeroline=True,
                                   zerolinecolor="#26323b", zerolinewidth=2))
    html = plot_html("Forecast errors by lead", errors, error_layout, "Output", intro=ERROR_GUIDE)
    (folder / "forecast_errors.html").write_text(html, encoding="utf-8")
