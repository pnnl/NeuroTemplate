"""Three offline HTML documents for a comparison run."""
from html import escape

import numpy as np
import pandas as pd
from plotly.colors import qualitative
from plotly.offline import get_plotlyjs
from plotly.subplots import make_subplots

from neurotemplate.metrics.forecast import statistics


STYLE = """<!doctype html><meta charset="utf-8"><style>
body{font:15px system-ui;color:#193342;max-width:1150px;margin:2em auto;padding:0 2em}
h1{font-size:26px} h2{font-size:18px} summary,select{cursor:pointer;font:inherit;padding:.6em}
table{border-collapse:collapse;font-variant-numeric:tabular-nums;margin-bottom:1em}
th,td{text-align:right;padding:.45em 1em;border-bottom:1px solid #dae4eb}
th:first-child,td:first-child{text-align:left} th{background:#eef5f7}
a{color:#006e77} details{margin:.4em 0;border:1px solid #dae4eb}
</style>"""


def _plots(path, title, figures):
    options = "".join(f'<option value="{i}">{escape(label)}</option>'
                      for i, label in enumerate(figures))
    specs = ",".join(fig.to_json().replace("<", r"\u003c") for fig in figures.values())
    path.write_text(STYLE + f"""<h1>{title}</h1>
<select id="choice">{options}</select><div id="chart"></div>
<script>{get_plotlyjs()}</script><script>
const figures = [{specs}], choice = document.getElementById('choice');
function draw() {{
  const fig = figures[choice.value];
  Plotly.react('chart', fig.data, fig.layout, {{responsive:true, scrollZoom:true}});
}}
choice.onchange = draw;
draw();
</script>""", encoding="utf-8")


def _panel(top, bottom, x):
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, vertical_spacing=.06)
    fig.update_layout(height=650, template="plotly_white", hovermode="x unified",
                      legend=dict(orientation="h", y=1.12), margin=dict(t=80))
    fig.update_yaxes(title_text=top, row=1, col=1)
    fig.update_yaxes(title_text=bottom, row=2, col=1)
    fig.update_xaxes(title_text=x, row=2, col=1)
    return fig


def _trajectories(frame, styles):
    fig = _panel("Measured and predicted", "Prediction − measurement", "Target time")
    for run, group in frame.groupby("run", sort=False):
        x, y, obs = [], [], []
        for _, window in group.groupby("window"):
            x.extend([*window.target, None])
            y.extend([*window.prediction, None])
            obs.extend([*window.measured, None])
        if not fig.data:
            fig.add_scatter(x=x, y=obs, name="Measured", line_color="#26323b", row=1, col=1)
        style = styles[run]
        fig.add_scatter(x=x, y=y, **style, row=1, col=1)
        residual = [a - b if a is not None else None for a, b in zip(y, obs)]
        fig.add_scatter(x=x, y=residual, **style, showlegend=False, row=2, col=1)
    return fig


def _errors(frame, rate, styles):
    fig = _panel("RMSE", "Signed error · central 80%", "Forecast hours")
    for run, group in frame.groupby("run", sort=False):
        series = [(group.prediction, styles[run])]
        if not fig.data:
            series.append((group.persistence, dict(name="Persistence", line_color="#667681",
                                                   legendgroup="baseline")))
        for values, style in series:
            error = values - group.measured
            # A missing prediction invalidates the paired score for that lead.
            complete = np.isfinite(error).groupby(group.lead).transform("all")
            error = error.where(complete)
            by_lead = error.groupby(group.lead)
            x = by_lead.mean().index / rate
            fig.add_scatter(x=x, y=np.sqrt((error**2).groupby(group.lead).mean()),
                            **style, row=1, col=1)
            color = style["line_color"].lstrip("#")
            rgb = tuple(int(color[i:i+2], 16) for i in (0, 2, 4))
            for q in (.1, .9):
                fig.add_scatter(x=x, y=by_lead.quantile(q), **style, mode="lines",
                                line_width=0, fill="tonexty" if q == .9 else None,
                                fillcolor=f"rgba({rgb[0]},{rgb[1]},{rgb[2]},0.10)",
                                hoverinfo="skip", showlegend=False, row=2, col=1)
            fig.add_scatter(x=x, y=by_lead.mean(), **style, showlegend=False, row=2, col=1)
    return fig


def write_report(folder, rows, profiles, manifest):
    data = folder / "data"
    rate = manifest["steps_per_hour"]
    summary, windows, leads = statistics(rows, rate)
    for name, table in [("summary", summary), ("windows", windows), ("metrics", leads)]:
        table.to_csv(data / f"{name}.csv", index=False)
    styles = {}
    for i, p in enumerate(profiles):
        run = p["run"]
        styles[run] = dict(name=f"{p['name'] or 'Model'} · {run[:8]}",
                           legendgroup=run, line_color=qualitative.Dark24[i % 24])
    trajectories = {}
    errors = {}
    body = [STYLE, "<h1>Model comparison</h1>",
            f"<p>Files {len(manifest['files'])} · Paired windows {windows.window.nunique()} · "
            f"{manifest['horizon']/rate:g} h horizon · {60/rate:g} min per step</p>",
            f"<p>{escape(manifest['information'])}</p>",
            '<a href="trajectories.html">Trajectories</a> · '
            '<a href="forecast_errors.html">Forecast errors</a><h2>Accuracy by output</h2>']
    labels = {run: style["name"] for run, style in styles.items()}
    for i, (output, frame) in enumerate(rows.groupby("output")):
        errors[output] = _errors(frame, rate, styles)
        for file, group in frame.groupby("file"):
            trajectories[f"{output} · file {file} · {manifest['files'][file]['source']}"] = _trajectories(group, styles)
        scores = summary[summary.output == output].set_index("run").rename(index=labels).rename_axis(None)
        table = scores[["rmse", "first_hour_rmse", "final_rmse", "bias", "p95", "skill", "nonfinite"]]
        table.columns = ["RMSE", "First hour", "Final lead", "Bias", "P95 |error|", "Skill", "Failed samples"]
        body.append(f"<details {'open' if i == 0 else ''}><summary>{escape(output)}</summary>"
                    + table.to_html(border=0, na_rep="—", float_format="{:.4g}".format) + "</details>")
    body.append("<h2>Model profile</h2><p>History, spinup and initialization in rows. "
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
                + pd.DataFrame(manifest["files"]).drop(columns="sha256").to_html(index=False, border=0))
    for p in profiles:
        body.append(f'<p><a href="/#/experiments/{p["experiment"]}/runs/{p["run"]}">'
                    f'{escape(labels[p["run"]])}</a> · {p["run"]}</p>')
    body.append("</details>")
    (folder / "summary.html").write_text("".join(body), encoding="utf-8")
    _plots(folder / "trajectories.html", "Trajectories · gaps separate forecasts", trajectories)
    _plots(folder / "forecast_errors.html", "Forecast errors by lead", errors)
