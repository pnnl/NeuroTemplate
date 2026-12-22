"""Standalone Plotly reports with one or two selectors."""
import json
from html import escape

from plotly.offline import get_plotlyjs
from plotly.utils import PlotlyJSONEncoder


STYLE = """<!doctype html><meta charset="utf-8"><style>
body{font:15px system-ui;color:#193342;max-width:1150px;margin:2em auto;padding:0 2em}
h1{font-size:26px} h2{font-size:18px} summary,select{cursor:pointer;font:inherit;padding:.6em}
select{max-width:100%;margin:.4em}
table{border-collapse:collapse;font-variant-numeric:tabular-nums;margin-bottom:1em}
th,td{text-align:right;padding:.45em 1em;border-bottom:1px solid #dae4eb}
th:first-child,td:first-child{text-align:left} th{background:#eef5f7}
a{color:#006e77} details{margin:.4em 0;border:1px solid #dae4eb}
</style>"""


def plot_html(title, groups, layout, first, second="", intro=""):
    """Each group maps a second selector label to the traces for that view."""
    options = "".join(f'<option value="{i}">{escape(label)}</option>'
                      for i, label in enumerate(groups))
    views = [list(group.items()) for group in groups.values()]
    spec = json.dumps([views, layout], cls=PlotlyJSONEncoder).replace("<", r"\u003c")
    return STYLE + f"""<h1>{title}</h1>{intro}
<label>{first} <select id="choice">{options}</select></label>
<label {'' if second else 'hidden'}>{second} <select id="detail"></select></label>
<div id="chart"></div>
<script>{get_plotlyjs()}</script><script>
const [views, layout] = {spec};
const choice = document.getElementById('choice'), detail = document.getElementById('detail');
function draw() {{
  const traces = views[choice.value][detail.selectedIndex][1];
  Plotly.react('chart', traces, layout, {{responsive:true, scrollZoom:true}});
}}
function selectGroup() {{
  const previous = detail.value;
  detail.replaceChildren();
  for (const [label] of views[choice.value]) detail.add(new Option(label, label));
  detail.value = previous;
  if (detail.selectedIndex < 0) detail.selectedIndex = 0;
  draw();
}}
choice.onchange = selectGroup;
detail.onchange = draw;
selectGroup();
</script>"""


def response_html(response, outputs, rate, *, preview=False):
    """Model responses store delays together. Policy probes store one result per preview offset."""
    if preview:
        title, first, second = "Controller response to references", "Reference", "Command"
        axis = "Reference preview (minutes)"
        inputs = response["0"]
        times = [int(offset) * 60 / rate for offset in response]
    else:
        title, first, second = "Model response to commands", "Command", "Output"
        axis = "Delay after command (minutes)"
        inputs = response["response"]
        times = [step * 60 / rate for step in range(1, response["steps"] + 1)]

    groups = {}
    for name in inputs:
        groups[name] = {}
        for output in outputs:
            traces = []
            for side, dash in [("up", "solid"), ("down", "dash")]:
                if preview:
                    values = [step[name][side]["by_delay"].get(output, [None])[0]
                              for step in response.values()]
                else:
                    values = inputs[name][side]["by_delay"].get(output, [None] * len(times))
                traces.append(dict(x=times, y=values, mode="lines+markers",
                                   name=side.capitalize(), line=dict(dash=dash)))
            groups[name][output] = traces
    layout = dict(height=500, hovermode="x unified", xaxis=dict(title=axis),
                  yaxis=dict(title=f"{second} change per {first.lower()} unit", rangemode="tozero"))
    return plot_html(title, groups, layout, first, second,
                     intro="<p>Up and down show mean slopes for increases and decreases. "
                           "Gaps indicate no supported probes.</p>")
