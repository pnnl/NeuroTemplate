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


def write_plots(path, title, groups, layout, first, second="", intro=""):
    """Each group maps a second selector label to the traces for that view."""
    options = "".join(f'<option value="{i}">{escape(label)}</option>'
                      for i, label in enumerate(groups))
    views = [list(group.items()) for group in groups.values()]
    spec = json.dumps([views, layout], cls=PlotlyJSONEncoder).replace("<", r"\u003c")
    path.write_text(STYLE + f"""<h1>{title}</h1>{intro}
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
</script>""", encoding="utf-8")
