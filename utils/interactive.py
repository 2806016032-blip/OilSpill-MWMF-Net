"""Write a self-contained, read-only sample analysis report."""

import re

import plotly.graph_objects as go
from plotly.io import to_html

from .utils import atomic_output
from .visualization import measurement_arrays


HOVER = (
    "<b>%{customdata[0]}</b><br>"
    "Reference: %{x:.4f} mg/L<br>"
    "Measured: %{y:.4f} mg/L<br>"
    "Residual: %{customdata[1]:+.4f} mg/L<br>"
    "Absolute error: %{customdata[2]:.4f} mg/L<br>"
    "Lower bound: %{customdata[3]:.4f} mg/L<br>"
    "Upper bound: %{customdata[4]:.4f} mg/L<extra></extra>"
)

HEADER = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>OilSpill-MWMF Net | Sample analysis</title>
<style>
body { margin:0; background:#f4f7fa; color:#163652; font:16px/1.5 Arial,sans-serif }
main { max-width:1160px; margin:auto; padding:24px 3vw }
h1 { font-size:1.8rem; margin:0 }
h2 { font-size:1.2rem; margin:0 0 10px }
section { margin:24px 0; background:white; border:1px solid #dbe4ed; padding:16px }
p { color:#465f74; margin:6px 0 }
</style></head>
<body><main><h1>OilSpill-MWMF Net</h1>
<p>Interactive sample analysis · Concentrations and errors in mg/L</p>
<p>Hover over a point for its measurements. Use the toolbar to zoom, pan or select
samples. Double-click to reset the view.</p>
"""


def _figure(ref, mid, details, *, intervals):
    fig = go.Figure()
    if intervals:
        marker = dict(color="green", size=8)
        error = dict(
            type="data", symmetric=False, visible=True,
            array=[d[4] - y for d, y in zip(details, mid)],
            arrayminus=[y - d[3] for d, y in zip(details, mid)],
            color="rgba(31,119,180,0.5)", thickness=1, width=3,
        )
    else:
        error = None
        marker = dict(
            size=10, line=dict(width=1, color="DarkSlateGrey"),
            color=[d[2] for d in details], colorscale="RdYlBu_r", cmin=0,
            cmax=max(d[2] for d in details) or 1, showscale=True,
            colorbar=dict(title="Absolute error<br>(mg/L)", thickness=16),
        )
    lo, hi = min(min(ref), min(mid)), max(max(ref), max(mid))
    if lo == hi:
        pad = max(hi, 1) * 0.05
        lo, hi = lo - pad, hi + pad
    fig.add_trace(go.Scatter(
        x=[lo, hi], y=[lo, hi], mode="lines", name="Ideal fit",
        line=dict(color="red" if intervals else "gray", dash="dash"),
        hoverinfo="skip",
    ))
    fig.add_trace(go.Scatter(
        x=ref, y=mid, customdata=details, mode="markers", marker=marker,
        name="95% prediction interval" if intervals else "Measurements",
        error_y=error, hovertemplate=HOVER,
    ))
    fig.update_layout(
        template="plotly", hovermode="closest", dragmode="zoom", height=570,
        margin=dict(l=70, r=30, b=75, t=60),
        xaxis_title="Reference Concentration (mg/L)",
        yaxis_title="Measured Concentration (mg/L)",
        legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom"),
    )
    return fig


def write_interactive_report(rows, html_path):
    """Include only anonymous IDs and numeric fields. Never embed source records."""
    rows = list(rows)
    ref, mid, low, high = (column.tolist() for column in measurement_arrays(rows))
    details = []
    for i, row in enumerate(rows):
        sample = str(row.get("sample_id", ""))
        if not re.fullmatch(r"sample_[0-9]{6,}", sample):
            sample = f"sample_{i + 1:06d}"
        residual = mid[i] - ref[i]
        details.append([sample, residual, abs(residual), low[i], high[i]])

    with atomic_output(html_path) as stream:
        stream.write(HEADER)
        for intervals, title in (
            (False, "Measured vs. Reference Concentration"),
            (True, "Sample-Specific 95% Prediction Intervals"),
        ):
            fig = _figure(ref, mid, details, intervals=intervals)
            stream.write(f"<section><h2>{title}</h2>")
            stream.write(to_html(
                fig, full_html=False, include_plotlyjs=not intervals, include_mathjax=False,
                config={"responsive": True, "displaylogo": False, "displayModeBar": True,
                        "editable": False},
            ))
            stream.write("</section>")
        stream.write("</main></body></html>")
