"""Self-contained Cyanotype HTML comparison diff for detection evaluations."""

from __future__ import annotations

import base64
import html
import io
import json
import math
import os
from pathlib import Path
from typing import Any, NamedTuple

from ._style import fmt_metric
from .hotcoco import COCOeval, __version__, _compare_html_extras, _crop_statuses, compare

_VALID_THEMES = ("auto", "light", "dark")
_REQUIRED_COMPARISON_KEYS = ("metric_keys", "metrics_a", "metrics_b", "deltas", "per_category", "num_images")
_CROP_MAX_WIDTH = 480
_CROP_JPEG_QUALITY = 78
_DELTA_EPS = 1e-12
_PR_PAD_L = 42
_PR_PLOT_W = 380


class _CropCandidate(NamedTuple):
    df1: float
    dap: float
    derr: int
    img_id: int
    sa: dict[str, Any]
    sb: dict[str, Any]


def _esc(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _json_for_script(value: Any) -> str:
    """Serialize JSON safely for embedding inside a ``<script>`` tag."""
    return (
        json.dumps(value, separators=(",", ":")).replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    )


def _hex_rgba(hex_color: str, alpha: float) -> str:
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"rgba({r},{g},{b},{alpha})"


def _token_vars(chrome: dict[str, str], series: list[str], eval_c: dict[str, str], *, dark: bool) -> str:
    accent = series[0]
    caveat = series[4]
    down = series[1]
    up = series[8]
    baseline = series[9]
    grid_alpha = 0.45 if dark else 0.55
    accent_alpha = 0.14 if dark else 0.09
    caveat_alpha = 0.12 if dark else 0.09
    caveat_border_alpha = 0.40 if dark else 0.35
    up_alpha = 0.16 if dark else 0.12
    down_alpha = 0.16 if dark else 0.11
    return "\n".join(
        [
            f"  --bg-base: {chrome['background']};",
            f"  --bg-surface: {chrome['plot_bg']};",
            f"  --border-subtle: {chrome['grid']};",
            f"  --border-default: {chrome['spine']};",
            f"  --grid-line: {_hex_rgba(chrome['spine'], grid_alpha)};",
            f"  --text-primary: {chrome['text']};",
            f"  --text-secondary: {chrome['label']};",
            f"  --text-tertiary: {chrome['tick']};",
            f"  --accent: {accent};",
            f"  --accent-bg: {_hex_rgba(accent, accent_alpha)};",
            f"  --baseline: {baseline};",
            f"  --up: {up};",
            f"  --up-bg: {_hex_rgba(up, up_alpha)};",
            f"  --down: {down};",
            f"  --down-bg: {_hex_rgba(down, down_alpha)};",
            f"  --caveat: {caveat};",
            f"  --caveat-bg: {_hex_rgba(caveat, caveat_alpha)};",
            f"  --caveat-border: {_hex_rgba(caveat, caveat_border_alpha)};",
            f"  --tp: {eval_c['tp']};",
            f"  --fp: {eval_c['fp']};",
            f"  --fn: {eval_c['fn']};",
        ]
    )


def _build_css() -> str:
    # Lazy import keeps `import hotcoco` free of `hotcoco.plot` and `numpy`.
    from .plot.theme import CHROME, CHROME_DARK, EVAL_COLORS, EVAL_COLORS_DARK, SERIES_COLORS, SERIES_COLORS_DARK

    light_vars = _token_vars(CHROME, SERIES_COLORS, EVAL_COLORS, dark=False)
    dark_vars = _token_vars(CHROME_DARK, SERIES_COLORS_DARK, EVAL_COLORS_DARK, dark=True)
    return f""":root {{
{light_vars}
  --font-sans: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif;
  --font-mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
  --radius-sm: 2px;
  --radius-md: 3px;
}}
[data-theme="dark"] {{
{dark_vars}
}}
@media (prefers-color-scheme: dark) {{
  [data-theme="auto"] {{
{dark_vars}
  }}
}}
*, *::before, *::after {{ box-sizing: border-box; }}
body {{
  margin: 0;
  font-family: var(--font-sans);
  font-size: 13px;
  line-height: 1.45;
  color: var(--text-primary);
  background-color: var(--bg-base);
  background-image:
    linear-gradient(to right, var(--grid-line) 1px, transparent 1px),
    linear-gradient(to bottom, var(--grid-line) 1px, transparent 1px);
  background-size: 24px 24px;
  -webkit-font-smoothing: antialiased;
}}
.wrap {{
  max-width: 1180px;
  margin: 0 auto;
  padding: 20px 24px 48px;
}}
.topbar {{
  display: flex;
  flex-wrap: wrap;
  align-items: flex-start;
  justify-content: space-between;
  gap: 12px;
  padding: 16px 20px;
  background: var(--bg-surface);
  border: 1px solid var(--border-default);
  border-radius: var(--radius-md);
  margin-bottom: 14px;
}}
.eyebrow {{
  font-family: var(--font-mono);
  font-size: 11px;
  letter-spacing: 0.06em;
  text-transform: uppercase;
  color: var(--text-tertiary);
  margin-bottom: 4px;
}}
h1 {{
  margin: 0;
  font-size: 20px;
  font-weight: 600;
  letter-spacing: -0.015em;
  color: var(--text-primary);
}}
h1 .vs {{ color: var(--text-tertiary); font-weight: 400; margin: 0 6px; }}
h1 .model-b {{ color: var(--accent); }}
.pills {{
  display: flex;
  flex-wrap: wrap;
  gap: 6px;
  margin-top: 8px;
}}
.pill {{
  font-family: var(--font-mono);
  font-size: 11px;
  padding: 2px 8px;
  border: 1px solid var(--border-subtle);
  background: var(--bg-base);
  color: var(--text-secondary);
  border-radius: var(--radius-sm);
}}
.pill-caveat {{
  border-color: var(--caveat-border);
  color: var(--caveat);
  background: var(--caveat-bg);
}}
.protocol-note {{
  display: inline-flex;
  align-items: center;
  gap: 4px;
  font-family: var(--font-mono);
  font-size: 11px;
  color: var(--text-tertiary);
  padding: 2px 4px;
}}
.actions {{ display: flex; gap: 6px; align-items: center; }}
.btn {{
  font-family: var(--font-mono);
  font-size: 11px;
  padding: 5px 10px;
  border: 1px solid var(--border-default);
  background: var(--bg-base);
  color: var(--text-primary);
  border-radius: var(--radius-sm);
  cursor: pointer;
}}
.btn:hover {{ border-color: var(--accent); color: var(--accent); }}
.caveat-banner {{
  padding: 12px 16px;
  margin-bottom: 14px;
  border: 1px solid var(--caveat-border);
  border-left: 3px solid var(--caveat);
  background: var(--caveat-bg);
  border-radius: var(--radius-md);
  color: var(--text-primary);
}}
.caveat-title {{
  font-family: var(--font-mono);
  font-size: 11px;
  font-weight: 600;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--caveat);
  margin-bottom: 4px;
}}
.caveat-banner ul {{ margin: 4px 0 0 18px; padding: 0; font-size: 12px; color: var(--text-secondary); }}
.kpi-grid {{
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
  gap: 10px;
  margin-bottom: 14px;
}}
.kpi {{
  background: var(--bg-surface);
  border: 1px solid var(--border-default);
  border-radius: var(--radius-md);
  padding: 12px 14px;
}}
.kpi-head {{
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 6px;
  min-height: 18px;
}}
.kpi-label {{
  font-family: var(--font-mono);
  font-size: 11px;
  text-transform: uppercase;
  letter-spacing: 0.05em;
  color: var(--text-tertiary);
}}
.kpi-row {{
  display: flex;
  align-items: baseline;
  justify-content: space-between;
  gap: 8px;
  margin-top: 6px;
}}
.kpi-val {{
  font-family: var(--font-mono);
  font-size: 22px;
  font-weight: 600;
  color: var(--text-primary);
  font-variant-numeric: tabular-nums;
}}
.delta {{
  font-family: var(--font-mono);
  font-size: 12px;
  font-weight: 600;
  padding: 2px 6px;
  border-radius: var(--radius-sm);
  font-variant-numeric: tabular-nums;
}}
.delta-up {{ color: var(--up); background: var(--up-bg); }}
.delta-down {{ color: var(--down); background: var(--down-bg); }}
.delta-flat {{ color: var(--text-secondary); background: var(--bg-base); }}
.kpi-sub {{
  font-family: var(--font-mono);
  font-size: 11px;
  color: var(--text-secondary);
  margin-top: 6px;
  font-variant-numeric: tabular-nums;
}}
.sig-badge {{
  display: inline-flex;
  align-items: center;
  padding: 1px 5px;
  font-family: var(--font-mono);
  font-size: 10px;
  font-weight: 600;
  line-height: 1.25;
  white-space: nowrap;
  border: 1px solid currentColor;
  border-radius: var(--radius-sm);
  letter-spacing: 0.02em;
}}
.sig-up {{ color: var(--up); }}
.sig-down {{ color: var(--down); }}
.grid-2 {{
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 12px;
  margin-bottom: 12px;
}}
@media (max-width: 860px) {{
  .grid-2 {{ grid-template-columns: 1fr; }}
}}
.card {{
  background: var(--bg-surface);
  border: 1px solid var(--border-default);
  border-radius: var(--radius-md);
  padding: 14px 16px;
  margin-bottom: 12px;
}}
.grid-2 .card {{ margin-bottom: 0; }}
.card-head {{
  display: flex;
  flex-wrap: wrap;
  align-items: baseline;
  justify-content: space-between;
  gap: 8px;
  margin-bottom: 10px;
  padding-bottom: 8px;
  border-bottom: 1px solid var(--border-subtle);
}}
.card-title {{ font-size: 14px; font-weight: 600; margin: 0; color: var(--text-primary); }}
.card-sub {{ font-family: var(--font-mono); font-size: 11px; color: var(--text-tertiary); }}
.svg-wrap {{ width: 100%; position: relative; }}
svg.chart {{ display: block; width: 100%; height: auto; overflow: visible; }}
.axis-line {{ stroke: var(--border-default); stroke-width: 1; }}
.grid-line {{ stroke: var(--border-subtle); stroke-width: 1; }}
.zero-line {{ stroke: var(--text-tertiary); stroke-width: 1; stroke-dasharray: 3,2; }}
.svg-label {{ fill: var(--text-secondary); font-family: var(--font-mono); font-size: 11px; }}
.svg-tick {{ fill: var(--text-tertiary); font-family: var(--font-mono); font-size: 10px; }}
.svg-val {{ fill: var(--text-primary); font-family: var(--font-mono); font-size: 10.5px; font-weight: 600; }}
.svg-val-up {{ fill: var(--up); }}
.svg-val-down {{ fill: var(--down); }}
.svg-val-accent {{ fill: var(--accent); }}
.legend {{
  display: flex;
  flex-wrap: wrap;
  gap: 14px;
  font-family: var(--font-mono);
  font-size: 11px;
  color: var(--text-secondary);
  margin-bottom: 8px;
}}
.leg-item {{ display: inline-flex; align-items: center; gap: 6px; }}
.leg-swatch {{ display: inline-block; width: 14px; height: 3px; border-radius: 1px; }}
.leg-dash {{ border-top: 2px dashed var(--baseline); height: 0; width: 16px; }}
.pr-tabs {{ display: flex; gap: 4px; }}
.tab {{
  font-family: var(--font-mono);
  font-size: 11px;
  padding: 2px 8px;
  border: 1px solid var(--border-subtle);
  background: var(--bg-base);
  color: var(--text-secondary);
  border-radius: var(--radius-sm);
  cursor: pointer;
}}
.tab.active {{ border-color: var(--accent); color: var(--accent); background: var(--accent-bg); }}
.pr-readout {{
  font-family: var(--font-mono);
  font-size: 11px;
  color: var(--text-secondary);
  min-height: 18px;
  margin-top: 6px;
  font-variant-numeric: tabular-nums;
}}
.toolbar {{
  display: flex;
  flex-wrap: wrap;
  gap: 10px;
  align-items: center;
  justify-content: space-between;
  margin-bottom: 8px;
}}
.search {{
  font-family: var(--font-mono);
  font-size: 12px;
  padding: 5px 10px;
  border: 1px solid var(--border-default);
  border-radius: var(--radius-sm);
  background: var(--bg-base);
  color: var(--text-primary);
  width: 240px;
  max-width: 100%;
}}
.table-scroll {{ max-height: 440px; overflow-y: auto; border: 1px solid var(--border-subtle); }}
table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
th, td {{ padding: 6px 10px; border-bottom: 1px solid var(--border-subtle); text-align: left; }}
th {{
  position: sticky;
  top: 0;
  background: var(--bg-base);
  font-family: var(--font-mono);
  font-size: 11px;
  font-weight: 600;
  color: var(--text-secondary);
  cursor: pointer;
  user-select: none;
  border-bottom: 1px solid var(--border-default);
}}
th:hover {{ color: var(--accent); }}
th.num, td.num {{ text-align: right; font-family: var(--font-mono); font-variant-numeric: tabular-nums; }}
tbody tr:hover {{ background: var(--accent-bg); }}
.micro-bar-cell {{ width: 160px; }}
.micro-track {{
  position: relative;
  height: 10px;
  background: var(--bg-base);
  border: 1px solid var(--border-subtle);
  border-radius: 1px;
}}
.micro-mid {{ position: absolute; left: 50%; top: 0; bottom: 0; width: 1px; background: var(--text-tertiary); }}
.micro-fill {{ position: absolute; top: 1px; bottom: 1px; }}
.micro-up {{ background: var(--up); }}
.micro-down {{ background: var(--down); }}
.gallery-controls {{
  display: flex;
  flex-wrap: wrap;
  gap: 12px;
  font-family: var(--font-mono);
  font-size: 11px;
  color: var(--text-secondary);
}}
.gallery-controls label {{ display: inline-flex; align-items: center; gap: 4px; cursor: pointer; }}
.crop-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 12px; }}
@media (max-width: 560px) {{ .crop-grid {{ grid-template-columns: 1fr; }} }}
.crop-card {{
  border: 1px solid var(--border-default);
  border-radius: var(--radius-md);
  background: var(--bg-base);
  overflow: hidden;
}}
.crop-head {{
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  align-items: center;
  gap: 6px;
  padding: 7px 10px;
  background: var(--bg-surface);
  border-bottom: 1px solid var(--border-subtle);
  font-family: var(--font-mono);
  font-size: 11px;
}}
.crop-pair {{ display: grid; grid-template-columns: 1fr 1fr; gap: 1px; background: var(--border-default); }}
.crop-pane {{ background: var(--bg-surface); padding: 6px; }}
.crop-pane-title {{
  display: flex;
  justify-content: space-between;
  font-family: var(--font-mono);
  font-size: 10.5px;
  color: var(--text-secondary);
  margin-bottom: 4px;
}}
.img-stage {{ position: relative; width: 100%; line-height: 0; background: var(--bg-base); }}
.img-stage img {{ display: block; width: 100%; height: auto; }}
.img-stage svg {{ position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: auto; }}
.box-gt {{ fill: none; stroke: var(--text-primary); stroke-width: 1.5; stroke-dasharray: 4,3; opacity: 0.75; }}
.box-tp {{ fill: none; stroke: var(--tp); stroke-width: 2; }}
.box-fp {{ fill: none; stroke: var(--fp); stroke-width: 2; }}
.box-fn {{ fill: none; stroke: var(--fn); stroke-width: 2; stroke-dasharray: 3,2; }}
.hide-gt .box-gt, .hide-tp .box-tp, .hide-fp .box-fp, .hide-fn .box-fn {{ display: none; }}
.footer {{
  margin-top: 16px;
  font-family: var(--font-mono);
  font-size: 11px;
  color: var(--text-tertiary);
  display: flex;
  flex-wrap: wrap;
  justify-content: space-between;
  gap: 8px;
}}
@media print {{
  :root, [data-theme="dark"], [data-theme="auto"] {{
{light_vars}
  }}
  body {{ background-image: none; background-color: var(--bg-surface); }}
  .wrap {{ max-width: none; padding: 8px; }}
  .actions, .toolbar .search, .gallery-controls, .pr-tabs, .pr-readout {{ display: none !important; }}
  .table-scroll {{ max-height: none; overflow: visible; }}
  .card, .kpi, .crop-card, .topbar {{ break-inside: avoid; page-break-inside: avoid; }}
}}
"""


def _validate_comparison(comp: dict[str, Any]) -> None:
    if not isinstance(comp, dict):
        raise TypeError(f"comparison must be a dict, got {type(comp).__name__}")
    missing = [k for k in _REQUIRED_COMPARISON_KEYS if k not in comp]
    if missing:
        raise ValueError(f"comparison dict is missing required key(s): {missing}")


def _delta_class(delta: float) -> str:
    if delta > _DELTA_EPS:
        return "delta-up"
    if delta < -_DELTA_EPS:
        return "delta-down"
    return "delta-flat"


def _delta_svg_style(delta: float) -> tuple[str, str]:
    cls = _delta_class(delta)
    if cls == "delta-up":
        return "var(--up)", "svg-val-up"
    if cls == "delta-down":
        return "var(--down)", "svg-val-down"
    return "var(--baseline)", ""


def _fmt_signed(value: float, digits: int = 3) -> str:
    if not math.isfinite(value):
        return "N/A"
    return f"{value:+.{digits}f}"


def _headline_keys(comp: dict[str, Any]) -> list[str]:
    metrics_a = comp["metrics_a"]
    metrics_b = comp["metrics_b"]
    available = [k for k in comp["metric_keys"] if metrics_a.get(k, -1.0) >= 0 or metrics_b.get(k, -1.0) >= 0]
    preferred = ["AP", "AP50", "AP75", "AR100", "AR@300", "AR"]
    picked = [k for k in preferred if k in available][:4]
    for k in available:
        if len(picked) >= 4:
            break
        if k not in picked:
            picked.append(k)
    return picked


def _render_kpi_strip(comp: dict[str, Any], name_a: str, name_b: str) -> str:
    metrics_a = comp["metrics_a"]
    metrics_b = comp["metrics_b"]
    deltas = comp["deltas"]
    ci_map = comp.get("ci")
    cards = []
    for key in _headline_keys(comp):
        va = metrics_a.get(key, -1.0)
        vb = metrics_b.get(key, -1.0)
        d = deltas.get(key, 0.0)
        dcls = _delta_class(d)
        sub_parts = [f"{_esc(name_a)} {fmt_metric(va)} → {_esc(name_b)} {fmt_metric(vb)}"]
        badge = ""
        if ci_map and key in ci_map:
            ci = ci_map[key]
            pct = f"{ci['confidence'] * 100:g}%"
            if ci["lower"] > 0:
                badge = '<span class="sig-badge sig-up">sig +</span>'
            elif ci["upper"] < 0:
                badge = '<span class="sig-badge sig-down">sig −</span>'
            sub_parts.append(f"{pct} CI [{ci['lower']:+.3f}, {ci['upper']:+.3f}] · P(B&gt;A) {ci['prob_positive']:.0%}")
        cards.append(
            f'<div class="kpi">'
            f'<div class="kpi-head"><span class="kpi-label">{_esc(key)}</span>{badge}</div>'
            f'<div class="kpi-row"><span class="kpi-val">{fmt_metric(vb)}</span>'
            f'<span class="delta {dcls}">{_fmt_signed(d)}</span></div>'
            + "".join(f'<div class="kpi-sub">{p}</div>' for p in sub_parts)
            + "</div>"
        )
    return f'<div class="kpi-grid">{"".join(cards)}</div>'


def _render_caveat_banner(extras: dict[str, Any], name_a: str, name_b: str) -> str:
    std_a = bool(extras["is_benchmark_standard_a"])
    std_b = bool(extras["is_benchmark_standard_b"])
    if std_a and std_b:
        return ""
    items = []
    for label, is_std, devs, prov in (
        (name_a, std_a, extras["deviations_a"], extras["provenance_a"]),
        (name_b, std_b, extras["deviations_b"], extras["provenance_b"]),
    ):
        if not is_std:
            if devs:
                for dev in devs:
                    items.append(f"<li><strong>{_esc(label)}:</strong> {_esc(dev)}</li>")
            else:
                items.append(f"<li><strong>{_esc(label)}:</strong> Non-standard configuration ({_esc(prov)}).</li>")
    return (
        '<div class="caveat-banner" role="note">'
        '<div class="caveat-title">Provenance caveat — not leaderboard-comparable</div>'
        f"<ul>{''.join(items)}</ul>"
        "</div>"
    )


def _render_metric_forest_svg(comp: dict[str, Any], name_a: str, name_b: str) -> str:
    metrics_a = comp["metrics_a"]
    metrics_b = comp["metrics_b"]
    deltas = comp["deltas"]
    ci_map = comp.get("ci")
    keys = [k for k in comp["metric_keys"] if metrics_a.get(k, -1.0) >= 0 or metrics_b.get(k, -1.0) >= 0]
    if not keys:
        return '<p class="card-sub">No computed summary metrics to display.</p>'

    vals = [deltas.get(k, 0.0) for k in keys]
    if ci_map:
        for k in keys:
            if k in ci_map:
                vals.extend([ci_map[k]["lower"], ci_map[k]["upper"]])
    max_abs = max((abs(v) for v in vals), default=0.0)
    span = max(max_abs * 1.18, 0.01)

    row_h = 26
    pad_l, pad_r, pad_t, pad_b = 76, 118, 18, 28
    plot_w = 340
    w = pad_l + plot_w + pad_r
    h = pad_t + len(keys) * row_h + pad_b
    x0 = pad_l + plot_w / 2.0

    def sx(v: float) -> float:
        return pad_l + (v + span) / (2 * span) * plot_w

    parts = [f'<svg class="chart" viewBox="0 0 {w} {h}" role="img" aria-label="Metric deltas forest plot">']
    for frac in (-1.0, -0.5, 0.0, 0.5, 1.0):
        tv = frac * span
        tx = sx(tv)
        cls = "zero-line" if frac == 0.0 else "grid-line"
        parts.append(f'<line class="{cls}" x1="{tx:.1f}" y1="{pad_t - 4}" x2="{tx:.1f}" y2="{h - pad_b}"/>')
        parts.append(f'<text class="svg-tick" x="{tx:.1f}" y="{h - 10}" text-anchor="middle">{tv:+.3f}</text>')

    for idx, key in enumerate(keys):
        y = pad_t + idx * row_h + row_h / 2.0
        d = deltas.get(key, 0.0)
        cx = sx(d)
        color, vcls = _delta_svg_style(d)

        parts.append(f'<text class="svg-label" x="{pad_l - 8}" y="{y + 4:.1f}" text-anchor="end">{_esc(key)}</text>')
        if ci_map and key in ci_map:
            ci = ci_map[key]
            lx, rx = sx(ci["lower"]), sx(ci["upper"])
            sig = ci["lower"] > 0 or ci["upper"] < 0
            sw = 2.2 if sig else 1.5
            op = "1" if sig else "0.65"
            parts.append(
                f'<line x1="{lx:.1f}" y1="{y:.1f}" x2="{rx:.1f}" y2="{y:.1f}" '
                f'stroke="{color}" stroke-width="{sw}" opacity="{op}"/>'
            )
            parts.append(
                f'<line x1="{lx:.1f}" y1="{y - 4:.1f}" x2="{lx:.1f}" y2="{y + 4:.1f}" '
                f'stroke="{color}" stroke-width="1.5"/>'
            )
            parts.append(
                f'<line x1="{rx:.1f}" y1="{y - 4:.1f}" x2="{rx:.1f}" y2="{y + 4:.1f}" '
                f'stroke="{color}" stroke-width="1.5"/>'
            )
            dot_r = 3.8 if sig else 3.0
            dot_fill = color if sig else "var(--bg-surface)"
            parts.append(
                f'<circle cx="{cx:.1f}" cy="{y:.1f}" r="{dot_r}" '
                f'fill="{dot_fill}" stroke="{color}" stroke-width="1.6"/>'
            )
            sig_mark = "*" if sig else ""
            label_txt = f"{d:+.3f}{sig_mark}"
        else:
            bx = min(x0, cx)
            bw = max(abs(cx - x0), 1.0)
            parts.append(f'<rect x="{bx:.1f}" y="{y - 6:.1f}" width="{bw:.1f}" height="12" rx="1" fill="{color}"/>')
            label_txt = f"{d:+.3f}"

        title = (
            f"{key}: {name_a} {fmt_metric(metrics_a.get(key, -1.0))}, "
            f"{name_b} {fmt_metric(metrics_b.get(key, -1.0))}, delta {d:+.4f}"
        )
        parts.append(
            f'<circle cx="{cx:.1f}" cy="{y:.1f}" r="6" fill="transparent"><title>{_esc(title)}</title></circle>'
        )
        parts.append(f'<text class="svg-val {vcls}" x="{pad_l + plot_w + 8}" y="{y + 4:.1f}">{_esc(label_txt)}</text>')

    parts.append("</svg>")
    return "".join(parts)


def _svg_polyline_points(xs: list[float], ys: list[float | None], sx, sy) -> str:
    pts = []
    for x, y in zip(xs, ys):
        if y is not None:
            pts.append(f"{sx(x):.1f},{sy(y):.1f}")
    return " ".join(pts)


def _render_pr_section(curves: list[dict[str, Any]], name_a: str, name_b: str) -> tuple[str, str]:
    if not curves:
        return '<p class="card-sub">No precision-recall curves available for this evaluation.</p>', ""

    pad_l, pad_r, pad_t, pad_b = _PR_PAD_L, 68, 16, 30
    plot_w, plot_h = _PR_PLOT_W, 220
    w = pad_l + plot_w + pad_r
    h = pad_t + plot_h + pad_b

    def sx(r: float) -> float:
        return pad_l + r * plot_w

    def sy(p: float) -> float:
        return pad_t + (1.0 - p) * plot_h

    tabs = "".join(
        f'<button type="button" class="tab{" active" if i == 0 else ""}" data-pr-tab="{i}">{_esc(c["label"])}</button>'
        for i, c in enumerate(curves)
    )
    legend = (
        '<div class="legend">'
        f'<span class="leg-item"><span class="leg-dash"></span>{_esc(name_a)}</span>'
        f'<span class="leg-item"><span class="leg-swatch" style="background:var(--accent)"></span>{_esc(name_b)}</span>'
        "</div>"
    )
    panels = []
    for i, c in enumerate(curves):
        pts_a = _svg_polyline_points(c["rec"], c["a"], sx, sy)
        pts_b = _svg_polyline_points(c["rec"], c["b"], sx, sy)
        last_a = next((v for v in reversed(c["a"]) if v is not None), None)
        last_b = next((v for v in reversed(c["b"]) if v is not None), None)
        end_labels = []
        if last_a is not None:
            ya = sy(last_a)
            end_labels.append((ya, f"{name_a[:10]} {last_a:.2f}", "svg-tick"))
        if last_b is not None:
            yb = sy(last_b)
            end_labels.append((yb, f"{name_b[:10]} {last_b:.2f}", "svg-val svg-val-accent"))
        if len(end_labels) == 2 and abs(end_labels[0][0] - end_labels[1][0]) < 12:
            mid = (end_labels[0][0] + end_labels[1][0]) / 2.0
            top_i, bot_i = (0, 1) if end_labels[0][0] <= end_labels[1][0] else (1, 0)
            end_labels[top_i] = (mid - 6.5, end_labels[top_i][1], end_labels[top_i][2])
            end_labels[bot_i] = (mid + 6.5, end_labels[bot_i][1], end_labels[bot_i][2])

        grid_lines = []
        for tick in (0.0, 0.25, 0.5, 0.75, 1.0):
            gy = sy(tick)
            gx = sx(tick)
            grid_lines.append(
                f'<line class="grid-line" x1="{pad_l}" y1="{gy:.1f}" x2="{pad_l + plot_w}" y2="{gy:.1f}"/>'
            )
            grid_lines.append(
                f'<text class="svg-tick" x="{pad_l - 6}" y="{gy + 3:.1f}" text-anchor="end">{tick:.2f}</text>'
            )
            grid_lines.append(
                f'<text class="svg-tick" x="{gx:.1f}" y="{h - 10}" text-anchor="middle">{tick:.2f}</text>'
            )
        end_svg = "".join(
            f'<text class="{cls}" x="{pad_l + plot_w + 5}" y="{ly + 3:.1f}">{_esc(txt)}</text>'
            for ly, txt, cls in end_labels
        )
        style = "" if i == 0 else ' style="display:none"'
        panels.append(
            f'<svg class="chart pr-svg" data-pr-panel="{i}" viewBox="0 0 {w} {h}" role="img" '
            f'aria-label="PR curve at {_esc(c["label"])}"{style}>'
            f"{''.join(grid_lines)}"
            f'<line class="axis-line" x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}"/>'
            f'<line class="axis-line" x1="{pad_l}" y1="{pad_t + plot_h}" x2="{pad_l + plot_w}" y2="{pad_t + plot_h}"/>'
            '<polyline fill="none" stroke="var(--baseline)" stroke-width="1.8" '
            f'stroke-dasharray="5,3" points="{pts_a}"/>'
            f'<polyline fill="none" stroke="var(--accent)" stroke-width="2.2" points="{pts_b}"/>'
            f'<line class="pr-cross" x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{pad_t + plot_h}" '
            f'stroke="var(--text-tertiary)" stroke-width="1" stroke-dasharray="2,2" visibility="hidden"/>'
            f"{end_svg}"
            f'<rect class="pr-hit" x="{pad_l}" y="{pad_t}" width="{plot_w}" height="{plot_h}" fill="transparent"/>'
            "</svg>"
        )
    html_body = (
        f'{legend}<div class="svg-wrap">{"".join(panels)}</div>'
        '<div class="pr-readout" id="pr-readout">Hover curve to inspect precision at recall threshold</div>'
    )
    return html_body, f'<div class="pr-tabs">{tabs}</div>'


def _render_tide_card(ta: dict[str, Any] | None, tb: dict[str, Any] | None, name_a: str, name_b: str) -> str:
    if ta is None or tb is None:
        return ""
    from .plot.core import TIDE_ERROR_ORDER

    keys = [k for k in TIDE_ERROR_ORDER if k in ta["delta_ap"] or k in tb["delta_ap"]]
    if not keys:
        return ""
    vals = [float(ta["delta_ap"].get(k, 0.0)) for k in keys] + [float(tb["delta_ap"].get(k, 0.0)) for k in keys]
    span = max(max(vals, default=0.0) * 1.15, 0.01)

    row_h = 34
    pad_l, pad_r, pad_t, pad_b = 52, 96, 12, 24
    plot_w = 340
    w = pad_l + plot_w + pad_r
    h = pad_t + len(keys) * row_h + pad_b

    def sx(v: float) -> float:
        return pad_l + max(v, 0.0) / span * plot_w

    parts = [f'<svg class="chart" viewBox="0 0 {w} {h}" role="img" aria-label="TIDE error delta AP comparison">']
    for frac in (0.0, 0.5, 1.0):
        tv = frac * span
        tx = sx(tv)
        parts.append(f'<line class="grid-line" x1="{tx:.1f}" y1="{pad_t}" x2="{tx:.1f}" y2="{h - pad_b}"/>')
        parts.append(f'<text class="svg-tick" x="{tx:.1f}" y="{h - 8}" text-anchor="middle">{tv:.3f}</text>')

    for idx, k in enumerate(keys):
        y = pad_t + idx * row_h
        va = float(ta["delta_ap"].get(k, 0.0))
        vb = float(tb["delta_ap"].get(k, 0.0))
        diff = vb - va
        dcls = "svg-val-down" if diff > 1e-4 else ("svg-val-up" if diff < -1e-4 else "")
        wa = max(sx(va) - pad_l, 0.0)
        wb = max(sx(vb) - pad_l, 0.0)
        parts.append(f'<text class="svg-label" x="{pad_l - 8}" y="{y + 20:.1f}" text-anchor="end">{_esc(k)}</text>')
        parts.append(
            f'<rect x="{pad_l}" y="{y + 5:.1f}" width="{wa:.1f}" height="10" rx="1" fill="var(--baseline)">'
            f"<title>{_esc(name_a)} {k}: ΔAP {va:.4f} (n={ta['counts'].get(k, 0)})</title></rect>"
        )
        parts.append(
            f'<rect x="{pad_l}" y="{y + 17:.1f}" width="{wb:.1f}" height="10" rx="1" fill="var(--accent)">'
            f"<title>{_esc(name_b)} {k}: ΔAP {vb:.4f} (n={tb['counts'].get(k, 0)})</title></rect>"
        )
        parts.append(
            f'<text class="svg-val {dcls}" x="{pad_l + plot_w + 8}" y="{y + 20:.1f}">{vb:.3f} ({diff:+.3f})</text>'
        )
    parts.append("</svg>")
    legend = (
        '<div class="legend">'
        '<span class="leg-item"><span class="leg-swatch" style="background:var(--baseline)"></span>'
        f"{_esc(name_a)}</span>"
        f'<span class="leg-item"><span class="leg-swatch" style="background:var(--accent)"></span>{_esc(name_b)}</span>'
        '<span class="leg-item">lower ΔAP is better</span>'
        "</div>"
    )
    pos_a = float(ta["pos_thr"])
    pos_b = float(tb["pos_thr"])
    iou_label = f"{pos_a:.2f}" if abs(pos_a - pos_b) < 1e-6 else f"{pos_a:.2f} / {pos_b:.2f}"
    return (
        '<section class="card">'
        '<div class="card-head"><h2 class="card-title">TIDE Error Impact Diff</h2>'
        f'<span class="card-sub">ΔAP lost per error type (IoU {iou_label})</span></div>'
        f"{legend}{''.join(parts)}</section>"
    )


def _render_category_diverging_card(comp: dict[str, Any]) -> str:
    cats = comp["per_category"]
    if not cats:
        return ""
    regressions = [c for c in cats if c["delta"] < -_DELTA_EPS][:10]
    improvements = [c for c in cats if c["delta"] > _DELTA_EPS][-10:]
    shown = regressions + improvements
    if not shown:
        return ""

    max_abs = max(abs(c["delta"]) for c in shown)
    span = max(max_abs * 1.15, 0.01)
    row_h = 22
    pad_l, pad_r, pad_t, pad_b = 128, 72, 10, 22
    plot_w = 300
    w = pad_l + plot_w + pad_r
    h = pad_t + len(shown) * row_h + pad_b
    x0 = pad_l + plot_w / 2.0

    def sx(v: float) -> float:
        return pad_l + (v + span) / (2 * span) * plot_w

    parts = [f'<svg class="chart" viewBox="0 0 {w} {h}" role="img" aria-label="Top category AP deltas">']
    parts.append(f'<line class="zero-line" x1="{x0:.1f}" y1="{pad_t}" x2="{x0:.1f}" y2="{h - pad_b}"/>')
    for frac in (-1.0, 0.0, 1.0):
        tv = frac * span
        parts.append(f'<text class="svg-tick" x="{sx(tv):.1f}" y="{h - 6}" text-anchor="middle">{tv:+.2f}</text>')

    for idx, c in enumerate(shown):
        y = pad_t + idx * row_h + row_h / 2.0
        d = c["delta"]
        cx = sx(d)
        bx = min(x0, cx)
        bw = max(abs(cx - x0), 1.0)
        color, vcls = _delta_svg_style(d)
        label = c["cat_name"][:18] + ("…" if len(c["cat_name"]) > 18 else "")
        parts.append(f'<text class="svg-label" x="{pad_l - 6}" y="{y + 4:.1f}" text-anchor="end">{_esc(label)}</text>')
        parts.append(
            f'<rect x="{bx:.1f}" y="{y - 6:.1f}" width="{bw:.1f}" height="12" rx="1" fill="{color}">'
            f"<title>{_esc(c['cat_name'])}: {fmt_metric(c['ap_a'])} → {fmt_metric(c['ap_b'])} ({d:+.4f})</title></rect>"
        )
        parts.append(f'<text class="svg-val {vcls}" x="{pad_l + plot_w + 6}" y="{y + 4:.1f}">{d:+.3f}</text>')
    parts.append("</svg>")
    return (
        '<section class="card">'
        '<div class="card-head"><h2 class="card-title">Top Category Shifts</h2>'
        '<span class="card-sub">Up to 10 worst regressions &amp; 10 best improvements</span></div>'
        f"{''.join(parts)}</section>"
    )


def _render_category_table(comp: dict[str, Any], name_a: str, name_b: str) -> str:
    cats = comp["per_category"]
    if not cats:
        return ""
    max_abs = max((abs(c["delta"]) for c in cats), default=0.0) or 1.0
    rows = []
    for c in cats:
        d = c["delta"]
        pct = min(abs(d) / max_abs * 50.0, 50.0)
        if d >= 0:
            fill_style = f"left:50%;width:{pct:.1f}%"
            fill_cls = "micro-up"
            dcls = "delta-up" if d > _DELTA_EPS else "delta-flat"
        else:
            fill_style = f"right:50%;width:{pct:.1f}%"
            fill_cls = "micro-down"
            dcls = "delta-down"
        rows.append(
            f'<tr data-cat="{_esc(c["cat_name"].lower())}" '
            f'data-a="{c["ap_a"]:.8f}" data-b="{c["ap_b"]:.8f}" data-d="{d:.8f}">'
            f"<td>{_esc(c['cat_name'])}</td>"
            f'<td class="num">{fmt_metric(c["ap_a"])}</td>'
            f'<td class="num">{fmt_metric(c["ap_b"])}</td>'
            f'<td class="num"><span class="delta {dcls}">{d:+.3f}</span></td>'
            '<td class="micro-bar-cell"><div class="micro-track">'
            f'<div class="micro-mid"></div><div class="micro-fill {fill_cls}" style="{fill_style}"></div>'
            "</div></td></tr>"
        )
    return (
        '<section class="card">'
        '<div class="card-head"><h2 class="card-title">Per-Category AP</h2>'
        f'<span class="card-sub">{len(cats)} categories · click headers to sort</span></div>'
        '<div class="toolbar">'
        '<input type="search" id="cat-search" class="search" placeholder="Filter categories…">'
        f'<span class="card-sub" id="cat-count">{len(cats)} shown</span>'
        "</div>"
        '<div class="table-scroll"><table id="cat-table"><thead><tr>'
        '<th data-sort="cat">Category</th>'
        f'<th class="num" data-sort="a">{_esc(name_a)} AP</th>'
        f'<th class="num" data-sort="b">{_esc(name_b)} AP</th>'
        '<th class="num" data-sort="d">Delta ▲</th>'
        '<th class="micro-bar-cell">Shift</th>'
        f"</tr></thead><tbody>{''.join(rows)}</tbody></table></div></section>"
    )


def _encode_crop_data_uri(img_path: Path, pil_image_mod, pil_ops_mod) -> tuple[str, int, int] | None:
    try:
        with pil_image_mod.open(img_path) as im:
            im = pil_ops_mod.exif_transpose(im).convert("RGB")
            orig_w, orig_h = im.size
            if orig_w > _CROP_MAX_WIDTH:
                new_h = max(1, round(orig_h * (_CROP_MAX_WIDTH / orig_w)))
                im = im.resize((_CROP_MAX_WIDTH, new_h), pil_image_mod.Resampling.LANCZOS)
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=_CROP_JPEG_QUALITY, optimize=True)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            return f"data:image/jpeg;base64,{b64}", orig_w, orig_h
    except OSError:
        return None


def _overlay_svg(
    gt_anns: list[dict[str, Any]],
    dt_anns: list[dict[str, Any]],
    gt_status: dict[int, str],
    dt_status: dict[int, str],
    cat_names: dict[int, str],
    w: int,
    h: int,
) -> str:
    rects: list[str] = []

    def add_rect(ann: dict[str, Any], cls: str, title_fn) -> None:
        bbox = ann.get("bbox")
        if not bbox or len(bbox) != 4:
            return
        x, y, bw, bh = bbox
        cname = cat_names.get(ann["category_id"], str(ann["category_id"]))
        rects.append(
            f'<rect class="{cls}" x="{x:.1f}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}">'
            f"<title>{_esc(title_fn(cname))}</title></rect>"
        )

    for ann in gt_anns:
        st = gt_status.get(ann["id"], "matched")
        add_rect(ann, "box-fn" if st == "fn" else "box-gt", lambda c, s=st: f"GT {c} ({s})")
    for ann in dt_anns:
        st = dt_status.get(ann["id"])
        if st not in ("tp", "fp"):
            continue
        score = ann.get("score", 0.0)
        add_rect(ann, "box-tp" if st == "tp" else "box-fp", lambda c, s=st, sc=score: f"DT {c} ({s.upper()}, {sc:.2f})")
    return f'<svg viewBox="0 0 {w} {h}" preserveAspectRatio="xMidYMid meet">{"".join(rects)}</svg>'


def _render_failure_gallery(
    eval_a: COCOeval,
    eval_b: COCOeval,
    extras: dict[str, Any],
    name_a: str,
    name_b: str,
    images_dir: Path,
    max_crops: int,
    crop_score_thr: float,
    crop_iou_thr: float,
    pil_image_mod,
    pil_ops_mod,
) -> str:
    if max_crops <= 0:
        return ""
    sum_a = extras.get("img_summary_a")
    sum_b = extras.get("img_summary_b")
    if not sum_a or not sum_b:
        return ""
    shared = set(sum_a) & set(sum_b)
    if not shared:
        return ""

    gt = eval_a.coco_gt
    root = images_dir.resolve()
    cat_names = {cid: c.get("name", str(cid)) for cid, c in gt.cats.items()}

    candidates = [
        _CropCandidate(
            df1=sb["f1"] - sa["f1"],
            dap=sb["ap"] - sa["ap"],
            derr=(sb["fp"] + sb["fn"]) - (sa["fp"] + sa["fn"]),
            img_id=img_id,
            sa=sa,
            sb=sb,
        )
        for img_id in shared
        for sa, sb in ((sum_a[img_id], sum_b[img_id]),)
    ]
    candidates.sort(key=lambda c: (c.df1, c.dap, -c.derr, c.img_id))

    regressions = [c for c in candidates if c.df1 < -1e-9 or c.derr > 0]
    reg_ids = {c.img_id for c in regressions}
    ordered = regressions + [c for c in reversed(candidates) if c.img_id not in reg_ids]

    decoded: list[tuple[_CropCandidate, str, str, int, int]] = []
    for c in ordered:
        if len(decoded) >= max_crops:
            break
        loaded = gt.load_imgs([c.img_id])
        if not loaded or not loaded[0].get("file_name"):
            continue
        fname = loaded[0]["file_name"]
        if os.path.isabs(fname):
            continue
        cand = (root / fname).resolve()
        if not cand.is_relative_to(root) or not cand.is_file():
            continue
        encoded = _encode_crop_data_uri(cand, pil_image_mod, pil_ops_mod)
        if encoded is None:
            continue
        uri, ow, oh = encoded
        decoded.append((c, fname, uri, ow, oh))

    if not decoded:
        return ""

    statuses = _crop_statuses(
        eval_a, eval_b, [item[0].img_id for item in decoded], float(crop_iou_thr), float(crop_score_thr)
    )

    cards = []
    for c, fname, uri, ow, oh in decoded:
        gt_anns = gt.load_anns(gt.get_ann_ids(img_ids=[c.img_id]))
        panes = []
        for label, ev, gt_st, dt_st, stats in (
            (name_a, eval_a, statuses["gt_status_a"], statuses["dt_status_a"], c.sa),
            (name_b, eval_b, statuses["gt_status_b"], statuses["dt_status_b"], c.sb),
        ):
            dt_anns = ev.coco_dt.load_anns(ev.coco_dt.get_ann_ids(img_ids=[c.img_id]))
            svg = _overlay_svg(gt_anns, dt_anns, gt_st, dt_st, cat_names, ow, oh)
            panes.append(
                '<div class="crop-pane">'
                f'<div class="crop-pane-title"><span>{_esc(label)}</span>'
                f"<span>TP {stats['tp']} · FP {stats['fp']} · FN {stats['fn']} · F1 {stats['f1']:.2f}</span></div>"
                f'<div class="img-stage"><img src="{uri}" alt="{_esc(fname)} {_esc(label)}">{svg}</div>'
                "</div>"
            )
        if c.df1 < -1e-9 or (abs(c.df1) <= 1e-9 and c.derr > 0):
            kind, dcls = "Regression", "delta-down"
        elif c.df1 > 1e-9 or (abs(c.df1) <= 1e-9 and c.derr < 0):
            kind, dcls = "Improvement", "delta-up"
        else:
            kind, dcls = "Tie", "delta-flat"
        metric_txt = f"Δerr {c.derr:+d}" if abs(c.df1) <= 1e-9 and c.derr != 0 else f"ΔF1 {c.df1:+.3f}"
        cards.append(
            '<div class="crop-card">'
            f'<div class="crop-head"><span><strong>{_esc(fname)}</strong> (id {c.img_id})</span>'
            f'<span class="delta {dcls}">{kind} · {metric_txt}</span></div>'
            f'<div class="crop-pair">{"".join(panes)}</div></div>'
        )
    if not cards:
        return ""
    iou_a = float(extras["crop_iou_thr_a"])
    iou_b = float(extras["crop_iou_thr_b"])
    iou_label = f"{iou_a:.2f}" if abs(iou_a - iou_b) < 1e-6 else f"{iou_a:.2f} / {iou_b:.2f}"
    controls = (
        '<div class="gallery-controls">'
        '<label><input type="checkbox" checked data-layer="gt"> GT (dashed)</label>'
        '<label><input type="checkbox" checked data-layer="tp"> TP</label>'
        '<label><input type="checkbox" checked data-layer="fp"> FP</label>'
        '<label><input type="checkbox" checked data-layer="fn"> FN</label>'
        "</div>"
    )
    return (
        '<section class="card" id="gallery">'
        '<div class="card-head"><h2 class="card-title">Failure Crops</h2>'
        f'<span class="card-sub">IoU {iou_label} · score ≥ {crop_score_thr:.2f} · {len(cards)} images</span>'
        f"{controls}</div>"
        f'<div class="crop-grid">{"".join(cards)}</div></section>'
    )


def _build_js(curves: list[dict[str, Any]], name_a: str, name_b: str) -> str:
    payload = _json_for_script({"curves": curves, "a": name_a, "b": name_b})
    return f"""<script>
(() => {{
  const root = document.documentElement;
  const themeBtn = document.getElementById("theme-toggle");
  if (themeBtn) {{
    themeBtn.addEventListener("click", () => {{
      const cur = root.getAttribute("data-theme") || "auto";
      const prefersDark = window.matchMedia && window.matchMedia("(prefers-color-scheme: dark)").matches;
      const effectiveDark = cur === "dark" || (cur === "auto" && prefersDark);
      root.setAttribute("data-theme", effectiveDark ? "light" : "dark");
    }});
  }}
  const printBtn = document.getElementById("print-btn");
  if (printBtn) printBtn.addEventListener("click", () => window.print());

  const data = {payload};
  const readout = document.getElementById("pr-readout");
  document.querySelectorAll("[data-pr-tab]").forEach((btn) => {{
    btn.addEventListener("click", () => {{
      const idx = btn.getAttribute("data-pr-tab");
      document.querySelectorAll("[data-pr-tab]").forEach((b) => b.classList.toggle("active", b === btn));
      document.querySelectorAll("[data-pr-panel]").forEach((p) => {{
        p.style.display = p.getAttribute("data-pr-panel") === idx ? "" : "none";
      }});
    }});
  }});
  document.querySelectorAll(".pr-svg").forEach((svg) => {{
    const idx = Number(svg.getAttribute("data-pr-panel"));
    const curve = data.curves[idx];
    const hit = svg.querySelector(".pr-hit");
    const cross = svg.querySelector(".pr-cross");
    if (!curve || !hit || !cross || !readout) return;
    hit.addEventListener("mousemove", (ev) => {{
      const r = hit.getBoundingClientRect();
      const frac = Math.max(0, Math.min(1, (ev.clientX - r.left) / r.width));
      const i = Math.round(frac * (curve.rec.length - 1));
      const x = {_PR_PAD_L} + curve.rec[i] * {_PR_PLOT_W};
      cross.setAttribute("x1", x.toFixed(1));
      cross.setAttribute("x2", x.toFixed(1));
      cross.setAttribute("visibility", "visible");
      const va = curve.a[i] == null ? "—" : curve.a[i].toFixed(3);
      const vb = curve.b[i] == null ? "—" : curve.b[i].toFixed(3);
      readout.textContent =
        `${{curve.label}} · Recall ${{curve.rec[i].toFixed(2)}} · ${{data.a}}: ${{va}} · ${{data.b}}: ${{vb}}`;
    }});
    hit.addEventListener("mouseleave", () => cross.setAttribute("visibility", "hidden"));
  }});

  const table = document.getElementById("cat-table");
  const search = document.getElementById("cat-search");
  const count = document.getElementById("cat-count");
  if (table) {{
    const tbody = table.querySelector("tbody");
    const rows = Array.from(tbody.querySelectorAll("tr"));
    let sortKey = "d", sortDir = 1;
    const applyFilter = () => {{
      const q = (search ? search.value : "").trim().toLowerCase();
      let shown = 0;
      rows.forEach((tr) => {{
        const match = !q || tr.dataset.cat.includes(q);
        tr.style.display = match ? "" : "none";
        if (match) shown++;
      }});
      if (count) count.textContent = `${{shown}} shown`;
    }};
    if (search) search.addEventListener("input", applyFilter);
    table.querySelectorAll("th[data-sort]").forEach((th) => {{
      th.addEventListener("click", () => {{
        const key = th.dataset.sort;
        if (sortKey === key) sortDir *= -1;
        else {{ sortKey = key; sortDir = key === "cat" ? 1 : -1; }}
        rows.sort((r1, r2) => {{
          if (key === "cat") return r1.dataset.cat.localeCompare(r2.dataset.cat) * sortDir;
          return (Number(r1.dataset[key]) - Number(r2.dataset[key])) * sortDir;
        }});
        tbody.replaceChildren(...rows);
        table.querySelectorAll("th[data-sort]").forEach((h) => {{
          h.textContent = h.textContent.replace(/ [▲▼]$/, "");
        }});
        th.textContent += sortDir === 1 ? " ▲" : " ▼";
      }});
    }});
  }}

  const gallery = document.getElementById("gallery");
  if (gallery) {{
    gallery.querySelectorAll("input[data-layer]").forEach((cb) => {{
      cb.addEventListener("change", () => {{
        gallery.classList.toggle("hide-" + cb.dataset.layer, !cb.checked);
      }});
    }});
  }}
}})();
</script>"""


def _validate_crop_dir_and_pillow(images_dir: str | os.PathLike[str], max_crops: int) -> tuple[Path, Any, Any]:
    images_path = Path(images_dir)
    if not images_path.exists():
        raise FileNotFoundError(f"images_dir does not exist: {images_path}")
    if not images_path.is_dir():
        raise NotADirectoryError(f"images_dir is not a directory: {images_path}")
    if max_crops <= 0:
        return images_path, None, None
    try:
        from PIL import Image as pil_image_mod
        from PIL import ImageOps as pil_ops_mod
    except ImportError:
        raise ImportError(
            "Pillow is required when images_dir is provided. Install it with: pip install Pillow"
        ) from None
    return images_path, pil_image_mod, pil_ops_mod


def _validate_threshold(name: str, value: float, *, allow_zero: bool) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f"{name} must be a real number, got {type(value).__name__}")
    fval = float(value)
    lo_ok = fval >= 0.0 if allow_zero else fval > 0.0
    if not (math.isfinite(fval) and lo_ok and fval <= 1.0):
        bracket = "[0, 1]" if allow_zero else "(0, 1]"
        raise ValueError(f"{name} must be in {bracket}, got {value}")
    return fval


def compare_html(
    eval_a: COCOeval,
    eval_b: COCOeval,
    path: str | os.PathLike[str] | None = None,
    *,
    name_a: str = "Model A",
    name_b: str = "Model B",
    n_bootstrap: int = 0,
    seed: int = 42,
    confidence: float = 0.95,
    comparison: dict[str, Any] | None = None,
    images_dir: str | os.PathLike[str] | None = None,
    max_crops: int = 12,
    crop_score_thr: float = 0.5,
    crop_iou_thr: float = 0.5,
    theme: str = "auto",
) -> str:
    """Render a self-contained Cyanotype HTML diff comparing two evaluations.

    Zero optional dependencies are required unless ``images_dir`` is provided,
    which embeds resized JPEG failure crops with inline-SVG overlays using
    optional Pillow.

    Parameters
    ----------
    eval_a : COCOeval
        Baseline evaluation with ``evaluate()`` already called.
    eval_b : COCOeval
        Candidate evaluation with ``evaluate()`` already called.
    path : str or os.PathLike, optional
        If provided, write the UTF-8 HTML document to this path.
    name_a : str, optional
        Display name for the baseline model. Default ``"Model A"``.
    name_b : str, optional
        Display name for the candidate model. Default ``"Model B"``.
    n_bootstrap : int, optional
        Number of bootstrap resamples when ``comparison`` is not supplied.
    seed : int, optional
        Random seed for bootstrap resampling. Default ``42``.
    confidence : float, optional
        Confidence level in ``(0, 1)`` for bootstrap intervals. Default ``0.95``.
    comparison : dict, optional
        Pre-computed result from :func:`hotcoco.compare` to avoid recomputing
        bootstrap intervals.
    images_dir : str or os.PathLike, optional
        Directory containing dataset images for side-by-side failure crop
        overlays. Requires Pillow.
    max_crops : int, optional
        Maximum number of image crops to embed when ``images_dir`` is given.
        Default ``12``.
    crop_score_thr : float, optional
        Score threshold used for failure diagnostics and overlays. Default ``0.5``.
    crop_iou_thr : float, optional
        IoU threshold used for failure diagnostics and overlays. Default ``0.5``.
    theme : {"auto", "light", "dark"}, optional
        Initial color theme for the HTML page. Default ``"auto"``.

    Returns
    -------
    str
        The complete self-contained HTML document.
    """
    if not isinstance(eval_a, COCOeval) or not isinstance(eval_b, COCOeval):
        raise TypeError("eval_a and eval_b must be COCOeval instances")
    if theme not in _VALID_THEMES:
        raise ValueError(f"theme must be one of {_VALID_THEMES}, got {theme!r}")
    if isinstance(max_crops, bool) or not isinstance(max_crops, int):
        raise TypeError(f"max_crops must be an int, got {type(max_crops).__name__}")
    if max_crops < 0:
        raise ValueError(f"max_crops must be non-negative, got {max_crops}")
    crop_iou_thr = _validate_threshold("crop_iou_thr", crop_iou_thr, allow_zero=False)
    crop_score_thr = _validate_threshold("crop_score_thr", crop_score_thr, allow_zero=True)

    pil_image_mod = pil_ops_mod = None
    images_path: Path | None = None
    if images_dir is not None:
        images_path, pil_image_mod, pil_ops_mod = _validate_crop_dir_and_pillow(images_dir, max_crops)

    want_crops = images_path is not None and max_crops > 0
    extras = _compare_html_extras(
        eval_a, eval_b, include_crop_summaries=want_crops, crop_iou_thr=crop_iou_thr, crop_score_thr=crop_score_thr
    )

    if comparison is not None:
        _validate_comparison(comparison)
        if comparison["num_images"] != extras["num_images"]:
            raise ValueError(
                f"comparison num_images ({comparison['num_images']}) does not match "
                f"shared images between eval_a and eval_b ({extras['num_images']})"
            )
        comp = comparison
    else:
        comp = compare(eval_a, eval_b, n_bootstrap=n_bootstrap, seed=seed, confidence=confidence)

    curves = extras["pr_curves"]
    pr_body, pr_tabs = _render_pr_section(curves, name_a, name_b)
    forest_svg = _render_metric_forest_svg(comp, name_a, name_b)
    tide_card = _render_tide_card(extras["tide_a"], extras["tide_b"], name_a, name_b)
    cat_div_card = _render_category_diverging_card(comp)
    cat_table = _render_category_table(comp, name_a, name_b)
    caveat = _render_caveat_banner(extras, name_a, name_b)
    kpis = _render_kpi_strip(comp, name_a, name_b)

    gallery = ""
    if want_crops and images_path is not None and pil_image_mod is not None and pil_ops_mod is not None:
        gallery = _render_failure_gallery(
            eval_a,
            eval_b,
            extras,
            name_a,
            name_b,
            images_path,
            max_crops,
            crop_score_thr,
            crop_iou_thr,
            pil_image_mod,
            pil_ops_mod,
        )

    iou_type = extras["iou_type"]
    n_boot = comp.get("n_bootstrap", 0)
    boot_pill = f'<span class="pill">{n_boot:,} bootstrap</span>' if n_boot else ""
    is_std = bool(extras["is_benchmark_standard_a"]) and bool(extras["is_benchmark_standard_b"])
    provenance_attr = "parity_verified" if is_std else "extension"
    provenance_indicator = (
        '<span class="protocol-note" title="Parameters match the reference benchmark configuration">'
        "✓ Benchmark-standard</span>"
        if is_std
        else '<span class="pill pill-caveat">non-standard</span>'
    )
    forest_sub = (
        f"Δ ({_esc(name_b)} − {_esc(name_a)}) · * CI excludes zero"
        if comp.get("ci")
        else f"Δ ({_esc(name_b)} − {_esc(name_a)})"
    )
    two_col_charts = (
        f'<div class="grid-2">{tide_card}{cat_div_card}</div>'
        if tide_card and cat_div_card
        else (tide_card or cat_div_card)
    )

    doc = f"""<!DOCTYPE html>
<html lang="en" data-theme="{theme}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_esc(name_b)} vs {_esc(name_a)} — hotcoco diff</title>
<style>
{_build_css()}
</style>
</head>
<body>
<div class="wrap">
  <header class="topbar" data-provenance="{provenance_attr}">
    <div>
      <div class="eyebrow">hotcoco detection diff</div>
      <h1>
        <span class="model-a">{_esc(name_a)}</span><span class="vs">→</span><span class="model-b">{_esc(name_b)}</span>
      </h1>
      <div class="pills">
        <span class="pill">{_esc(iou_type)}</span>
        <span class="pill">{comp["num_images"]:,} shared images</span>
        {boot_pill}
        <span class="pill">v{_esc(__version__)}</span>
        {provenance_indicator}
      </div>
    </div>
    <div class="actions">
      <button type="button" class="btn" id="theme-toggle">Theme</button>
      <button type="button" class="btn" id="print-btn">Print</button>
    </div>
  </header>
  {caveat}
  {kpis}
  <div class="grid-2">
    <section class="card">
      <div class="card-head">
        <h2 class="card-title">Summary Metric Deltas</h2><span class="card-sub">{forest_sub}</span>
      </div>
      <div class="svg-wrap">{forest_svg}</div>
    </section>
    <section class="card">
      <div class="card-head"><h2 class="card-title">Precision-Recall Overlay</h2>{pr_tabs}</div>
      {pr_body}
    </section>
  </div>
  {two_col_charts}
  {cat_table}
  {gallery}
  <footer class="footer">
    <span>Generated by hotcoco {_esc(__version__)} · self-contained offline report</span>
    <span>Cyanotype theme · system fonts · zero external requests</span>
  </footer>
</div>
{_build_js(curves, name_a, name_b)}
</body>
</html>
"""
    if path is not None:
        Path(path).write_text(doc, encoding="utf-8")
    return doc
