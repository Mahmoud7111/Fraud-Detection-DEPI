"""
Build the historical-analysis dashboard (T4.5) as one standalone HTML file.

Owner: Dev E.  Numbers checked by: Dev B (T4.6).

Run from the project root:

    python dashboard/build_dashboard.py                 # uses transactions_merged.csv if it exists
    python dashboard/build_dashboard.py --input data/interim/transactions_clean.csv
    python dashboard/build_dashboard.py --offline       # embed plotly.js (bigger file, no internet needed)

Outputs (aggregates only, no raw rows):
    dashboard/output/historical_dashboard.html
    dashboard/output/tables/*.csv     <- the exact numbers behind every chart, for T4.6

Rule: every rate is shown together with its order count.
"""
from __future__ import annotations

import argparse
import html
import sys
from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.config import (  # noqa: E402
    DASHBOARD_OUT_DIR as OUT_DIR,
    ROOT,
    TRANSACTIONS_CLEAN as CLEAN_CSV,
    TRANSACTIONS_MERGED as MERGED_CSV,
)

from dashboard import analysis as an  # noqa: E402

BAR = "#3B5BDB"
BAR_LIGHT = "#A5B4FC"
LINE = "#E8590C"
LINE_LIGHT = "#FFC9A8"
GREY = "#868E96"

# Display-only labels (the CSV tables keep the cleaned values untouched).
DISPLAY_NAMES = {"Ie": "IE", "Seo": "SEO"}
MAX_AXIS_PCT = 118  # a 100% bar still needs room for its label, but never show 140%


# --------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------
def _names(table):
    return [DISPLAY_NAMES.get(g, g) for g in table["group"]]


def _customdata(table):
    return [
        [g, int(n), int(f), float(r) * 100]
        for g, n, f, r in zip(_names(table), table["orders"], table["frauds"], table["fraud_rate"])
    ]


def _title(title, overall):
    """Chart title plus a one-line key for the dashed line (no text on the plot itself)."""
    return f"{title}<br><sup>dashed line = overall fraud rate ({overall:.1%})</sup>"


_HOVER = (
    "<b>%{customdata[0]}</b><br>"
    "Fraud rate: %{customdata[3]:.1f}%<br>"
    "Orders: %{customdata[1]:,}<br>"
    "Frauds: %{customdata[2]:,}<extra></extra>"
)


def rate_bar(table, title, overall, *, axis_title="", horizontal=False):
    """Bars = fraud rate. Each bar is labelled 'rate (n=orders)'."""
    rate_pct = table["fraud_rate"] * 100
    labels = [f"{r:.1f}% (n={n:,})" for r, n in zip(rate_pct, table["orders"])]
    colors = [BAR_LIGHT if low else BAR for low in table["low_n"]]
    top = min(max(float(rate_pct.max()), overall * 100) * 1.4, MAX_AXIS_PCT)
    names = _names(table)

    common = dict(
        text=labels,
        textposition="outside",
        cliponaxis=False,
        marker_color=colors,
        customdata=_customdata(table),
        hovertemplate=_HOVER,
    )
    if horizontal:
        fig = go.Figure(go.Bar(x=rate_pct, y=names, orientation="h", **common))
    else:
        fig = go.Figure(go.Bar(x=names, y=rate_pct, **common))

    ref = dict(line=dict(dash="dash", color=GREY, width=1), layer="below")
    if horizontal:
        fig.update_xaxes(range=[0, top], title="Fraud rate (%)")
        fig.update_yaxes(autorange="reversed", title=axis_title)
        fig.add_shape(
            type="line",
            x0=overall * 100,
            x1=overall * 100,
            y0=0,
            y1=1,
            xref="x",
            yref="paper",
            **ref,
        )
        height = 140 + 32 * len(table)
    else:
        fig.update_yaxes(range=[0, top], title="Fraud rate (%)")
        fig.update_xaxes(title=axis_title)
        fig.add_shape(
            type="line",
            x0=0,
            x1=1,
            y0=overall * 100,
            y1=overall * 100,
            xref="paper",
            yref="y",
            **ref,
        )
        height = 380
    fig.update_layout(
        template="plotly_white",
        title=_title(title, overall),
        height=height,
        showlegend=False,
        margin=dict(l=70, r=40, t=90, b=60),
    )
    return fig


def rate_and_volume(table, title, overall, *, axis_title=""):
    """Top panel = fraud rate, bottom panel = order count, same x axis."""
    rate_pct = table["fraud_rate"] * 100
    fig = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        row_heights=[0.6, 0.4],
        vertical_spacing=0.08,
        subplot_titles=("Fraud rate (%)", "Orders"),
    )
    fig.add_trace(
        go.Scatter(
            x=table["group"],
            y=rate_pct,
            mode="lines+markers",
            line=dict(color=LINE),
            marker=dict(size=8, color=[LINE_LIGHT if low else LINE for low in table["low_n"]]),
            customdata=_customdata(table),
            hovertemplate=_HOVER,
        ),
        row=1,
        col=1,
    )
    fig.add_shape(
        type="line",
        x0=0,
        x1=1,
        y0=overall * 100,
        y1=overall * 100,
        xref="x domain",
        yref="y",
        line=dict(dash="dash", color=GREY, width=1),
        layer="below",
    )
    fig.add_trace(
        go.Bar(
            x=table["group"],
            y=table["orders"],
            marker_color=[BAR_LIGHT if low else BAR for low in table["low_n"]],
            customdata=_customdata(table),
            hovertemplate=_HOVER,
        ),
        row=2,
        col=1,
    )
    fig.update_xaxes(title=axis_title, row=2, col=1)
    fig.update_xaxes(type="category", dtick=1)  # show every label (month chart skipped every other one)
    fig.update_yaxes(rangemode="tozero", row=1, col=1)
    fig.update_layout(
        template="plotly_white",
        title=_title(title, overall),
        height=520,
        showlegend=False,
        margin=dict(l=70, r=40, t=115, b=60),
    )
    return fig


# --------------------------------------------------------------------------
# HTML
# --------------------------------------------------------------------------
class _Embed:
    """Include plotly.js once (first figure only)."""

    def __init__(self, offline: bool):
        self.mode = True if offline else "cdn"

    def __call__(self, fig) -> str:
        out = fig.to_html(full_html=False, include_plotlyjs=self.mode, config={"displaylogo": False})
        self.mode = False
        return out


_CSS = """
body{font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;margin:0;background:#f8f9fa;color:#212529}
.wrap{max-width:1100px;margin:0 auto;padding:24px 20px 60px}
h1{margin:0 0 4px;font-size:28px}
.badge{display:inline-block;background:#FFF3BF;color:#664D03;border:1px solid #FFE066;border-radius:6px;
  padding:2px 10px;font-size:13px;font-weight:600;margin-bottom:10px}
.lead{color:#495057;margin:0 0 20px;max-width:820px}
.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin:18px 0 26px}
.kpi{background:#fff;border:1px solid #dee2e6;border-radius:10px;padding:14px 16px}
.kpi .v{font-size:24px;font-weight:700}
.kpi .v.small{font-size:18px;padding-top:4px}
.kpi .l{font-size:13px;color:#6c757d;margin-top:2px}
section{margin:34px 0}
h2{font-size:21px;margin:0 0 4px}
.blurb{color:#495057;margin:0 0 12px;max-width:820px}
.card{background:#fff;border:1px solid #dee2e6;border-radius:10px;padding:6px;margin-bottom:14px}
.notes{background:#fff;border:1px solid #dee2e6;border-left:4px solid #3B5BDB;border-radius:10px;padding:12px 20px}
.notes li{margin:6px 0}
.pending{background:#fff;border:1px dashed #adb5bd;border-radius:10px;padding:14px 18px;color:#495057}
"""


def _kpi(value, label, small=False):
    cls = "v small" if small else "v"
    return f'<div class="kpi"><div class="{cls}">{html.escape(str(value))}</div><div class="l">{html.escape(label)}</div></div>'


def _section(title, blurb, figs, embed):
    cards = "".join(f'<div class="card">{embed(f)}</div>' for f in figs)
    return f"<section><h2>{html.escape(title)}</h2><p class=\"blurb\">{html.escape(blurb)}</p>{cards}</section>"


# --------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------
def build(df, out_dir: Path, source_name: str, offline: bool = False) -> Path:
    info = an.overview(df)
    overall = info["fraud_rate"]
    is_merged = "country" in df.columns
    embed = _Embed(offline)
    tables = {}
    sections = []

    def add(name, table):
        tables[name] = table
        return table

    # 1. Who and where from
    figs = [
        rate_bar(add("browser", an.by_category(df, "browser")), "Fraud rate by browser", overall, axis_title="Browser"),
        rate_bar(add("source", an.by_category(df, "source")), "Fraud rate by traffic source", overall, axis_title="Source"),
        rate_bar(add("sex", an.by_category(df, "sex")), "Fraud rate by sex", overall, axis_title="Sex"),
    ]
    sections.append(("Customer and channel", "Fraud rate and order count for each browser, traffic source and sex.", figs))

    # 2. Age and value
    figs = [
        rate_bar(add("age", an.by_age(df)), "Fraud rate by age band", overall, axis_title="Age"),
        rate_bar(
            add("purchase_value", an.by_purchase_value(df)),
            "Fraud rate by purchase value (equal-sized bands)",
            overall,
            axis_title="Purchase value",
        ),
    ]
    sections.append(("Age and order value", "Purchase-value bands hold roughly the same number of orders each, so the rates are comparable.", figs))

    # 3. Timing
    last = info["last_purchase"]
    month_note = f" Data ends on {last:%Y-%m-%d}, so the final month is partial." if last is not None else ""
    figs = [
        rate_bar(add("signup_gap", an.by_signup_gap(df)), "Fraud rate by time from signup to purchase", overall, axis_title="Signup to purchase"),
        rate_and_volume(add("hour", an.by_hour(df)), "By hour of purchase (UTC)", overall, axis_title="Hour"),
        rate_and_volume(add("month", an.by_month(df)), "By purchase month", overall, axis_title="Month"),
    ]
    sections.append(("Timing", "How quickly after signup the order was placed, and when orders happen." + month_note, figs))

    # 4. Devices
    figs = [
        rate_bar(
            add("device_sharing", an.by_device_sharing(df)),
            "Fraud rate by number of users on the same device",
            overall,
            axis_title="Users sharing the device",
        )
    ]
    sections.append(
        (
            "Shared devices",
            "Counted over the whole dataset, so this is a historical view only. It is not a point-in-time feature.",
            figs,
        )
    )

    # 5. IP and country (merged file only)
    pending_ip = None
    if is_merged:
        figs = [
            rate_bar(add("country", an.by_country(df)), "Fraud rate by country (top 15 by orders)", overall, axis_title="Country", horizontal=True)
        ]
        if "hosting" in df.columns:
            figs.append(rate_bar(add("hosting", an.by_flag(df, "hosting")), "Fraud rate by hosting/datacenter IP", overall, axis_title="Hosting IP"))
        if "proxy" in df.columns:
            figs.append(rate_bar(add("proxy", an.by_flag(df, "proxy")), "Fraud rate by proxy IP", overall, axis_title="Proxy IP"))
        sections.append(
            (
                "IP geolocation",
                "Country comes from the ip-api lookup. 'Unknown' means the lookup returned no country for that IP.",
                figs,
            )
        )
        if "cpi_score" in df.columns:
            sections.append(
                (
                    "Country corruption index (CPI)",
                    "Higher CPI score means a cleaner country. Scores are scraped from Wikipedia.",
                    [rate_bar(add("cpi", an.by_cpi(df)), "Fraud rate by CPI band", overall, axis_title="CPI score")],
                )
            )
    else:
        pending_ip = "Country, proxy/hosting and CPI charts appear when the input is transactions_merged.csv."

    # ---- assemble
    body = "".join(_section(t, b, f, embed) for t, b, f in sections)
    if pending_ip:
        body += f'<section><h2>IP geolocation and CPI</h2><div class="pending">{html.escape(pending_ip)}</div></section>'

    kpis = [
        _kpi(f"{info['orders']:,}", "orders"),
        _kpi(f"{info['frauds']:,}", "fraud orders"),
        _kpi(f"{overall:.2%}", "overall fraud rate"),
        _kpi(f"{info['first_purchase']:%Y-%m-%d} → {last:%Y-%m-%d}", "purchase dates", small=True),
    ]
    if info["country_rows"] is not None:
        kpis.append(_kpi(f"{info['country_rows'] / info['orders']:.1%}", f"orders with a country ({info['country_rows']:,})"))
    if info["cpi_rows"] is not None:
        kpis.append(_kpi(f"{info['cpi_rows'] / info['orders']:.1%}", f"orders with a CPI score ({info['cpi_rows']:,})"))

    notes = [
        "This is a descriptive analysis of historical transactions. It shows what happened, not how a model performs, and it does not show causes.",
        f"Every rate is shown with its order count. Groups with fewer than {an.MIN_ORDERS} orders are drawn in a lighter colour; read their rates with care.",
        "Raw user, device and IP values are used only to group orders. Nothing here is a model input.",
    ]
    if info["bad_timestamps"]:
        notes.append(f"{info['bad_timestamps']:,} timestamp values could not be parsed; those orders are left out of the timing charts.")
    if is_merged:
        notes.append(
            "IP addresses are from around 2015 but were geolocated in 2026, and CPI scores are from 2026 while the purchases are from 2015. Country and CPI results are approximate."
        )
    notes_html = "".join(f"<li>{html.escape(n)}</li>" for n in notes)

    page = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Fraud screening: historical analysis</title>
<style>{_CSS}</style></head>
<body><div class="wrap">
<div class="badge">Historical analysis</div>
<h1>Fraud screening: historical analysis</h1>
<p class="lead">E-commerce purchases from 2015 (Kaggle Fraud_Data.csv). Source file: {html.escape(source_name)}.
Model results are added in T6.1, after modeling.</p>
<div class="kpis">{''.join(kpis)}</div>
{body}
<section><h2>How to read this page</h2><ul class="notes">{notes_html}</ul></section>
</div></body></html>"""

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "tables").mkdir(exist_ok=True)
    for name, table in tables.items():
        table.to_csv(out_dir / "tables" / f"{name}.csv", index=False)
    out_path = out_dir / "historical_dashboard.html"
    out_path.write_text(page, encoding="utf-8")
    return out_path


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", type=Path, help="transactions_merged.csv or transactions_clean.csv")
    p.add_argument("--output-dir", type=Path, default=OUT_DIR)
    p.add_argument("--offline", action="store_true", help="embed plotly.js in the HTML")
    args = p.parse_args()

    src = args.input or next((c for c in (MERGED_CSV, CLEAN_CSV) if c.exists()), None)
    if src is None or not Path(src).exists():
        raise SystemExit(f"No input found. Expected {MERGED_CSV} or {CLEAN_CSV}.")

    df = an.load_transactions(src)
    out = build(df, args.output_dir, Path(src).name, offline=args.offline)
    print(f"Read {len(df):,} rows from {src}")
    print(f"Dashboard: {out}")
    print(f"Tables:    {out.parent / 'tables'}")


if __name__ == "__main__":
    main()