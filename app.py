from __future__ import annotations

import io
import json
import re
import zipfile
from typing import Dict, List, Sequence

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from swat_utils import (
    align_observed,
    annual_peak_reduction,
    common_columns,
    compile_series,
    dataframe_csv_bytes,
    detect_date_column,
    detect_spatial_column,
    duration_curve,
    event_peak_reduction,
    load_observed,
    load_scenario_files,
    metrics_table,
    numeric_common_columns,
    plotly_html_bytes,
    prepare_observed,
    seasonal_subset,
    yearwise_metrics,
)


# -----------------------------------------------------------------------------
# Page configuration and visual style
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="SWAT BMP & Scenario Analyzer",
    page_icon="🌊",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
<style>
    .block-container {padding-top: 1.25rem; padding-bottom: 2.5rem; max-width: 1500px;}
    [data-testid="stSidebar"] {background: #f5f8fb;}
    [data-testid="stMetric"] {
        background: white;
        border: 1px solid #e4eaf0;
        border-radius: 14px;
        padding: 14px 16px;
        box-shadow: 0 2px 10px rgba(31, 50, 81, 0.05);
    }
    div[data-testid="stMetricValue"] {font-size: 1.35rem;}
    .hero {
        padding: 1.3rem 1.5rem;
        border-radius: 18px;
        background: linear-gradient(120deg, #083b66 0%, #0b6e75 55%, #2b8c7e 100%);
        color: white;
        margin-bottom: 1rem;
        box-shadow: 0 8px 28px rgba(20, 65, 91, 0.15);
    }
    .hero h1 {margin: 0 0 .25rem 0; font-size: 2rem; color: white;}
    .hero p {margin: 0; opacity: .92; font-size: 1rem;}
    .soft-card {
        padding: .85rem 1rem;
        border: 1px solid #e2e9ef;
        border-radius: 14px;
        background: #fbfdff;
        margin-bottom: .75rem;
    }
    .badge {
        display:inline-block;
        padding:.18rem .55rem;
        margin-right:.35rem;
        border-radius:999px;
        font-size:.78rem;
        font-weight:600;
        color:#0b5963;
        background:#e7f6f4;
        border:1px solid #c7ebe7;
    }
    h2, h3 {color: #17324d;}
    div[data-baseweb="tab-list"] {gap: 4px;}
    button[data-baseweb="tab"] {border-radius: 10px 10px 0 0;}
</style>
""",
    unsafe_allow_html=True,
)

MONTHS = {
    1: "Jan", 2: "Feb", 3: "Mar", 4: "Apr", 5: "May", 6: "Jun",
    7: "Jul", 8: "Aug", 9: "Sep", 10: "Oct", 11: "Nov", 12: "Dec",
}


# -----------------------------------------------------------------------------
# Helpers
# -----------------------------------------------------------------------------
def csv_download(label: str, df: pd.DataFrame, filename: str, key: str):
    st.download_button(label, dataframe_csv_bytes(df), filename, "text/csv", key=key)


def fig_download(label: str, fig, filename: str, key: str):
    st.download_button(label, plotly_html_bytes(fig), filename, "text/html", key=key)


def make_export_zip(files: Dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
    return buf.getvalue()


def safe_path_name(value: str) -> str:
    value = re.sub(r"[^A-Za-z0-9._+-]+", "_", str(value)).strip("_")
    return value or "scenario"


def format_date_value(value) -> str:
    """Streamlit metric accepts str/int/float, not datetime.date on some versions."""
    if value is None or pd.isna(value):
        return "–"
    return pd.Timestamp(value).strftime("%d %b %Y")


def normalized_name(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", str(value).lower())


def detect_cnminus2_reference(scenarios: Sequence[str]) -> int:
    """Prefer a CN−2/CNminus2 scenario as the global base."""
    for i, name in enumerate(scenarios):
        n = normalized_name(name)
        if "cnminus2" in n or "cnminus02" in n:
            return i
    # Less strict fallback for labels such as CN-2 after punctuation removal.
    for i, name in enumerate(scenarios):
        raw = str(name).lower().replace("−", "-")
        if re.search(r"cn\s*[-_]\s*2", raw):
            return i
    return 0


def looks_like_baseline(name: str) -> bool:
    n = normalized_name(name)
    return any(token in n for token in ["uncalib", "calibrated", "base", "cnminus2", "cn2"])


def metric_format(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in ["NSE", "KGE", "R2", "PBIAS_pct", "RMSE", "MAE", "RSR"]:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce").round(3)
    return out


def line_fig(
    data: pd.DataFrame,
    y_cols: List[str],
    title: str,
    unit: str = "",
    reference: str | None = None,
    observed: str | None = None,
):
    fig = go.Figure()
    for c in y_cols:
        if c not in data.columns:
            continue
        width = 3.2 if c == reference else (2.8 if c == observed else 1.8)
        dash = "solid"
        opacity = 1.0 if c in {reference, observed} else 0.88
        fig.add_trace(
            go.Scatter(
                x=data["Date"], y=data[c], mode="lines", name=c,
                line=dict(width=width, dash=dash), opacity=opacity,
            )
        )
    fig.update_layout(
        title=title,
        xaxis_title="Date",
        yaxis_title=f"{unit}" if unit else "Value",
        hovermode="x unified",
        legend_title_text="Scenario",
        template="plotly_white",
        height=520,
        margin=dict(l=30, r=20, t=65, b=35),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
    )
    return fig


def batch_yearwise_zip(
    season: pd.DataFrame,
    reference: str,
    scenarios: Sequence[str],
    years: Sequence[int],
    unit: str,
) -> bytes:
    files: Dict[str, bytes] = {}
    for scenario in scenarios:
        safe_s = safe_path_name(scenario)
        for year in years:
            g = season[season["Date"].dt.year == int(year)]
            if g.empty:
                continue
            fig = line_fig(
                g,
                [reference, scenario],
                f"{reference} vs {scenario} — {int(year)}",
                unit,
                reference=reference,
            )
            files[f"{safe_s}/{safe_s}_vs_reference_{int(year)}.html"] = plotly_html_bytes(fig)
    return make_export_zip(files)


def best_candidate_from_metrics(df: pd.DataFrame) -> str | None:
    if df is None or df.empty:
        return None
    rank = df.copy()
    score = pd.Series(0.0, index=rank.index)
    used = 0
    for col, ascending in [
        ("NSE", False), ("KGE", False), ("R2", False),
        ("RMSE", True), ("MAE", True), ("RSR", True),
    ]:
        if col in rank and rank[col].notna().any():
            score += rank[col].rank(ascending=ascending, na_option="bottom")
            used += 1
    if "PBIAS_pct" in rank and rank["PBIAS_pct"].notna().any():
        score += rank["PBIAS_pct"].abs().rank(ascending=True, na_option="bottom")
        used += 1
    if not used:
        return None
    rank["_score"] = score
    return str(rank.sort_values("_score").iloc[0]["Scenario"])


# -----------------------------------------------------------------------------
# Header
# -----------------------------------------------------------------------------
st.markdown(
    """
<div class="hero">
  <h1>🌊 SWAT BMP & Scenario Analyzer</h1>
  <p>Extract SWAT outputs, use CN−2 or any selected scenario as the baseline, compare BMPs, quantify flood or sediment-load reduction, and optionally calibrate/validate against observations.</p>
</div>
""",
    unsafe_allow_html=True,
)

st.markdown(
    '<span class="badge">Flow</span><span class="badge">Sediment</span><span class="badge">Any basin / reach / sub-basin</span><span class="badge">Downloadable results</span>',
    unsafe_allow_html=True,
)

# -----------------------------------------------------------------------------
# Sidebar — upload and extraction
# -----------------------------------------------------------------------------
st.sidebar.title("Analysis setup")
st.sidebar.caption("Upload → extract → choose baseline → analyze BMPs")

st.sidebar.subheader("1 · SWAT simulation files")
uploads = st.sidebar.file_uploader(
    "Scenario CSVs or ZIP archive",
    type=["csv", "zip"],
    accept_multiple_files=True,
    help="Upload individual scenario CSVs or a ZIP containing CSV files. Each CSV is treated as one scenario.",
)

if not uploads:
    st.info("Upload one or more SWAT scenario CSV files, or a ZIP archive containing them, to begin.")
    with st.expander("What the app can do", expanded=True):
        st.markdown(
            """
- Extract a selected **SUB / REACH / HRU / basin** and output variable from every scenario.
- Compile all scenarios into a single date-sorted CSV.
- Use **CN−2 as the baseline by default** when a matching scenario is found.
- Create seasonal and year-wise baseline-vs-BMP plots.
- Calculate annual/seasonal peak reduction, event/POT reduction, ranking plots, and duration curves.
- Run the same workflow for **sediment** (`SED_OUTtons`) or another numeric SWAT output.
- Optionally enable observed-data calibration and validation.
            """
        )
    st.stop()

try:
    frames = load_scenario_files(uploads)
except Exception as exc:
    st.error(f"Could not read the uploaded simulation files: {exc}")
    st.stop()

if not frames:
    st.error("No CSV files were found in the upload.")
    st.stop()

common = common_columns(frames)
numeric_cols = numeric_common_columns(frames)
st.sidebar.success(f"{len(frames)} scenario file(s) loaded")

with st.sidebar.expander("Rename scenarios", expanded=False):
    scenario_editor = pd.DataFrame({"Original": list(frames.keys()), "Display name": list(frames.keys())})
    scenario_editor = st.data_editor(
        scenario_editor,
        hide_index=True,
        disabled=["Original"],
        use_container_width=True,
        key="scenario_names_editor",
    )
scenario_names = dict(zip(scenario_editor["Original"], scenario_editor["Display name"]))

st.sidebar.subheader("2 · Extract time series")
spatial_guess = detect_spatial_column(common)
spatial_options = ["<none / already one spatial unit>"] + common
spatial_default = spatial_options.index(spatial_guess) if spatial_guess in spatial_options else 0
spatial_col_choice = st.sidebar.selectbox("Spatial ID field", spatial_options, index=spatial_default)
spatial_col = None if spatial_col_choice.startswith("<none") else spatial_col_choice

spatial_value = None
if spatial_col:
    vals = []
    for frame in frames.values():
        vals.extend(frame[spatial_col].dropna().unique().tolist())
    vals = pd.Series(vals).drop_duplicates().tolist()
    try:
        vals = sorted(vals, key=float)
    except Exception:
        vals = sorted(vals, key=str)
    spatial_value = st.sidebar.selectbox("Spatial ID value", vals)

variable_candidates = [c for c in numeric_cols if c not in {spatial_col, "YYYYMMDD", "YEAR", "Mon", "DAY"}]
if not variable_candidates:
    st.error("No numeric SWAT output variable common to all uploaded scenarios was found.")
    st.stop()

preferred_vars = ["FLOW_OUTcms", "SED_OUTtons", "FLOW_INcms", "SED_INtons"]
var_default = next((variable_candidates.index(v) for v in preferred_vars if v in variable_candidates), 0)
variable = st.sidebar.selectbox("Output variable", variable_candidates, index=var_default)
unit_default = "m³/s" if "FLOW" in variable.upper() else ("t" if "SED" in variable.upper() else "")
unit = st.sidebar.text_input("Display unit", value=unit_default)

with st.sidebar.expander("Date mapping", expanded=False):
    date_guess = detect_date_column(common)
    date_opts = ["<construct from YEAR/MON/DAY>"] + common
    date_default = date_opts.index(date_guess) if date_guess in date_opts else 0
    date_choice = st.selectbox("Date field", date_opts, index=date_default)

    if date_choice.startswith("<construct"):
        year_candidates = [c for c in common if str(c).lower() in ["year", "iyear"]]
        mon_candidates = [c for c in common if str(c).lower() in ["mon", "month"]]
        day_candidates = [c for c in common if str(c).lower() in ["day", "iday"]]
        if not (year_candidates and mon_candidates and day_candidates):
            st.error("YEAR/MONTH/DAY fields were not automatically found.")
            st.stop()
        year_col = st.selectbox("Year field", year_candidates)
        month_col = st.selectbox("Month field", mon_candidates)
        day_col = st.selectbox("Day field", day_candidates)
        date_col = None
    else:
        date_col = date_choice
        year_col = month_col = day_col = None

    duplicate_rule = st.selectbox("Duplicate-date handling", ["mean", "sum", "first"], index=0)

try:
    compiled = compile_series(
        frames,
        variable=variable,
        spatial_col=spatial_col,
        spatial_value=spatial_value,
        date_col=date_col,
        year_col=year_col,
        month_col=month_col,
        day_col=day_col,
        scenario_names=scenario_names,
        duplicate_rule=duplicate_rule,
    )
except Exception as exc:
    st.error(f"Extraction failed: {exc}")
    st.stop()

scenario_cols = [c for c in compiled.columns if c != "Date"]
if not scenario_cols:
    st.error("No scenario time series could be compiled.")
    st.stop()
if len(set(scenario_cols)) != len(scenario_cols):
    st.error("Scenario display names must be unique. Please rename duplicates in the sidebar.")
    st.stop()

# -----------------------------------------------------------------------------
# Global baseline and analysis defaults
# -----------------------------------------------------------------------------
st.sidebar.subheader("3 · Baseline & BMPs")
ref_index = detect_cnminus2_reference(scenario_cols)
reference = st.sidebar.selectbox(
    "Reference / base scenario",
    scenario_cols,
    index=ref_index,
    help="A CNminus2/CN−2 scenario is selected automatically when detected. You can change it at any time.",
)

candidate_scenarios = [c for c in scenario_cols if c != reference]
default_bmps = [c for c in candidate_scenarios if not looks_like_baseline(c)]
if not default_bmps:
    default_bmps = candidate_scenarios
selected_bmps = st.sidebar.multiselect(
    "BMP / scenarios to compare",
    candidate_scenarios,
    default=default_bmps,
    help="Other baseline/calibration runs are intentionally not preselected as BMPs.",
)

analysis_months = st.sidebar.multiselect(
    "Analysis months",
    list(MONTHS.keys()),
    default=[6, 7, 8, 9],
    format_func=lambda m: f"{m:02d} · {MONTHS[m]}",
    help="Default is June–September monsoon. Change this for another season or application.",
)

enable_calval = st.sidebar.toggle(
    "Enable observed calibration / validation",
    value=False,
    help="Optional. The BMP workflow does not depend on observed data when you already have a calibrated reference such as CN−2.",
)

# -----------------------------------------------------------------------------
# Common export state
# -----------------------------------------------------------------------------
export_files: Dict[str, bytes] = {
    f"compiled/{safe_path_name(variable)}_compiled.csv": dataframe_csv_bytes(compiled),
}

# -----------------------------------------------------------------------------
# Main navigation
# -----------------------------------------------------------------------------
tab_labels = [
    "Overview & Data",
    "Seasonal BMP Plots",
    "Peak / Event Reduction",
    "Duration Curves",
]
if enable_calval:
    tab_labels.append("Optional Calibration / Validation")
tab_labels.append("Download Package")
tabs = st.tabs(tab_labels)

idx = 0
tab_overview = tabs[idx]; idx += 1
tab_season = tabs[idx]; idx += 1
tab_peaks = tabs[idx]; idx += 1
tab_duration = tabs[idx]; idx += 1
tab_calval = None
if enable_calval:
    tab_calval = tabs[idx]; idx += 1
tab_export = tabs[idx]

# -----------------------------------------------------------------------------
# Overview / data tab
# -----------------------------------------------------------------------------
with tab_overview:
    st.subheader("Compiled SWAT analysis dataset")
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Scenarios", str(len(scenario_cols)))
    c2.metric("Records", f"{len(compiled):,}")
    c3.metric("Start", format_date_value(compiled["Date"].min() if len(compiled) else None))
    c4.metric("End", format_date_value(compiled["Date"].max() if len(compiled) else None))
    c5.metric("Active baseline", reference)

    st.markdown(
        f"""
<div class="soft-card">
<b>Current analysis:</b> <code>{variable}</code>{f' ({unit})' if unit else ''} ·
<b>Reference:</b> {reference} ·
<b>Season:</b> {', '.join(MONTHS[m] for m in analysis_months) if analysis_months else 'All months'}
</div>
""",
        unsafe_allow_html=True,
    )

    with st.expander("Preview compiled data", expanded=True):
        st.dataframe(compiled, use_container_width=True, height=360)
        csv_download("⬇️ Download compiled CSV", compiled, f"compiled_{safe_path_name(variable)}.csv", "dl_compiled")

    fig_all = line_fig(compiled, scenario_cols, f"All scenarios — {variable}", unit, reference=reference)
    st.plotly_chart(fig_all, use_container_width=True)
    fig_download("⬇️ Download all-scenario plot (HTML)", fig_all, f"all_scenarios_{safe_path_name(variable)}.html", "dl_allfig")
    export_files[f"figures/all_scenarios_{safe_path_name(variable)}.html"] = plotly_html_bytes(fig_all)

    if detect_cnminus2_reference(scenario_cols) == scenario_cols.index(reference) and "cnminus2" in normalized_name(reference):
        st.success(f"CN−2 baseline detected and selected: **{reference}**")
    else:
        st.info(f"Active reference scenario: **{reference}**")

# -----------------------------------------------------------------------------
# Seasonal / year-wise BMP plots
# -----------------------------------------------------------------------------
with tab_season:
    st.subheader("Seasonal and year-wise BMP comparison")
    if not analysis_months:
        st.warning("Select at least one analysis month in the sidebar.")
    elif not selected_bmps:
        st.warning("Select at least one BMP/scenario in the sidebar.")
    else:
        season = seasonal_subset(compiled, analysis_months)
        years = sorted(int(y) for y in season["Date"].dt.year.dropna().unique())
        if not years:
            st.warning("No data are available for the selected months.")
        else:
            a, b, c = st.columns([1.2, 1.2, 2.3])
            start_year = a.selectbox("Start year", years, index=0, key="season_start")
            valid_end_years = [y for y in years if y >= start_year]
            end_year = b.selectbox("End year", valid_end_years, index=len(valid_end_years)-1, key="season_end")
            active_years = [y for y in years if start_year <= y <= end_year]
            view_year = c.select_slider("Preview a year", options=active_years, value=active_years[-1], key="season_view_year")

            view_scenario = st.selectbox(
                "BMP/scenario to preview against the baseline",
                selected_bmps,
                index=0,
                key="season_view_scenario",
            )
            gy = season[season["Date"].dt.year == int(view_year)]
            fig_pair = line_fig(
                gy,
                [reference, view_scenario],
                f"{reference} vs {view_scenario} — {', '.join(MONTHS[m] for m in analysis_months)} {view_year}",
                unit,
                reference=reference,
            )
            st.plotly_chart(fig_pair, use_container_width=True)
            fig_download(
                "⬇️ Download displayed year plot (HTML)",
                fig_pair,
                f"{safe_path_name(view_scenario)}_vs_{safe_path_name(reference)}_{view_year}.html",
                "dl_season_pair",
            )
            export_files[f"seasonal/preview_{safe_path_name(view_scenario)}_{view_year}.html"] = plotly_html_bytes(fig_pair)

            st.markdown("#### Compare all selected BMPs in one seasonal plot")
            plot_span = season[season["Date"].dt.year.between(start_year, end_year)]
            fig_multi = line_fig(
                plot_span,
                [reference] + selected_bmps,
                f"Seasonal comparison ({start_year}–{end_year})",
                unit,
                reference=reference,
            )
            st.plotly_chart(fig_multi, use_container_width=True)
            export_files["seasonal/selected_bmps_all_years.html"] = plotly_html_bytes(fig_multi)

            st.markdown("#### Batch year-wise baseline-vs-BMP plots")
            st.caption("This prepares every selected BMP × every selected year as interactive HTML plots without filling the screen with hundreds of charts.")
            if st.button("Prepare year-wise plot ZIP", type="primary", key="prepare_yearwise_zip"):
                with st.spinner("Preparing year-wise plot archive..."):
                    st.session_state["yearwise_plot_zip"] = batch_yearwise_zip(
                        season, reference, selected_bmps, active_years, unit
                    )
                    st.session_state["yearwise_plot_zip_name"] = (
                        f"{safe_path_name(reference)}_vs_BMP_yearwise_{start_year}_{end_year}.zip"
                    )
            if "yearwise_plot_zip" in st.session_state:
                st.download_button(
                    "⬇️ Download all year-wise BMP plots",
                    st.session_state["yearwise_plot_zip"],
                    file_name=st.session_state.get("yearwise_plot_zip_name", "yearwise_BMP_plots.zip"),
                    mime="application/zip",
                    key="dl_yearwise_zip",
                )

# -----------------------------------------------------------------------------
# Peak / event reduction tab
# -----------------------------------------------------------------------------
with tab_peaks:
    st.subheader("Peak / event reduction relative to the baseline")
    st.caption(f"Reference scenario: **{reference}**")

    if not analysis_months:
        st.warning("Select at least one analysis month in the sidebar.")
    elif not selected_bmps:
        st.warning("Select at least one BMP/scenario in the sidebar.")
    else:
        detail, summary = annual_peak_reduction(compiled, reference, selected_bmps, analysis_months)
        export_files["reduction/yearwise_peak_reduction.csv"] = dataframe_csv_bytes(detail)
        export_files["reduction/peak_reduction_summary.csv"] = dataframe_csv_bytes(summary)

        if summary.empty:
            st.info("No annual/seasonal peaks could be calculated for the current selection.")
        else:
            best_row = summary.iloc[0]
            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Best BMP / scenario", str(best_row["Scenario"]))
            k2.metric("Mean peak reduction", f"{best_row['Mean_peak_reduction_pct']:.2f}%")
            k3.metric("Maximum reduction", f"{best_row['Maximum_peak_reduction_pct']:.2f}%")
            k4.metric("Positive-reduction years", f"{int(best_row['Years_positive_reduction'])}/{int(best_row['Total_years'])}")

            st.markdown("#### Combined reduction table")
            st.dataframe(summary.round(3), use_container_width=True)
            d1, d2 = st.columns(2)
            with d1:
                csv_download("⬇️ Download reduction summary", summary, "peak_reduction_summary.csv", "dl_peak_summary")
            with d2:
                csv_download("⬇️ Download year-wise reduction table", detail, "yearwise_peak_reduction.csv", "dl_peak_detail")

            bar = px.bar(
                summary.sort_values("Mean_peak_reduction_pct"),
                x="Mean_peak_reduction_pct",
                y="Scenario",
                orientation="h",
                title=f"Mean seasonal peak reduction relative to {reference}",
                labels={"Mean_peak_reduction_pct": "Mean peak reduction (%)"},
                template="plotly_white",
            )
            bar.add_vline(x=0, line_width=1)
            bar.update_layout(height=max(430, 46 * len(summary)))
            st.plotly_chart(bar, use_container_width=True)
            fig_download("⬇️ Download reduction bar plot (HTML)", bar, "peak_reduction_bar.html", "dl_peak_bar")
            export_files["reduction/peak_reduction_bar.html"] = plotly_html_bytes(bar)

            # Year-wise trend
            top_n = st.slider("Number of top BMPs in year-wise trend", 1, min(8, len(summary)), min(5, len(summary)), key="top_n_trend")
            top_names = summary.head(top_n)["Scenario"].tolist()
            trend = detail[detail["Scenario"].isin(top_names)]
            trend_fig = px.line(
                trend,
                x="Year",
                y="Peak_reduction_pct",
                color="Scenario",
                markers=True,
                title="Year-wise seasonal peak reduction",
                labels={"Peak_reduction_pct": "Peak reduction (%)"},
                template="plotly_white",
            )
            trend_fig.add_hline(y=0, line_width=1)
            st.plotly_chart(trend_fig, use_container_width=True)
            export_files["reduction/yearwise_peak_reduction_top.html"] = plotly_html_bytes(trend_fig)

            # Heatmap
            heat = detail.pivot(index="Scenario", columns="Year", values="Peak_reduction_pct")
            if not heat.empty:
                heat_fig = px.imshow(
                    heat,
                    aspect="auto",
                    text_auto=".1f",
                    title="Year-wise peak reduction heatmap (%)",
                    labels=dict(x="Year", y="Scenario", color="Reduction (%)"),
                )
                heat_fig.update_layout(height=max(430, 48 * len(heat)))
                st.plotly_chart(heat_fig, use_container_width=True)
                export_files["reduction/yearwise_peak_reduction_heatmap.html"] = plotly_html_bytes(heat_fig)

        st.divider()
        st.markdown("### Independent event / peaks-over-threshold analysis")
        season_ref = seasonal_subset(compiled, analysis_months)[reference].dropna()
        default_threshold = float(season_ref.quantile(0.95)) if len(season_ref) else 0.0
        p1, p2 = st.columns(2)
        threshold = p1.number_input(
            "Initial event threshold",
            min_value=0.0,
            value=max(0.0, round(default_threshold, 3)),
            step=max(1.0, default_threshold / 20 if default_threshold else 1.0),
            help="For discharge, this can be a flood threshold. For sediment, use an event-load threshold.",
        )
        separation = p2.number_input("Minimum peak separation (daily records)", min_value=1, value=7, step=1)
        threshold_text = st.text_input(
            "Thresholds for magnitude-dependent reduction (comma-separated)",
            value=f"{threshold:.0f},{threshold*1.5:.0f},{threshold*2:.0f}",
        )
        try:
            pot_thresholds = sorted({float(x.strip()) for x in threshold_text.split(",") if x.strip()})
        except ValueError:
            pot_thresholds = [threshold]
            st.warning("Invalid threshold list; using only the initial threshold.")

        events, pot = event_peak_reduction(
            compiled,
            reference,
            selected_bmps,
            threshold,
            int(separation),
            pot_thresholds,
            analysis_months,
        )
        if events.empty:
            st.info("No independent reference events exceed the selected threshold.")
        else:
            st.caption(f"Identified **{len(events)}** independent reference events.")
            st.dataframe(pot.round(3), use_container_width=True)
            e1, e2 = st.columns(2)
            with e1:
                csv_download("⬇️ Download event-wise table", events, "event_wise_peak_reduction.csv", "dl_events")
            with e2:
                csv_download("⬇️ Download POT summary", pot, "pot_threshold_summary.csv", "dl_pot")
            export_files["events/event_wise_peak_reduction.csv"] = dataframe_csv_bytes(events)
            export_files["events/pot_threshold_summary.csv"] = dataframe_csv_bytes(pot)

            pot_fig = px.line(
                pot,
                x="Reference_threshold",
                y="Mean_peak_reduction_pct",
                color="Scenario",
                markers=True,
                title="Mean reduction versus event-magnitude threshold",
                labels={"Reference_threshold": f"Reference threshold{f' ({unit})' if unit else ''}", "Mean_peak_reduction_pct": "Mean reduction (%)"},
                template="plotly_white",
            )
            pot_fig.add_hline(y=0, line_width=1)
            st.plotly_chart(pot_fig, use_container_width=True)
            export_files["events/reduction_vs_threshold.html"] = plotly_html_bytes(pot_fig)

# -----------------------------------------------------------------------------
# Duration curves
# -----------------------------------------------------------------------------
with tab_duration:
    st.subheader("Duration curves")
    defaults = [reference] + [c for c in selected_bmps[:4] if c != reference]
    dc_scenarios = st.multiselect(
        "Scenarios to include",
        scenario_cols,
        default=list(dict.fromkeys(defaults)),
        key="dc_scenarios",
    )
    use_selected_season = st.checkbox("Use the analysis-month filter", value=False, key="dc_month_filter")
    d = seasonal_subset(compiled, analysis_months) if use_selected_season and analysis_months else compiled

    if dc_scenarios:
        dc_fig = go.Figure()
        for scenario in dc_scenarios:
            curve = duration_curve(d[scenario])
            dc_fig.add_trace(go.Scatter(x=curve["Exceedance_pct"], y=curve["Value"], mode="lines", name=scenario))
        dc_fig.update_layout(
            title=f"Duration curve — {variable}",
            xaxis_title="Exceedance probability (%)",
            yaxis_title=f"{variable}{f' ({unit})' if unit else ''}",
            template="plotly_white",
            height=560,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        )
        if st.checkbox("Logarithmic Y axis", value=True, key="dc_log"):
            dc_fig.update_yaxes(type="log")
        st.plotly_chart(dc_fig, use_container_width=True)
        fig_download("⬇️ Download duration curve (HTML)", dc_fig, "duration_curve.html", "dl_duration")
        export_files["duration/duration_curve.html"] = plotly_html_bytes(dc_fig)

# -----------------------------------------------------------------------------
# Optional calibration / validation
# -----------------------------------------------------------------------------
if enable_calval and tab_calval is not None:
    with tab_calval:
        st.subheader("Optional observed-data calibration / validation")
        st.info(
            "This step is optional. If CN−2 is already your accepted calibrated baseline, you can disable this module in the sidebar and use the BMP analysis directly."
        )
        obs_upload = st.file_uploader(
            "Observed data (CSV / XLSX / XLS)",
            type=["csv", "xlsx", "xls"],
            key="obs_upload",
        )

        if not obs_upload:
            st.caption("Upload observed data only when you want statistical model evaluation.")
        else:
            try:
                obs_raw = load_observed(obs_upload)
            except Exception as exc:
                st.error(f"Could not read observed data: {exc}")
                obs_raw = None

            if obs_raw is not None:
                oc1, oc2 = st.columns(2)
                obs_date_guess = detect_date_column(obs_raw.columns) or obs_raw.columns[0]
                obs_date_col = oc1.selectbox(
                    "Observed date column",
                    list(obs_raw.columns),
                    index=list(obs_raw.columns).index(obs_date_guess),
                )
                obs_numeric = [
                    c for c in obs_raw.columns
                    if c != obs_date_col and pd.to_numeric(obs_raw[c], errors="coerce").notna().sum() > 0
                ]
                if not obs_numeric:
                    st.error("No numeric observed-value column was found.")
                else:
                    obs_value_col = oc2.selectbox("Observed value column", obs_numeric)
                    try:
                        observed = prepare_observed(obs_raw, obs_date_col, obs_value_col)
                        aligned = align_observed(compiled, observed)
                    except Exception as exc:
                        st.error(f"Observed-data preparation failed: {exc}")
                        aligned = pd.DataFrame()

                    if aligned.empty:
                        st.warning("No observed dates overlap the compiled SWAT dates.")
                    else:
                        st.success(
                            f"Matched {len(aligned):,} observed records from "
                            f"{format_date_value(aligned['Date'].min())} to {format_date_value(aligned['Date'].max())}."
                        )
                        csv_download("⬇️ Download observed + scenario data", aligned, "observed_aligned_scenarios.csv", "dl_aligned")
                        export_files["calibration/observed_aligned_scenarios.csv"] = dataframe_csv_bytes(aligned)

                        baseline_like = [c for c in scenario_cols if looks_like_baseline(c)]
                        if reference not in baseline_like:
                            baseline_like.append(reference)
                        eval_scenarios = st.multiselect(
                            "Scenarios to evaluate",
                            scenario_cols,
                            default=list(dict.fromkeys(baseline_like)) or [reference],
                            key="eval_scenarios",
                        )
                        pbias_label = st.radio(
                            "PBIAS sign convention",
                            ["Positive = simulation overestimation", "Positive = simulation underestimation"],
                            horizontal=True,
                        )
                        pbias_mode = "overestimation" if "overestimation" in pbias_label else "underestimation"

                        mode = st.radio(
                            "Evaluation mode",
                            ["Full observed period", "Calibration + validation split"],
                            horizontal=True,
                        )
                        years = sorted(int(y) for y in aligned["Date"].dt.year.unique())

                        if eval_scenarios and mode == "Full observed period":
                            full_metrics = metrics_table(aligned, eval_scenarios, None, None, pbias_mode)
                            full_y = yearwise_metrics(aligned, eval_scenarios, None, None, pbias_mode)
                            st.dataframe(metric_format(full_metrics), use_container_width=True)
                            csv_download("⬇️ Download full-period metrics", full_metrics, "full_period_metrics.csv", "dl_full_metrics")
                            csv_download("⬇️ Download year-wise metrics", full_y, "full_period_yearwise_metrics.csv", "dl_full_y")
                            export_files["calibration/full_period_metrics.csv"] = dataframe_csv_bytes(full_metrics)
                            export_files["calibration/full_period_yearwise_metrics.csv"] = dataframe_csv_bytes(full_y)
                            best = best_candidate_from_metrics(full_metrics)
                            if best:
                                st.success(f"Best statistical candidate for the selected observed period: **{best}**")

                        elif eval_scenarios and len(years) >= 2:
                            ca, cb = st.columns(2)
                            calib_start = ca.selectbox("Calibration start year", years, index=0)
                            calib_end_choices = [y for y in years if y >= calib_start]
                            default_cal_end_index = min(2, len(calib_end_choices) - 1)
                            calib_end = cb.selectbox("Calibration end year", calib_end_choices, index=default_cal_end_index)

                            valid_years = [y for y in years if y > calib_end]
                            if not valid_years:
                                st.warning("Select an earlier calibration end year to leave an independent validation period.")
                            else:
                                va, vb = st.columns(2)
                                valid_start = va.selectbox("Validation start year", valid_years, index=0)
                                valid_end_choices = [y for y in valid_years if y >= valid_start]
                                valid_end = vb.selectbox("Validation end year", valid_end_choices, index=len(valid_end_choices)-1)

                                cal_metrics = metrics_table(aligned, eval_scenarios, calib_start, calib_end, pbias_mode)
                                val_metrics = metrics_table(aligned, eval_scenarios, valid_start, valid_end, pbias_mode)
                                cal_y = yearwise_metrics(aligned, eval_scenarios, calib_start, calib_end, pbias_mode)
                                val_y = yearwise_metrics(aligned, eval_scenarios, valid_start, valid_end, pbias_mode)

                                cc1, cc2 = st.columns(2)
                                with cc1:
                                    st.markdown("#### Calibration")
                                    st.dataframe(metric_format(cal_metrics), use_container_width=True)
                                with cc2:
                                    st.markdown("#### Validation")
                                    st.dataframe(metric_format(val_metrics), use_container_width=True)

                                export_files["calibration/calibration_metrics.csv"] = dataframe_csv_bytes(cal_metrics)
                                export_files["calibration/calibration_yearwise_metrics.csv"] = dataframe_csv_bytes(cal_y)
                                export_files["validation/validation_metrics.csv"] = dataframe_csv_bytes(val_metrics)
                                export_files["validation/validation_yearwise_metrics.csv"] = dataframe_csv_bytes(val_y)

                                dca, dcb = st.columns(2)
                                with dca:
                                    csv_download("⬇️ Calibration metrics", cal_metrics, "calibration_metrics.csv", "dl_cal_metrics")
                                    csv_download("⬇️ Calibration year-wise", cal_y, "calibration_yearwise_metrics.csv", "dl_cal_y")
                                with dcb:
                                    csv_download("⬇️ Validation metrics", val_metrics, "validation_metrics.csv", "dl_val_metrics")
                                    csv_download("⬇️ Validation year-wise", val_y, "validation_yearwise_metrics.csv", "dl_val_y")

                                best = best_candidate_from_metrics(val_metrics)
                                if best:
                                    st.success(
                                        f"Best validation-based statistical candidate: **{best}**. "
                                        "This recommendation does not automatically change the active baseline; select the desired baseline in the sidebar."
                                    )

                                preview_period = st.radio("Hydrograph preview", ["Calibration", "Validation"], horizontal=True)
                                preview_year_options = (
                                    [y for y in years if calib_start <= y <= calib_end]
                                    if preview_period == "Calibration"
                                    else [y for y in years if valid_start <= y <= valid_end]
                                )
                                if preview_year_options:
                                    preview_year = st.select_slider("Preview year", options=preview_year_options)
                                    g = aligned[aligned["Date"].dt.year == preview_year]
                                    fige = line_fig(
                                        g,
                                        ["Observed"] + eval_scenarios,
                                        f"{preview_period} hydrograph — {preview_year}",
                                        unit,
                                        reference=reference if reference in eval_scenarios else None,
                                        observed="Observed",
                                    )
                                    st.plotly_chart(fige, use_container_width=True)
                                    export_files[f"calibration/{preview_period.lower()}_{preview_year}_preview.html"] = plotly_html_bytes(fige)

# -----------------------------------------------------------------------------
# Download package
# -----------------------------------------------------------------------------
with tab_export:
    st.subheader("Download current analysis package")
    settings = {
        "variable": variable,
        "unit": unit,
        "spatial_field": spatial_col,
        "spatial_value": None if spatial_value is None else str(spatial_value),
        "reference_scenario": reference,
        "selected_bmps_or_scenarios": selected_bmps,
        "analysis_months": analysis_months,
        "analysis_month_names": [MONTHS[m] for m in analysis_months],
        "scenario_names": scenario_names,
        "date_field": date_col,
        "duplicate_rule": duplicate_rule,
        "calibration_validation_enabled": enable_calval,
    }
    export_files["analysis_settings.json"] = json.dumps(settings, indent=2).encode("utf-8")

    p1, p2, p3 = st.columns(3)
    p1.metric("Files in package", str(len(export_files)))
    p2.metric("Baseline", reference)
    p3.metric("Variable", variable)

    package = make_export_zip(export_files)
    st.download_button(
        "⬇️ Download current analysis ZIP",
        package,
        file_name=f"SWAT_{safe_path_name(variable)}_analysis_package.zip",
        mime="application/zip",
        type="primary",
    )
    st.caption(
        "The package contains the compiled CSV, analysis settings, reduction/event tables, and the interactive HTML figures generated by the current configuration."
    )

st.divider()
st.caption(
    "SWAT BMP & Scenario Analyzer · Calibration/validation is optional. For a previously calibrated study, select the accepted baseline (for example CN−2) and proceed directly to BMP, peak/event, and duration-curve analysis."
)
