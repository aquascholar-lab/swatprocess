from __future__ import annotations

import io
import math
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.signal import find_peaks


DATE_CANDIDATES = [
    "date", "datetime", "yyyy-mm-dd", "yyyymmdd", "yyyymmddhh",
]
SPATIAL_CANDIDATES = ["SUB", "sub", "REACH", "reach", "RCH", "HRU", "hru", "BASIN", "basin"]


def safe_scenario_name(name: str) -> str:
    """Turn a filename/path into a compact, unique-friendly scenario label."""
    stem = Path(name).stem
    stem = re.sub(r"\s+", " ", stem).strip()
    return stem or "Scenario"


def read_csv_flex(source) -> pd.DataFrame:
    """Read CSV with a few common delimiter/encoding fallbacks."""
    attempts = [
        dict(sep=",", encoding="utf-8"),
        dict(sep=",", encoding="latin-1"),
        dict(sep=None, engine="python", encoding="utf-8"),
        dict(sep=None, engine="python", encoding="latin-1"),
    ]
    last = None
    for kwargs in attempts:
        try:
            if hasattr(source, "seek"):
                source.seek(0)
            return pd.read_csv(source, **kwargs)
        except Exception as exc:
            last = exc
    raise ValueError(f"Could not read CSV: {last}")


def load_scenario_files(uploaded_files: Sequence) -> Dict[str, pd.DataFrame]:
    """Load CSV files directly and/or CSV files contained in ZIP uploads."""
    frames: Dict[str, pd.DataFrame] = {}
    used: Dict[str, int] = {}

    def add_frame(raw_name: str, frame: pd.DataFrame):
        base = safe_scenario_name(raw_name)
        idx = used.get(base, 0)
        used[base] = idx + 1
        name = base if idx == 0 else f"{base}_{idx+1}"
        frames[name] = frame

    for up in uploaded_files or []:
        filename = getattr(up, "name", "uploaded")
        lower = filename.lower()
        if lower.endswith(".zip"):
            data = up.getvalue() if hasattr(up, "getvalue") else up.read()
            with zipfile.ZipFile(io.BytesIO(data)) as zf:
                for member in zf.namelist():
                    if member.endswith("/") or not member.lower().endswith(".csv"):
                        continue
                    with zf.open(member) as fh:
                        add_frame(member, read_csv_flex(io.BytesIO(fh.read())))
        elif lower.endswith(".csv"):
            add_frame(filename, read_csv_flex(io.BytesIO(up.getvalue())))
        else:
            raise ValueError(f"Unsupported simulation file: {filename}. Upload CSV or ZIP.")
    return frames


def common_columns(frames: Mapping[str, pd.DataFrame]) -> List[str]:
    if not frames:
        return []
    it = iter(frames.values())
    common = set(next(it).columns)
    for df in it:
        common &= set(df.columns)
    first_cols = list(next(iter(frames.values())).columns)
    return [c for c in first_cols if c in common]


def numeric_common_columns(frames: Mapping[str, pd.DataFrame]) -> List[str]:
    cols = common_columns(frames)
    if not frames:
        return []
    out = []
    for c in cols:
        ok = True
        for df in frames.values():
            coerced = pd.to_numeric(df[c], errors="coerce")
            if coerced.notna().sum() == 0:
                ok = False
                break
        if ok:
            out.append(c)
    return out


def detect_date_column(columns: Iterable[str]) -> Optional[str]:
    cols = list(columns)
    lower = {str(c).strip().lower(): c for c in cols}
    for cand in DATE_CANDIDATES:
        if cand in lower:
            return lower[cand]
    for c in cols:
        lc = str(c).strip().lower()
        if "date" in lc:
            return c
    return None


def detect_spatial_column(columns: Iterable[str]) -> Optional[str]:
    cols = list(columns)
    for cand in SPATIAL_CANDIDATES:
        if cand in cols:
            return cand
    lowers = {str(c).lower(): c for c in cols}
    for cand in SPATIAL_CANDIDATES:
        if cand.lower() in lowers:
            return lowers[cand.lower()]
    return None


def parse_dates(
    df: pd.DataFrame,
    date_col: Optional[str] = None,
    year_col: Optional[str] = None,
    month_col: Optional[str] = None,
    day_col: Optional[str] = None,
) -> pd.Series:
    """Parse common SWAT date layouts."""
    if date_col and date_col in df.columns:
        s = df[date_col]
        # Handle integer/string YYYYMMDD exactly before generic parser.
        as_str = s.astype(str).str.replace(r"\.0$", "", regex=True).str.strip()
        if as_str.str.fullmatch(r"\d{8}").mean() > 0.8:
            return pd.to_datetime(as_str, format="%Y%m%d", errors="coerce")
        if as_str.str.fullmatch(r"\d{10}").mean() > 0.8:
            return pd.to_datetime(as_str, format="%Y%m%d%H", errors="coerce")
        return pd.to_datetime(s, errors="coerce")

    if year_col and month_col and day_col and all(c in df.columns for c in [year_col, month_col, day_col]):
        return pd.to_datetime(
            dict(
                year=pd.to_numeric(df[year_col], errors="coerce"),
                month=pd.to_numeric(df[month_col], errors="coerce"),
                day=pd.to_numeric(df[day_col], errors="coerce"),
            ),
            errors="coerce",
        )

    detected = detect_date_column(df.columns)
    if detected:
        return parse_dates(df, date_col=detected)

    year_guess = next((c for c in df.columns if str(c).lower() in ["year", "iyear"]), None)
    month_guess = next((c for c in df.columns if str(c).lower() in ["mon", "month"]), None)
    day_guess = next((c for c in df.columns if str(c).lower() in ["day", "iday"]), None)
    if year_guess and month_guess and day_guess:
        return parse_dates(df, year_col=year_guess, month_col=month_guess, day_col=day_guess)

    raise ValueError("No usable date column found. Select a date column or YEAR/MONTH/DAY fields.")


def compile_series(
    frames: Mapping[str, pd.DataFrame],
    variable: str,
    spatial_col: Optional[str] = None,
    spatial_value=None,
    date_col: Optional[str] = None,
    year_col: Optional[str] = None,
    month_col: Optional[str] = None,
    day_col: Optional[str] = None,
    scenario_names: Optional[Mapping[str, str]] = None,
    duplicate_rule: str = "mean",
) -> pd.DataFrame:
    """Extract one spatial unit/variable from all scenarios and combine into a wide time series."""
    result: Optional[pd.DataFrame] = None
    names = scenario_names or {}

    for original_name, raw in frames.items():
        if variable not in raw.columns:
            raise KeyError(f"{variable!r} not found in scenario {original_name!r}")
        df = raw.copy()
        if spatial_col:
            if spatial_col not in df.columns:
                raise KeyError(f"Spatial field {spatial_col!r} missing in {original_name!r}")
            # Compare numerically when possible, otherwise strings.
            sv = spatial_value
            numeric = pd.to_numeric(df[spatial_col], errors="coerce")
            try:
                sv_num = float(sv)
                mask = np.isclose(numeric.astype(float), sv_num, equal_nan=False)
            except Exception:
                mask = df[spatial_col].astype(str).str.strip() == str(sv).strip()
            df = df.loc[mask].copy()
            if df.empty:
                raise ValueError(f"No records for {spatial_col}={spatial_value} in {original_name}")

        df["Date"] = parse_dates(df, date_col, year_col, month_col, day_col)
        df[variable] = pd.to_numeric(df[variable], errors="coerce")
        df = df.dropna(subset=["Date", variable])[["Date", variable]]
        if df["Date"].duplicated().any():
            if duplicate_rule == "sum":
                df = df.groupby("Date", as_index=False)[variable].sum()
            elif duplicate_rule == "first":
                df = df.drop_duplicates("Date", keep="first")
            else:
                df = df.groupby("Date", as_index=False)[variable].mean()

        scenario = str(names.get(original_name, original_name)).strip() or original_name
        df = df.rename(columns={variable: scenario})
        result = df if result is None else result.merge(df, on="Date", how="outer")

    if result is None:
        return pd.DataFrame(columns=["Date"])
    return result.sort_values("Date").reset_index(drop=True)


def load_observed(uploaded, sheet_name=0) -> pd.DataFrame:
    name = getattr(uploaded, "name", "observed")
    data = uploaded.getvalue()
    if name.lower().endswith(".csv"):
        return read_csv_flex(io.BytesIO(data))
    if name.lower().endswith((".xlsx", ".xls")):
        return pd.read_excel(io.BytesIO(data), sheet_name=sheet_name)
    raise ValueError("Observed data must be CSV or Excel (.xlsx/.xls).")


def prepare_observed(df: pd.DataFrame, date_col: str, value_col: str) -> pd.DataFrame:
    out = df[[date_col, value_col]].copy()
    out.columns = ["Date", "Observed"]
    out["Date"] = parse_dates(out, date_col="Date")
    out["Observed"] = pd.to_numeric(out["Observed"], errors="coerce")
    out = out.dropna(subset=["Date", "Observed"])
    if out["Date"].duplicated().any():
        out = out.groupby("Date", as_index=False)["Observed"].mean()
    return out.sort_values("Date").reset_index(drop=True)


def align_observed(compiled: pd.DataFrame, observed: pd.DataFrame) -> pd.DataFrame:
    return observed.merge(compiled, on="Date", how="inner").sort_values("Date").reset_index(drop=True)


def calc_metrics(obs, sim, pbias_positive="overestimation") -> dict:
    x = np.asarray(pd.to_numeric(pd.Series(obs), errors="coerce"), dtype=float)
    y = np.asarray(pd.to_numeric(pd.Series(sim), errors="coerce"), dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    x, y = x[mask], y[mask]
    n = len(x)
    keys = ["N", "NSE", "KGE", "R2", "PBIAS_pct", "RMSE", "MAE", "RSR"]
    if n < 2:
        return {k: (n if k == "N" else np.nan) for k in keys}

    mean_x, mean_y = x.mean(), y.mean()
    sse = np.sum((y - x) ** 2)
    denom = np.sum((x - mean_x) ** 2)
    nse = 1 - sse / denom if denom else np.nan
    sx, sy = np.std(x, ddof=1), np.std(y, ddof=1)
    r = np.corrcoef(x, y)[0, 1] if sx > 0 and sy > 0 else np.nan
    alpha = sy / sx if sx else np.nan
    beta = mean_y / mean_x if mean_x else np.nan
    kge = 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2) if np.isfinite(r) else np.nan
    r2 = r ** 2 if np.isfinite(r) else np.nan
    pbias = 100 * np.sum(y - x) / np.sum(x) if np.sum(x) else np.nan
    if pbias_positive == "underestimation":
        pbias = -pbias
    rmse = np.sqrt(np.mean((y - x) ** 2))
    mae = np.mean(np.abs(y - x))
    rsr = rmse / sx if sx else np.nan
    return dict(N=n, NSE=nse, KGE=kge, R2=r2, PBIAS_pct=pbias, RMSE=rmse, MAE=mae, RSR=rsr)


def metrics_table(
    aligned: pd.DataFrame,
    scenarios: Sequence[str],
    start_year: Optional[int] = None,
    end_year: Optional[int] = None,
    pbias_positive: str = "overestimation",
) -> pd.DataFrame:
    d = aligned.copy()
    years = d["Date"].dt.year
    if start_year is not None:
        d = d.loc[years >= int(start_year)]
        years = d["Date"].dt.year
    if end_year is not None:
        d = d.loc[years <= int(end_year)]
    rows = []
    for scenario in scenarios:
        m = calc_metrics(d["Observed"], d[scenario], pbias_positive)
        rows.append({"Scenario": scenario, **m})
    return pd.DataFrame(rows)


def yearwise_metrics(
    aligned: pd.DataFrame,
    scenarios: Sequence[str],
    start_year: Optional[int] = None,
    end_year: Optional[int] = None,
    pbias_positive: str = "overestimation",
) -> pd.DataFrame:
    d = aligned.copy()
    if start_year is not None:
        d = d[d["Date"].dt.year >= int(start_year)]
    if end_year is not None:
        d = d[d["Date"].dt.year <= int(end_year)]
    rows = []
    for year, g in d.groupby(d["Date"].dt.year):
        for scenario in scenarios:
            rows.append({"Year": int(year), "Scenario": scenario, **calc_metrics(g["Observed"], g[scenario], pbias_positive)})
    return pd.DataFrame(rows)


def seasonal_subset(df: pd.DataFrame, months: Sequence[int]) -> pd.DataFrame:
    months = [int(m) for m in months]
    return df[df["Date"].dt.month.isin(months)].copy()


def annual_peak_reduction(
    compiled: pd.DataFrame,
    reference: str,
    scenarios: Sequence[str],
    months: Sequence[int],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    d = seasonal_subset(compiled, months)
    rows = []
    for year, g in d.groupby(d["Date"].dt.year):
        if g[reference].dropna().empty:
            continue
        ref_idx = g[reference].idxmax()
        ref_peak = float(g.loc[ref_idx, reference])
        ref_date = g.loc[ref_idx, "Date"]
        for scenario in scenarios:
            vals = g[scenario].dropna()
            if vals.empty:
                continue
            peak = float(vals.max())
            reduction = 100 * (ref_peak - peak) / ref_peak if ref_peak else np.nan
            rows.append({
                "Year": int(year),
                "Reference_peak_date": ref_date,
                "Reference_peak": ref_peak,
                "Scenario": scenario,
                "Scenario_peak": peak,
                "Peak_reduction_pct": reduction,
            })
    detail = pd.DataFrame(rows)
    if detail.empty:
        return detail, pd.DataFrame()
    summary = detail.groupby("Scenario").agg(
        Mean_peak_reduction_pct=("Peak_reduction_pct", "mean"),
        Median_peak_reduction_pct=("Peak_reduction_pct", "median"),
        Minimum_peak_reduction_pct=("Peak_reduction_pct", "min"),
        Maximum_peak_reduction_pct=("Peak_reduction_pct", "max"),
        Mean_reference_peak=("Reference_peak", "mean"),
        Mean_scenario_peak=("Scenario_peak", "mean"),
        Years_positive_reduction=("Peak_reduction_pct", lambda x: int((x > 0).sum())),
        Total_years=("Peak_reduction_pct", "count"),
    ).reset_index()
    summary["Years_positive_reduction_pct"] = 100 * summary["Years_positive_reduction"] / summary["Total_years"]
    return detail, summary.sort_values("Mean_peak_reduction_pct", ascending=False).reset_index(drop=True)


def independent_reference_peaks(
    compiled: pd.DataFrame,
    reference: str,
    threshold: float,
    min_separation_days: int = 7,
    months: Optional[Sequence[int]] = None,
) -> pd.DataFrame:
    d = compiled[["Date", reference]].dropna().sort_values("Date").reset_index(drop=True)
    if months:
        d = d[d["Date"].dt.month.isin([int(m) for m in months])].reset_index(drop=True)
    values = d[reference].to_numpy(dtype=float)
    idx, props = find_peaks(values, height=float(threshold), distance=max(1, int(min_separation_days)))
    out = d.iloc[idx].copy().reset_index(drop=True)
    out.insert(0, "Event_ID", np.arange(1, len(out) + 1))
    out = out.rename(columns={reference: "Reference_peak"})
    return out


def event_peak_reduction(
    compiled: pd.DataFrame,
    reference: str,
    scenarios: Sequence[str],
    threshold: float,
    min_separation_days: int = 7,
    thresholds: Optional[Sequence[float]] = None,
    months: Optional[Sequence[int]] = None,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    events = independent_reference_peaks(compiled, reference, threshold, min_separation_days, months)
    if events.empty:
        return events, pd.DataFrame()
    source = compiled.set_index("Date")
    for scenario in scenarios:
        vals = source.reindex(events["Date"])[scenario].to_numpy(dtype=float)
        events[f"{scenario}_peak"] = vals
        events[f"{scenario}_reduction_pct"] = 100 * (events["Reference_peak"].to_numpy() - vals) / events["Reference_peak"].to_numpy()

    thresholds = list(thresholds or [threshold])
    rows = []
    for scenario in scenarios:
        col = f"{scenario}_reduction_pct"
        for th in thresholds:
            mask = events["Reference_peak"] >= float(th)
            rr = events.loc[mask, col]
            rows.append({
                "Scenario": scenario,
                "Reference_threshold": float(th),
                "Number_of_events": int(mask.sum()),
                "Mean_peak_reduction_pct": rr.mean(),
                "Median_peak_reduction_pct": rr.median(),
                "Minimum_peak_reduction_pct": rr.min(),
                "Maximum_peak_reduction_pct": rr.max(),
            })
    return events, pd.DataFrame(rows)


def duration_curve(series: pd.Series) -> pd.DataFrame:
    vals = pd.to_numeric(series, errors="coerce").dropna().sort_values(ascending=False).to_numpy()
    n = len(vals)
    if n == 0:
        return pd.DataFrame(columns=["Exceedance_pct", "Value"])
    exceedance = 100 * np.arange(1, n + 1) / (n + 1)
    return pd.DataFrame({"Exceedance_pct": exceedance, "Value": vals})


def dataframe_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def plotly_html_bytes(fig) -> bytes:
    return fig.to_html(full_html=True, include_plotlyjs="cdn").encode("utf-8")
