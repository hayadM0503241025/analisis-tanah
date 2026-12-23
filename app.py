from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st

pd.set_option("future.no_silent_downcasting", True)

try:
    from scipy import stats
except Exception:  # pragma: no cover - app still works without scipy
    stats = None

try:
    from sklearn.linear_model import LinearRegression
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
except Exception:  # pragma: no cover - app still works without sklearn
    LinearRegression = None
    mean_absolute_error = None
    mean_squared_error = None
    r2_score = None


DEFAULT_FILE = "Data_Suleman hasil Analisis Tanah Lab dan Portabel.xlsx"
APP_TITLE = "Analisis Tanah: Laboratorium vs Alat Portabel"
PAGES = [
    "Ringkasan",
    "Korelasi Lab-Portabel",
    "Regresi Berganda",
]

LAB_REGRESSION_TARGETS = [
    {
        "label": "pH Lab",
        "parameter": "pH",
        "target": "pH_lab",
        "unit": "pH",
        "default_predictors": ["pH_portabel_1", "pH_portabel_2"],
    },
    {
        "label": "N-NH4 Lab",
        "parameter": "N-NH4",
        "target": "NH4_N_lab",
        "unit": "ppm",
        "default_predictors": ["N_portabel_1", "N_portabel_2"],
    },
    {
        "label": "N-NO3 Lab",
        "parameter": "N-NO3",
        "target": "NO3_N_lab",
        "unit": "ppm",
        "default_predictors": ["N_portabel_1", "N_portabel_2"],
    },
    {
        "label": "P Lab",
        "parameter": "P",
        "target": "P_lab",
        "unit": "ppm",
        "default_predictors": ["P_portabel_1", "P_portabel_2"],
    },
    {
        "label": "K Lab",
        "parameter": "K",
        "target": "K_lab",
        "unit": "ppm",
        "default_predictors": ["K_portabel_1", "K_portabel_2"],
    },
    {
        "label": "Kelembapan Lab",
        "parameter": "Kelembapan",
        "target": "kadar_air_lab_pct",
        "unit": "%",
        "default_predictors": ["kadar_air_portabel_pct"],
    },
]

PORTABLE_PREDICTORS = [
    "pH_portabel_1",
    "pH_portabel_2",
    "N_portabel_1",
    "N_portabel_2",
    "P_portabel_1",
    "P_portabel_2",
    "K_portabel_1",
    "K_portabel_2",
    "kadar_air_portabel_pct",
]

SOIL_NUMERIC_PREDICTORS = [
    "pasir_pct",
    "debu_pct",
    "liat_pct",
    "C_organik_pct",
]

DEVICE_NUMERIC_PREDICTORS = {
    "Portabel 1": [
        "pH_portabel_1",
        "N_portabel_1",
        "P_portabel_1",
        "K_portabel_1",
    ],
    "Portabel 2": [
        "pH_portabel_2",
        "N_portabel_2",
        "P_portabel_2",
        "K_portabel_2",
        "kadar_air_portabel_pct",
    ],
}

NUMERIC_PREDICTORS = [
    *PORTABLE_PREDICTORS,
    *SOIL_NUMERIC_PREDICTORS,
]

CATEGORY_PREDICTORS = [
    "SPT",
    "satuan_tanah",
    "landform",
    "bahan_induk",
    "tekstur_kelas",
    "C_organik_kelas",
    "vegetasi",
]


@dataclass(frozen=True)
class ComparisonSpec:
    parameter: str
    lab_col: str
    portable_col: str
    device: str
    unit: str


COMPARISONS = [
    ComparisonSpec("pH", "pH_lab", "pH_portabel_1", "Portabel 1", "pH"),
    ComparisonSpec("pH", "pH_lab", "pH_portabel_2", "Portabel 2", "pH"),
    ComparisonSpec("N-NH4", "NH4_N_lab", "N_portabel_1", "Portabel 1", "ppm"),
    ComparisonSpec("N-NH4", "NH4_N_lab", "N_portabel_2", "Portabel 2", "ppm"),
    ComparisonSpec("N-NO3", "NO3_N_lab", "N_portabel_1", "Portabel 1", "ppm"),
    ComparisonSpec("N-NO3", "NO3_N_lab", "N_portabel_2", "Portabel 2", "ppm"),
    ComparisonSpec("P", "P_lab", "P_portabel_1", "Portabel 1", "ppm"),
    ComparisonSpec("P", "P_lab", "P_portabel_2", "Portabel 2", "ppm"),
    ComparisonSpec("K", "K_lab", "K_portabel_1", "Portabel 1", "ppm"),
    ComparisonSpec("K", "K_lab", "K_portabel_2", "Portabel 2", "ppm"),
    ComparisonSpec("Kelembapan", "kadar_air_lab_pct", "kadar_air_portabel_pct", "Portabel 2", "%"),
]

ERROR_REGRESSION_TARGETS = [
    {
        "label": "Selisih pH - Portabel 1",
        "parameter": "pH",
        "device": "Portabel 1",
        "target": "pH_galat_1",
        "lab_col": "pH_lab",
        "portable_col": "pH_portabel_1",
        "unit": "pH",
        "default_predictors": ["pH_portabel_1"],
    },
    {
        "label": "Selisih pH - Portabel 2",
        "parameter": "pH",
        "device": "Portabel 2",
        "target": "pH_galat_2",
        "lab_col": "pH_lab",
        "portable_col": "pH_portabel_2",
        "unit": "pH",
        "default_predictors": ["pH_portabel_2"],
    },
    {
        "label": "Selisih N-NH4 - Portabel 1",
        "parameter": "N-NH4",
        "device": "Portabel 1",
        "target": "N_galat_1_vs_NH4",
        "lab_col": "NH4_N_lab",
        "portable_col": "N_portabel_1",
        "unit": "ppm",
        "default_predictors": ["N_portabel_1"],
    },
    {
        "label": "Selisih N-NH4 - Portabel 2",
        "parameter": "N-NH4",
        "device": "Portabel 2",
        "target": "N_galat_2_vs_NH4",
        "lab_col": "NH4_N_lab",
        "portable_col": "N_portabel_2",
        "unit": "ppm",
        "default_predictors": ["N_portabel_2"],
    },
    {
        "label": "Selisih N-NO3 - Portabel 1",
        "parameter": "N-NO3",
        "device": "Portabel 1",
        "target": "N_galat_1_vs_NO3",
        "lab_col": "NO3_N_lab",
        "portable_col": "N_portabel_1",
        "unit": "ppm",
        "default_predictors": ["N_portabel_1"],
    },
    {
        "label": "Selisih N-NO3 - Portabel 2",
        "parameter": "N-NO3",
        "device": "Portabel 2",
        "target": "N_galat_2_vs_NO3",
        "lab_col": "NO3_N_lab",
        "portable_col": "N_portabel_2",
        "unit": "ppm",
        "default_predictors": ["N_portabel_2"],
    },
    {
        "label": "Selisih P - Portabel 1",
        "parameter": "P",
        "device": "Portabel 1",
        "target": "P_galat_1",
        "lab_col": "P_lab",
        "portable_col": "P_portabel_1",
        "unit": "ppm",
        "default_predictors": ["P_portabel_1"],
    },
    {
        "label": "Selisih P - Portabel 2",
        "parameter": "P",
        "device": "Portabel 2",
        "target": "P_galat_2",
        "lab_col": "P_lab",
        "portable_col": "P_portabel_2",
        "unit": "ppm",
        "default_predictors": ["P_portabel_2"],
    },
    {
        "label": "Selisih K - Portabel 1",
        "parameter": "K",
        "device": "Portabel 1",
        "target": "K_galat_1",
        "lab_col": "K_lab",
        "portable_col": "K_portabel_1",
        "unit": "ppm",
        "default_predictors": ["K_portabel_1"],
    },
    {
        "label": "Selisih K - Portabel 2",
        "parameter": "K",
        "device": "Portabel 2",
        "target": "K_galat_2",
        "lab_col": "K_lab",
        "portable_col": "K_portabel_2",
        "unit": "ppm",
        "default_predictors": ["K_portabel_2"],
    },
    {
        "label": "Selisih Kelembapan - Portabel 2",
        "parameter": "Kelembapan",
        "device": "Portabel 2",
        "target": "kadar_air_galat",
        "lab_col": "kadar_air_lab_pct",
        "portable_col": "kadar_air_portabel_pct",
        "unit": "%",
        "default_predictors": ["kadar_air_portabel_pct"],
    },
]


META_COLS = ["SPT", "satuan_tanah", "landform", "bahan_induk", "unit_lahan", "vegetasi"]


def first_existing_file() -> Path | None:
    default = Path(DEFAULT_FILE)
    if default.exists():
        return default
    matches = sorted(p for p in Path(".").glob("*.xlsx") if not p.name.startswith("~$") and "kalibrasi" not in p.name.lower())
    return matches[0] if matches else None


def to_number(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series, errors="coerce")


def normalize_spt(value: object) -> str:
    if pd.isna(value):
        return ""
    text = str(value).strip()
    if text.endswith(".0"):
        text = text[:-2]
    text = text.replace("SPT", "").strip()
    return text


def read_raw_excel(file_obj: str | Path | object) -> dict[str, pd.DataFrame]:
    return pd.read_excel(file_obj, sheet_name=None, header=None, dtype=object, engine="openpyxl")


def data_rows(raw: pd.DataFrame, start_row: int) -> pd.DataFrame:
    data = raw.iloc[start_row:].copy()
    data = data.dropna(how="all")
    return data


def base_metadata(raw: pd.DataFrame, start_row: int) -> pd.DataFrame:
    data = data_rows(raw, start_row)
    meta = data.iloc[:, 1:7].copy()
    meta.columns = META_COLS
    for col in ["SPT", "satuan_tanah", "landform", "bahan_induk"]:
        meta[col] = meta[col].ffill()
    meta["SPT"] = meta["SPT"].map(normalize_spt)
    meta["unit_lahan"] = to_number(meta["unit_lahan"]).astype("Int64")
    meta["vegetasi"] = meta["vegetasi"].astype(str).str.strip()
    return meta.reset_index(drop=True)


def parse_sheet(
    sheets: dict[str, pd.DataFrame],
    sheet_name: str,
    start_row: int,
    value_cols: dict[str, int],
    required_numeric: str,
) -> pd.DataFrame:
    raw = sheets[sheet_name]
    data = data_rows(raw, start_row).reset_index(drop=True)
    out = base_metadata(raw, start_row)
    for name, index in value_cols.items():
        out[name] = data.iloc[:, index]

    out = out[out["unit_lahan"].notna() & out["vegetasi"].ne("")]
    for name in value_cols:
        if name.endswith("_class") or name in {"tekstur_kelas", "C_organik_kelas"}:
            out[name] = out[name].replace("", np.nan)
        else:
            out[name] = to_number(out[name])
    out = out[to_number(out[required_numeric]).notna()]
    return out.reset_index(drop=True)


def parse_kadar_air(sheets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    raw = sheets["Kadar Air Portabel"].iloc[3:].copy().dropna(how="all")
    out = pd.DataFrame(
        {
            "SPT": raw.iloc[:, 1].ffill().map(normalize_spt),
            "unit_lahan": to_number(raw.iloc[:, 2]).astype("Int64"),
            "vegetasi": raw.iloc[:, 3].astype(str).str.strip(),
            "kadar_air_lab_pct": to_number(raw.iloc[:, 4]),
            "kadar_air_portabel_pct": to_number(raw.iloc[:, 5]),
            "kadar_air_galat": to_number(raw.iloc[:, 6]),
        }
    )
    return out[out["unit_lahan"].notna() & out["kadar_air_lab_pct"].notna()].reset_index(drop=True)


def parse_portable_replicates(sheets: dict[str, pd.DataFrame]) -> pd.DataFrame:
    raw = sheets["Alat Portabel"].iloc[5:].copy().dropna(how="all")
    cols = [
        "nomor",
        "label_sampel",
        "ulangan",
        "pH_portabel_1",
        "pH_portabel_1_mean",
        "N_portabel_1",
        "N_portabel_1_mean",
        "P_portabel_1",
        "P_portabel_1_mean",
        "K_portabel_1",
        "K_portabel_1_mean",
        "pH_portabel_2",
        "pH_portabel_2_mean",
        "N_portabel_2",
        "N_portabel_2_mean",
        "P_portabel_2",
        "P_portabel_2_mean",
        "K_portabel_2",
        "K_portabel_2_mean",
        "kelembapan_portabel_2",
        "kelembapan_portabel_2_mean",
    ]
    raw = raw.iloc[:, : len(cols)].copy()
    raw.columns = cols
    raw["label_sampel"] = raw["label_sampel"].ffill()
    raw["SPT"] = raw["label_sampel"].astype(str).str.extract(r"SPT\s*(\d+)")[0].fillna("")
    raw["unit_lahan"] = to_number(raw["label_sampel"].astype(str).str.extract(r"SPT\s*\d+\.(\d+)")[0]).astype("Int64")
    raw["vegetasi"] = raw["label_sampel"].astype(str).str.extract(r"\((.*)\)")[0].fillna("").str.strip()
    for col in cols:
        if col not in {"label_sampel"}:
            raw[col] = to_number(raw[col])
    return raw.reset_index(drop=True)


def summarize_replicates(replicates: pd.DataFrame) -> pd.DataFrame:
    value_cols = [
        "pH_portabel_1",
        "N_portabel_1",
        "P_portabel_1",
        "K_portabel_1",
        "pH_portabel_2",
        "N_portabel_2",
        "P_portabel_2",
        "K_portabel_2",
        "kelembapan_portabel_2",
    ]
    records = []
    for keys, group in replicates.groupby(["SPT", "unit_lahan", "vegetasi"], dropna=False):
        spt, unit, vegetation = keys
        for col in value_cols:
            values = to_number(group[col]).dropna()
            if values.empty:
                continue
            mean = values.mean()
            sd = values.std(ddof=1)
            records.append(
                {
                    "SPT": spt,
                    "unit_lahan": unit,
                    "vegetasi": vegetation,
                    "variabel": col,
                    "rata_rata": mean,
                    "simpangan_baku": sd,
                    "rentang": values.max() - values.min(),
                    "cv_pct": np.nan if mean == 0 else sd / mean * 100,
                }
            )
    return pd.DataFrame(records)


def add_error_regression_targets(clean: pd.DataFrame) -> pd.DataFrame:
    out = clean.copy()
    for target_spec in ERROR_REGRESSION_TARGETS:
        lab_col = target_spec["lab_col"]
        portable_col = target_spec["portable_col"]
        target_col = target_spec["target"]
        if lab_col in out.columns and portable_col in out.columns:
            out[target_col] = to_number(out[portable_col]) - to_number(out[lab_col])
    return out


@st.cache_data(show_spinner=False)
def load_data(file_obj: str | Path | object) -> dict[str, pd.DataFrame]:
    sheets = read_raw_excel(file_obj)

    ph = parse_sheet(
        sheets,
        "pH",
        4,
        {
            "pH_lab": 7,
            "pH_kelas": 8,
            "pH_portabel_1": 9,
            "pH_portabel_2": 10,
            "pH_galat_1": 11,
            "pH_galat_2": 12,
        },
        "pH_lab",
    )
    nitrogen = parse_sheet(
        sheets,
        "N",
        6,
        {
            "NH4_N_lab": 7,
            "NO3_N_lab": 8,
            "N_kelas": 9,
            "N_portabel_1": 10,
            "N_portabel_2": 11,
            "N_galat_1_vs_NH4": 12,
            "N_galat_2_vs_NH4": 13,
            "N_galat_1_vs_NO3": 14,
            "N_galat_2_vs_NO3": 15,
        },
        "NH4_N_lab",
    )
    phosphorus = parse_sheet(
        sheets,
        "P",
        4,
        {
            "P_lab": 7,
            "P_kelas": 8,
            "P_portabel_1": 9,
            "P_portabel_2": 10,
            "P_galat_1": 11,
            "P_galat_2": 12,
        },
        "P_lab",
    )
    potassium = parse_sheet(
        sheets,
        "K",
        5,
        {
            "K_lab": 7,
            "K_kelas": 8,
            "K_portabel_1": 9,
            "K_portabel_2": 10,
            "K_galat_1": 11,
            "K_galat_2": 12,
        },
        "K_lab",
    )
    texture = parse_sheet(
        sheets,
        "Tekstur",
        5,
        {
            "pasir_pct": 21,
            "debu_pct": 22,
            "liat_pct": 23,
            "tekstur_kelas": 24,
        },
        "liat_pct",
    )
    organic = parse_sheet(
        sheets,
        "C-organik",
        6,
        {
            "C_organik_pct": 19,
            "C_organik_kelas": 20,
            "C_organik_kadar_air_pct": 17,
        },
        "C_organik_pct",
    )
    moisture = parse_kadar_air(sheets)
    replicates = parse_portable_replicates(sheets)
    replicate_summary = summarize_replicates(replicates)

    clean = ph[META_COLS + ["pH_lab", "pH_kelas", "pH_portabel_1", "pH_portabel_2"]]
    clean = clean.merge(
        nitrogen[META_COLS + ["NH4_N_lab", "NO3_N_lab", "N_kelas", "N_portabel_1", "N_portabel_2"]],
        on=META_COLS,
        how="outer",
    )
    clean = clean.merge(
        phosphorus[META_COLS + ["P_lab", "P_kelas", "P_portabel_1", "P_portabel_2"]],
        on=META_COLS,
        how="outer",
    )
    clean = clean.merge(
        potassium[META_COLS + ["K_lab", "K_kelas", "K_portabel_1", "K_portabel_2"]],
        on=META_COLS,
        how="outer",
    )
    clean = clean.merge(
        texture[META_COLS + ["pasir_pct", "debu_pct", "liat_pct", "tekstur_kelas"]],
        on=META_COLS,
        how="outer",
    )
    clean = clean.merge(
        organic[META_COLS + ["C_organik_pct", "C_organik_kelas"]],
        on=META_COLS,
        how="outer",
    )
    clean = clean.merge(
        moisture[["SPT", "unit_lahan", "vegetasi", "kadar_air_lab_pct", "kadar_air_portabel_pct"]],
        on=["SPT", "unit_lahan", "vegetasi"],
        how="outer",
    )
    clean = add_error_regression_targets(clean)

    errors = make_error_table(clean)
    return {
        "clean": clean,
        "errors": errors,
        "replicates": replicates,
        "replicate_summary": replicate_summary,
        "ph": ph,
        "nitrogen": nitrogen,
        "phosphorus": phosphorus,
        "potassium": potassium,
        "texture": texture,
        "organic": organic,
        "moisture": moisture,
    }


def make_error_table(clean: pd.DataFrame) -> pd.DataFrame:
    records = []
    for spec in COMPARISONS:
        if spec.lab_col not in clean.columns or spec.portable_col not in clean.columns:
            continue
        subset = clean.copy()
        subset["lab_value"] = to_number(subset[spec.lab_col])
        subset["portable_value"] = to_number(subset[spec.portable_col])
        subset = subset[subset["lab_value"].notna() & subset["portable_value"].notna()]
        if subset.empty:
            continue
        subset["parameter"] = spec.parameter
        subset["alat"] = spec.device
        subset["satuan"] = spec.unit
        subset["galat"] = subset["portable_value"] - subset["lab_value"]
        subset["galat_absolut"] = subset["galat"].abs()
        subset["galat_relatif_pct"] = np.where(
            subset["lab_value"].abs() > 0,
            subset["galat_absolut"] / subset["lab_value"].abs() * 100,
            np.nan,
        )
        keep_cols = [
            "parameter",
            "alat",
            "satuan",
            "SPT",
            "satuan_tanah",
            "landform",
            "bahan_induk",
            "unit_lahan",
            "vegetasi",
            "lab_value",
            "portable_value",
            "galat",
            "galat_absolut",
            "galat_relatif_pct",
            "pasir_pct",
            "debu_pct",
            "liat_pct",
            "tekstur_kelas",
            "C_organik_pct",
            "C_organik_kelas",
            "kadar_air_lab_pct",
            "kadar_air_portabel_pct",
            "pH_lab",
        ]
        records.append(subset[[col for col in keep_cols if col in subset.columns]])
    if not records:
        return pd.DataFrame()
    return pd.concat(records, ignore_index=True)


def numeric_pair(df: pd.DataFrame, x_col: str, y_col: str) -> pd.DataFrame:
    pair = df[[x_col, y_col]].copy()
    pair[x_col] = to_number(pair[x_col])
    pair[y_col] = to_number(pair[y_col])
    return pair.dropna()


def pearson(x: pd.Series, y: pd.Series) -> tuple[float, float | None]:
    if len(x) < 3 or x.nunique() < 2 or y.nunique() < 2:
        return np.nan, np.nan
    if stats is not None:
        result = stats.pearsonr(x, y)
        return float(result.statistic), float(result.pvalue)
    return float(x.corr(y, method="pearson")), np.nan


def spearman(x: pd.Series, y: pd.Series) -> tuple[float, float | None]:
    if len(x) < 3 or x.nunique() < 2 or y.nunique() < 2:
        return np.nan, np.nan
    if stats is not None:
        result = stats.spearmanr(x, y)
        return float(result.statistic), float(result.pvalue)
    return float(x.corr(y, method="spearman")), np.nan


def linear_fit(x: pd.Series, y: pd.Series) -> dict[str, float]:
    if len(x) < 2 or x.nunique() < 2:
        return {"slope": np.nan, "intercept": np.nan, "r2": np.nan}
    slope, intercept = np.polyfit(x.to_numpy(dtype=float), y.to_numpy(dtype=float), 1)
    pred = intercept + slope * x
    ss_res = float(np.sum((y - pred) ** 2))
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    r2 = np.nan if ss_tot == 0 else 1 - ss_res / ss_tot
    return {"slope": float(slope), "intercept": float(intercept), "r2": float(r2)}


def add_regression_line(fig, df: pd.DataFrame, x_col: str, y_col: str, name: str = "Regresi linear") -> None:
    pair = numeric_pair(df, x_col, y_col)
    if len(pair) < 2 or pair[x_col].nunique() < 2:
        return
    fit = linear_fit(pair[x_col], pair[y_col])
    if pd.isna(fit["slope"]) or pd.isna(fit["intercept"]):
        return
    x_min = float(pair[x_col].min())
    x_max = float(pair[x_col].max())
    x_line = np.linspace(x_min, x_max, 50)
    y_line = fit["intercept"] + fit["slope"] * x_line
    fig.add_scatter(
        x=x_line,
        y=y_line,
        mode="lines",
        name=f"{name} (R²={fit['r2']:.3f})",
        line={"color": "#111827", "dash": "dash", "width": 2},
    )


def agreement_stats(df: pd.DataFrame, lab_col: str, portable_col: str) -> dict[str, float]:
    pair = numeric_pair(df, lab_col, portable_col)
    if pair.empty:
        return {}
    lab = pair[lab_col]
    portable = pair[portable_col]
    error = portable - lab
    pearson_r, pearson_p = pearson(lab, portable)
    spearman_r, spearman_p = spearman(lab, portable)
    fit_port_to_lab = linear_fit(portable, lab)
    fit_lab_to_port = linear_fit(lab, portable)
    lab_range = lab.max() - lab.min()
    rmse = float(np.sqrt(np.mean(error**2)))
    return {
        "n": int(len(pair)),
        "lab_mean": float(lab.mean()),
        "portable_mean": float(portable.mean()),
        "bias": float(error.mean()),
        "MAE": float(error.abs().mean()),
        "RMSE": rmse,
        "nRMSE_range_pct": np.nan if lab_range == 0 else float(rmse / lab_range * 100),
        "MAPE_pct": float((error.abs() / lab.abs().replace(0, np.nan) * 100).mean()),
        "Pearson_r": pearson_r,
        "Pearson_p": pearson_p,
        "Spearman_rho": spearman_r,
        "Spearman_p": spearman_p,
        "slope_portable_to_lab": fit_port_to_lab["slope"],
        "intercept_portable_to_lab": fit_port_to_lab["intercept"],
        "R2_portable_to_lab": fit_port_to_lab["r2"],
        "slope_lab_to_portable": fit_lab_to_port["slope"],
        "intercept_lab_to_portable": fit_lab_to_port["intercept"],
        "R2_lab_to_portable": fit_lab_to_port["r2"],
    }


def all_agreement_stats(clean: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for spec in COMPARISONS:
        stats_row = agreement_stats(clean, spec.lab_col, spec.portable_col)
        if not stats_row:
            continue
        rows.append(
            {
                "parameter": spec.parameter,
                "alat": spec.device,
                "satuan": spec.unit,
                **stats_row,
            }
        )
    return pd.DataFrame(rows)


def score_agreement(row: pd.Series) -> tuple[float, str]:
    corr = np.nanmax([abs(row.get("Pearson_r", np.nan)), abs(row.get("Spearman_rho", np.nan))])
    if np.isnan(corr):
        corr = 0.0
    nrmse = row.get("nRMSE_range_pct", np.nan)
    nrmse_score = 0.0 if pd.isna(nrmse) else max(0.0, min(1.0, 1 - nrmse / 100))
    bias_ratio = np.nan
    if pd.notna(row.get("lab_mean", np.nan)) and row.get("lab_mean", 0) != 0:
        bias_ratio = abs(row.get("bias", np.nan)) / abs(row.get("lab_mean", np.nan))
    bias_score = 0.0 if pd.isna(bias_ratio) else max(0.0, min(1.0, 1 - bias_ratio))
    score = 100 * (0.45 * corr + 0.35 * nrmse_score + 0.20 * bias_score)
    if score >= 75:
        label = "Layak estimasi setelah kalibrasi"
    elif score >= 55:
        label = "Layak screening, wajib kalibrasi lokal"
    elif score >= 35:
        label = "Terbatas, hanya indikasi kasar"
    else:
        label = "Tidak disarankan untuk keputusan dosis"
    return float(score), label


def recommendation_matrix(stats_df: pd.DataFrame) -> pd.DataFrame:
    if stats_df.empty:
        return stats_df
    matrix = stats_df.copy()
    scored = matrix.apply(score_agreement, axis=1, result_type="expand")
    matrix["skor_kelayakan"] = scored[0]
    matrix["rekomendasi"] = scored[1]
    matrix["persamaan_kalibrasi_lab"] = matrix.apply(
        lambda row: calibration_text(row.get("intercept_portable_to_lab"), row.get("slope_portable_to_lab")),
        axis=1,
    )
    return matrix.sort_values(["parameter", "skor_kelayakan"], ascending=[True, False])


SUBSCRIPT_TRANSLATION = str.maketrans("0123456789", "₀₁₂₃₄₅₆₇₈₉")

ACADEMIC_COLUMN_LABELS = {
    "parameter": "Parameter",
    "alat": "Alat",
    "n": "n (jumlah sampel)",
    "bias": "ē (bias)",
    "MAE": "MAE (galat absolut rata-rata)",
    "RMSE": "RMSE (akar rerata kuadrat galat)",
    "MAPE_pct": "MAPE (%)",
    "nRMSE_range_pct": "nRMSE (%)",
    "Pearson_r": "r (Pearson)",
    "Pearson_p": "p_r (p-value Pearson)",
    "Spearman_rho": "ρ (Spearman)",
    "Spearman_p": "p_ρ (p-value Spearman)",
    "R2_portable_to_lab": "R² (kalibrasi ŷ_lab terhadap x_portabel)",
    "intercept_portable_to_lab": "β₀ (intersep)",
    "slope_portable_to_lab": "β₁ (koefisien x_portabel)",
    "persamaan_regresi_linear": "ŷ_lab = β₀ + β₁x (model regresi linear)",
    "skor_kelayakan": "Skor kelayakan",
    "rekomendasi": "Rekomendasi",
    "persamaan_kalibrasi_lab": "ŷ_lab = β₀ + β₁x (persamaan kalibrasi)",
    "Y": "Y (variabel respons)",
    "jumlah_prediktor": "p (jumlah prediktor)",
    "R2": "R² (koefisien determinasi)",
    "Adj_R2": "R²_adj (koefisien determinasi terkoreksi)",
    "catatan": "Catatan",
    "notasi": "βⱼ (notasi koefisien)",
    "variabel_model": "Xⱼ (notasi prediktor)",
    "suku_model": "βⱼXⱼ (suku model)",
    "prediktor": "Prediktor asli",
    "koefisien": "β̂ⱼ (estimasi koefisien)",
    "prediksi": "Ŷ (prediksi model)",
    "residual": "e = Y - Ŷ (residual)",
    "abs_residual": "|e| (galat absolut)",
}

LINEAR_REGRESSION_LATEX = r"\hat{y}_{lab} = \beta_0 + \beta_1 x_{portabel} + \varepsilon"
MULTIPLE_REGRESSION_LATEX = r"\hat{Y} = \beta_0 + \beta_1X_1 + \beta_2X_2 + \cdots + \beta_pX_p + \varepsilon"


def academic_subscript(value: int | str) -> str:
    return str(value).translate(SUBSCRIPT_TRANSLATION)


def beta_symbol(index: int) -> str:
    return f"β{academic_subscript(index)}"


def x_symbol(index: int) -> str:
    return f"X{academic_subscript(index)}"


def linear_regression_equation(intercept: float, slope: float) -> str:
    if pd.isna(intercept) or pd.isna(slope):
        return "Tidak cukup data"
    sign = "+" if slope >= 0 else "-"
    return f"ŷ_lab = β₀ + β₁x_portabel = {intercept:.3f} {sign} {abs(slope):.3f} × x_portabel"


def multiple_regression_formula(predictor_count: int) -> str:
    if predictor_count <= 0:
        return f"Ŷ = {beta_symbol(0)} + ε"
    if predictor_count <= 3:
        terms = " + ".join(f"{beta_symbol(index)}{x_symbol(index)}" for index in range(1, predictor_count + 1))
    else:
        first_terms = " + ".join(f"{beta_symbol(index)}{x_symbol(index)}" for index in range(1, 4))
        terms = f"{first_terms} + ... + {beta_symbol(predictor_count)}{x_symbol(predictor_count)}"
    return f"Ŷ = {beta_symbol(0)} + {terms} + ε"


def coefficient_table_from_model(predictors: Iterable[str], coefficients: Iterable[float], intercept: float) -> pd.DataFrame:
    records = []
    for index, (predictor, coefficient) in enumerate(zip(predictors, coefficients), start=1):
        beta = beta_symbol(index)
        variable = x_symbol(index)
        records.append(
            {
                "notasi": beta,
                "variabel_model": variable,
                "suku_model": f"{beta}{variable}",
                "prediktor": predictor,
                "koefisien": coefficient,
            }
        )
    records.append(
        {
            "notasi": beta_symbol(0),
            "variabel_model": "",
            "suku_model": beta_symbol(0),
            "prediktor": "intercept",
            "koefisien": intercept,
        }
    )
    return pd.DataFrame(records)


def calibration_text(intercept: float, slope: float) -> str:
    if pd.isna(intercept) or pd.isna(slope):
        return "Tidak cukup data"
    return f"{linear_regression_equation(intercept, slope)} (persamaan kalibrasi linear)"


def format_p(value: float | None) -> str:
    if value is None or pd.isna(value):
        return "-"
    if value < 0.001:
        return "<0.001"
    return f"{value:.3f}"


def categorical_tests(df: pd.DataFrame, value_col: str, group_cols: Iterable[str]) -> pd.DataFrame:
    rows = []
    for group_col in group_cols:
        if group_col not in df.columns:
            continue
        temp = df[[value_col, group_col]].dropna()
        temp = temp[temp[group_col].astype(str).str.strip().ne("")]
        groups = [group[value_col].to_numpy(dtype=float) for _, group in temp.groupby(group_col) if len(group) >= 2]
        total_groups = temp[group_col].nunique()
        if len(groups) < 2:
            rows.append(
                {
                    "faktor": group_col,
                    "jumlah_grup": int(total_groups),
                    "ANOVA_F": np.nan,
                    "ANOVA_p": np.nan,
                    "Kruskal_H": np.nan,
                    "Kruskal_p": np.nan,
                    "catatan": "Butuh minimal 2 grup dengan n >= 2.",
                }
            )
            continue
        if stats is None:
            rows.append(
                {
                    "faktor": group_col,
                    "jumlah_grup": int(total_groups),
                    "ANOVA_F": np.nan,
                    "ANOVA_p": np.nan,
                    "Kruskal_H": np.nan,
                    "Kruskal_p": np.nan,
                    "catatan": "Install scipy untuk ANOVA/Kruskal.",
                }
            )
            continue
        anova = stats.f_oneway(*groups)
        kruskal = stats.kruskal(*groups)
        rows.append(
            {
                "faktor": group_col,
                "jumlah_grup": int(total_groups),
                "ANOVA_F": float(anova.statistic),
                "ANOVA_p": float(anova.pvalue),
                "Kruskal_H": float(kruskal.statistic),
                "Kruskal_p": float(kruskal.pvalue),
                "catatan": "Signifikan bila p < 0.05; cek ukuran sampel per grup.",
            }
        )
    return pd.DataFrame(rows)


def numeric_factor_correlations(df: pd.DataFrame, value_col: str, factor_cols: Iterable[str]) -> pd.DataFrame:
    rows = []
    for col in factor_cols:
        if col not in df.columns:
            continue
        pair = numeric_pair(df, col, value_col)
        if len(pair) < 3:
            continue
        pearson_r, pearson_p = pearson(pair[col], pair[value_col])
        spearman_r, spearman_p = spearman(pair[col], pair[value_col])
        rows.append(
            {
                "faktor": col,
                "n": len(pair),
                "Pearson_r": pearson_r,
                "Pearson_p": pearson_p,
                "Spearman_rho": spearman_r,
                "Spearman_p": spearman_p,
            }
        )
    return pd.DataFrame(rows)


def multiple_regression(
    df: pd.DataFrame,
    target_col: str,
    numeric_cols: list[str],
    category_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, float | str]]:
    if LinearRegression is None:
        return pd.DataFrame(), {"catatan": "Install scikit-learn untuk regresi berganda."}

    category_cols = category_cols or []
    use_cols = [target_col] + [col for col in numeric_cols if col in df.columns] + [col for col in category_cols if col in df.columns]
    temp = df[use_cols].copy()
    for col in numeric_cols:
        if col in temp:
            temp[col] = to_number(temp[col])
    temp = temp.dropna(subset=[target_col])
    temp = temp.dropna(axis=1, how="all")
    temp = temp.dropna()
    if len(temp) < 5:
        return pd.DataFrame(), {"catatan": "Data terlalu sedikit setelah drop missing value."}

    y = temp[target_col].astype(float)
    x_num = temp[[col for col in numeric_cols if col in temp.columns]].astype(float)
    parts = [x_num]
    if category_cols:
        x_cat = pd.get_dummies(temp[[col for col in category_cols if col in temp.columns]].astype(str), drop_first=True)
        parts.append(x_cat)
    x = pd.concat(parts, axis=1)
    x = x.loc[:, x.nunique(dropna=False) > 1]
    if x.empty or len(temp) <= len(x.columns) + 1:
        return pd.DataFrame(), {"catatan": "Jumlah prediktor terlalu banyak dibanding jumlah sampel."}

    model = LinearRegression()
    model.fit(x, y)
    pred = model.predict(x)
    r2 = r2_score(y, pred) if r2_score is not None else np.nan
    adj_r2 = 1 - (1 - r2) * (len(y) - 1) / max(1, len(y) - x.shape[1] - 1)
    rmse = np.sqrt(mean_squared_error(y, pred)) if mean_squared_error is not None else np.nan
    mae = mean_absolute_error(y, pred) if mean_absolute_error is not None else np.nan
    coef = coefficient_table_from_model(x.columns, model.coef_, model.intercept_)
    summary = {
        "n": len(y),
        "jumlah_prediktor": x.shape[1],
        "R2": r2,
        "Adj_R2": adj_r2,
        "MAE": mae,
        "RMSE": rmse,
        "formula": multiple_regression_formula(x.shape[1]),
    }
    return coef.sort_values("koefisien", key=lambda s: s.abs(), ascending=False).reset_index(drop=True), summary


def regression_with_prediction(
    df: pd.DataFrame,
    target_col: str,
    numeric_cols: list[str],
    category_cols: list[str] | None = None,
) -> tuple[pd.DataFrame, dict[str, float | str], pd.DataFrame]:
    if LinearRegression is None:
        return pd.DataFrame(), {"catatan": "Install scikit-learn untuk regresi berganda."}, pd.DataFrame()

    category_cols = category_cols or []
    use_cols = [
        "SPT",
        "unit_lahan",
        "vegetasi",
        target_col,
        *[col for col in numeric_cols if col in df.columns],
        *[col for col in category_cols if col in df.columns],
    ]
    use_cols = list(dict.fromkeys(use_cols))
    temp = df[use_cols].copy()
    for col in [target_col, *numeric_cols]:
        if col in temp:
            temp[col] = to_number(temp[col])
    temp = temp.dropna(subset=[target_col])
    temp = temp.dropna(axis=1, how="all")
    model_data = temp.dropna().copy()
    if len(model_data) < 6:
        return pd.DataFrame(), {"catatan": "Data terlalu sedikit setelah missing value dibuang."}, pd.DataFrame()

    y = model_data[target_col].astype(float)
    x_num_cols = [col for col in numeric_cols if col in model_data.columns and col != target_col]
    x_num = model_data[x_num_cols].astype(float)
    parts = [x_num]
    if category_cols:
        cat_cols = [col for col in category_cols if col in model_data.columns]
        if cat_cols:
            parts.append(pd.get_dummies(model_data[cat_cols].astype(str), drop_first=True))
    x = pd.concat(parts, axis=1)
    x = x.loc[:, x.nunique(dropna=False) > 1]
    if x.empty:
        return pd.DataFrame(), {"catatan": "Tidak ada prediktor valid setelah data dibersihkan."}, pd.DataFrame()
    if len(model_data) <= len(x.columns) + 1:
        return (
            pd.DataFrame(),
            {"catatan": "Jumlah prediktor terlalu banyak dibanding jumlah sampel. Kurangi prediktor atau kategori."},
            pd.DataFrame(),
        )

    model = LinearRegression()
    model.fit(x, y)
    y_pred = model.predict(x)
    residual = y - y_pred
    r2 = r2_score(y, y_pred) if r2_score is not None else np.nan
    adj_r2 = 1 - (1 - r2) * (len(y) - 1) / max(1, len(y) - x.shape[1] - 1)
    rmse = np.sqrt(mean_squared_error(y, y_pred)) if mean_squared_error is not None else np.nan
    mae = mean_absolute_error(y, y_pred) if mean_absolute_error is not None else np.nan

    coef = coefficient_table_from_model(x.columns, model.coef_, model.intercept_)
    coef = coef.sort_values("koefisien", key=lambda s: s.abs(), ascending=False).reset_index(drop=True)
    prediction = model_data[["SPT", "unit_lahan", "vegetasi", target_col]].copy()
    prediction["prediksi"] = y_pred
    prediction["residual"] = residual.to_numpy()
    prediction["abs_residual"] = prediction["residual"].abs()
    summary = {
        "n": len(y),
        "jumlah_prediktor": x.shape[1],
        "R2": r2,
        "Adj_R2": adj_r2,
        "MAE": mae,
        "RMSE": rmse,
        "formula": multiple_regression_formula(x.shape[1]),
    }
    return coef, summary, prediction


def filter_errors(errors: pd.DataFrame, parameters: list[str], devices: list[str], spts: list[str]) -> pd.DataFrame:
    filtered = errors.copy()
    if parameters:
        filtered = filtered[filtered["parameter"].isin(parameters)]
    if devices:
        filtered = filtered[filtered["alat"].isin(devices)]
    if spts:
        filtered = filtered[filtered["SPT"].isin(spts)]
    return filtered.reset_index(drop=True)


def clean_table_for_display(df: pd.DataFrame) -> pd.DataFrame:
    return df.replace([np.inf, -np.inf], np.nan)


def academic_display_table(
    df: pd.DataFrame,
    columns: list[str] | None = None,
    *,
    include_linear_equation: bool = False,
) -> pd.DataFrame:
    selected = df.copy() if columns is None else df[[col for col in columns if col in df.columns]].copy()
    if (
        include_linear_equation
        and "intercept_portable_to_lab" in selected.columns
        and "slope_portable_to_lab" in selected.columns
    ):
        selected["persamaan_regresi_linear"] = selected.apply(
            lambda row: linear_regression_equation(
                row["intercept_portable_to_lab"],
                row["slope_portable_to_lab"],
            ),
            axis=1,
        )
    return clean_table_for_display(selected).rename(columns=ACADEMIC_COLUMN_LABELS)


def coefficient_display_table(coef: pd.DataFrame) -> pd.DataFrame:
    display_cols = ["notasi", "variabel_model", "suku_model", "prediktor", "koefisien"]
    return academic_display_table(coef, display_cols)


def error_predictor_options(target_spec: dict[str, object], clean: pd.DataFrame) -> list[str]:
    device_predictors = DEVICE_NUMERIC_PREDICTORS.get(str(target_spec["device"]), [])
    options = [
        *device_predictors,
        *SOIL_NUMERIC_PREDICTORS,
    ]
    return [col for col in dict.fromkeys(options) if col in clean.columns and col != target_spec["target"]]


# ---------------------------------------------------------------------------
# Tampilan (UI)
# ---------------------------------------------------------------------------

# Palet kategorikal tervalidasi (urutan tetap, aman buta warna untuk seri berdampingan).
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
DEVICE_COLORS = {"Portabel 1": PALETTE[0], "Portabel 2": PALETTE[1]}
SIGN_COLORS = {"Positif": "#257de0", "Negatif": "#ec4647"}
INK = "#191919"
INK_2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
FONT_STACK = 'system-ui, -apple-system, "Segoe UI", Roboto, sans-serif'

STATUS_STYLES = {
    "Layak estimasi setelah kalibrasi": {
        "short": "Layak estimasi",
        "badge": "green",
        "icon": ":material/check_circle:",
        "hex": "#0aac23",
    },
    "Layak screening, wajib kalibrasi lokal": {
        "short": "Screening + kalibrasi",
        "badge": "yellow",
        "icon": ":material/tune:",
        "hex": "#fbb315",
    },
    "Terbatas, hanya indikasi kasar": {
        "short": "Indikasi kasar",
        "badge": "orange",
        "icon": ":material/warning:",
        "hex": "#f18a59",
    },
    "Tidak disarankan untuk keputusan dosis": {
        "short": "Tidak disarankan",
        "badge": "red",
        "icon": ":material/block:",
        "hex": "#dc3c3d",
    },
}
SCORE_THRESHOLDS = [
    (75, "Layak estimasi", "#0aac23"),
    (55, "Screening", "#e59f00"),
    (35, "Terbatas", "#dc3c3d"),
]


LAB_LABELS = {
    "pH_lab": "pH",
    "NH4_N_lab": "N-NH₄ (ppm)",
    "NO3_N_lab": "N-NO₃ (ppm)",
    "P_lab": "P (ppm)",
    "K_lab": "K (ppm)",
    "kadar_air_lab_pct": "Kadar air (%)",
    "pasir_pct": "Pasir (%)",
    "debu_pct": "Debu (%)",
    "liat_pct": "Liat (%)",
    "C_organik_pct": "C-organik (%)",
}

VAR_LABELS = {
    "pH_portabel_1": "pH · Portabel 1",
    "pH_portabel_2": "pH · Portabel 2",
    "N_portabel_1": "N · Portabel 1",
    "N_portabel_2": "N · Portabel 2",
    "P_portabel_1": "P · Portabel 1",
    "P_portabel_2": "P · Portabel 2",
    "K_portabel_1": "K · Portabel 1",
    "K_portabel_2": "K · Portabel 2",
    "kadar_air_portabel_pct": "Kelembapan · Portabel 2",
    "kelembapan_portabel_2": "Kelembapan · Portabel 2",
    "pasir_pct": "Pasir (%)",
    "debu_pct": "Debu (%)",
    "liat_pct": "Liat (%)",
    "C_organik_pct": "C-organik (%)",
    "SPT": "SPT",
    "satuan_tanah": "Satuan tanah",
    "landform": "Landform",
    "bahan_induk": "Bahan induk",
    "tekstur_kelas": "Kelas tekstur",
    "C_organik_kelas": "Kelas C-organik",
    "vegetasi": "Vegetasi",
}

PARAMETER_ORDER = ["pH", "N-NH4", "N-NO3", "P", "K", "Kelembapan"]
PARAMETER_UNITS = {"pH": "", "N-NH4": "ppm", "N-NO3": "ppm", "P": "ppm", "K": "ppm", "Kelembapan": "%"}

GLOSSARY = """
**r (Pearson)** — kekuatan hubungan linear lab vs portabel (−1 s.d. 1). |r| ≥ 0,6 tergolong kuat.

**ρ (Spearman)** — hubungan monoton berbasis peringkat; tahan terhadap pencilan.

**Bias (ē)** — rata-rata *portabel − lab*. Positif = alat cenderung membaca lebih tinggi.

**MAE / RMSE** — besar galat rata-rata dalam satuan parameter. RMSE lebih menghukum galat besar.

**nRMSE (%)** — RMSE dibagi rentang nilai lab, sehingga bisa dibandingkan antar parameter.

**R²** — proporsi variasi yang dijelaskan model (0–1).

**Skor kelayakan** — 45% korelasi + 35% (1 − nRMSE) + 20% (1 − bias relatif), skala 0–100.
"""

CSS = """
<style>
.block-container {padding-top: 1.4rem; padding-bottom: 2.5rem; max-width: 1440px;}
[data-testid="stHeader"] {background: transparent;}
.hero {
  background: linear-gradient(120deg, #1f3328 0%, #2f5239 60%, #5b5a3c 100%);
  color: #fff; border-radius: 14px; padding: 18px 26px 16px; margin-bottom: .4rem;
  box-shadow: 0 4px 16px rgba(31, 51, 40, .16);
}
.hero-eyebrow {font-size: .7rem; text-transform: uppercase; letter-spacing: .14em; opacity: .7; font-weight: 600; margin-bottom: 4px;}
.hero-title {font-size: 1.5rem; font-weight: 650; line-height: 1.25; letter-spacing: -.01em;}
.hero-sub {margin-top: 4px; font-size: .92rem; opacity: .88;}
.hero-chips {margin-top: 12px; display: flex; gap: 8px; flex-wrap: wrap;}
.hero-chip {
  background: rgba(255,255,255,.08); border: 1px solid rgba(255,255,255,.22);
  padding: 2px 11px; border-radius: 999px; font-size: .78rem; white-space: nowrap;
}
.sec-title {font-size: 1.05rem; font-weight: 650; color: #191919; margin: .35rem 0 0;}
.sec-sub {font-size: .83rem; color: #666; margin: .1rem 0 .45rem;}
.chart-title {font-size: .93rem; font-weight: 600; color: #191919; margin: 0;}
.chart-sub {font-size: .78rem; color: #666; margin: 0 0 .1rem;}
.insight {
  border-left: 4px solid var(--accent, #3d6b45); background: #f4f7f2;
  padding: 10px 14px; border-radius: 8px; font-size: .9rem; color: #191919; line-height: 1.55;
}
.insight ul {margin: .2rem 0 0 1.1rem; padding: 0;}
.insight li {margin: .1rem 0;}
.card-param {font-size: .78rem; text-transform: uppercase; letter-spacing: .06em; color: #666; font-weight: 600;}
.card-device {font-size: 1.02rem; font-weight: 650; color: #191919;}
.card-score {font-size: 1.9rem; font-weight: 700; color: #191919; line-height: 1.1; margin-top: 4px;}
.card-score span {font-size: .85rem; color: #666; font-weight: 500;}
.card-meta {font-size: .76rem; color: #666; margin-top: 2px;}
[data-testid="stMetricValue"] {font-size: 1.45rem;}
[data-testid="stMetricLabel"] p {font-size: .82rem;}
.stTabs [data-baseweb="tab-list"] {gap: 6px;}
.stTabs [data-baseweb="tab"] {padding-left: 4px; padding-right: 4px;}
</style>
"""


def setup_plotly_theme() -> None:
    import plotly.graph_objects as go
    import plotly.io as pio

    template = go.layout.Template(pio.templates["plotly_white"])
    template.layout.update(
        font={"family": FONT_STACK, "size": 12, "color": INK_2},
        colorway=PALETTE,
        margin={"l": 8, "r": 12, "t": 36, "b": 8},
        legend={
            "orientation": "h",
            "yanchor": "bottom",
            "y": 1.01,
            "xanchor": "left",
            "x": 0,
            "title": {"text": ""},
            "font": {"size": 11, "color": INK_2},
        },
        hoverlabel={"bgcolor": "white", "bordercolor": AXIS, "font": {"size": 12, "color": INK, "family": FONT_STACK}},
        barcornerradius=4,
        bargap=0.3,
        plot_bgcolor="white",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    for axis in (template.layout.xaxis, template.layout.yaxis):
        axis.update(
            gridcolor=GRID,
            linecolor=AXIS,
            zerolinecolor=AXIS,
            tickfont={"size": 11, "color": INK_2},
            title={"font": {"size": 12, "color": INK_2}},
        )
    pio.templates["soil"] = template
    px.defaults.template = "soil"
    px.defaults.color_discrete_sequence = PALETTE


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


def section_title(title: str, subtitle: str | None = None) -> None:
    html = f"<div class='sec-title'>{title}</div>"
    if subtitle:
        html += f"<div class='sec-sub'>{subtitle}</div>"
    st.markdown(html, unsafe_allow_html=True)


def chart_title(title: str, subtitle: str | None = None) -> None:
    html = f"<div class='chart-title'>{title}</div>"
    if subtitle:
        html += f"<div class='chart-sub'>{subtitle}</div>"
    st.markdown(html, unsafe_allow_html=True)


def insight_box(body_html: str, accent: str = "#3d6b45") -> None:
    st.markdown(f"<div class='insight' style='--accent:{accent}'>{body_html}</div>", unsafe_allow_html=True)


def show_chart(fig, height: int = 340, key: str | None = None) -> None:
    show_legend = fig.layout.showlegend is not False and len(fig.data) > 1
    fig.update_layout(
        height=height,
        title_text="",
        legend_title_text="",
        margin={"t": 36 if show_legend else 10},
    )
    st.plotly_chart(
        fig,
        width="stretch",
        key=key,
        config={"displaylogo": False, "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"]},
    )


def show_table(df: pd.DataFrame, height: int | None = None, progress_cols: Iterable[str] = ()) -> None:
    progress_cols = set(progress_cols)
    config = {}
    float_cols = [col for col in df.columns if col not in progress_cols and pd.api.types.is_float_dtype(df[col])]
    has_missing = bool(df.isna().to_numpy().any())
    for col in df.columns:
        if col in progress_cols:
            config[col] = st.column_config.ProgressColumn(col, min_value=0, max_value=100, format="%.0f")
        elif col in float_cols and not has_missing:
            fmt = "%.4f" if "p-value" in str(col) else "%.3f"
            config[col] = st.column_config.NumberColumn(col, format=fmt)
    data = df
    if has_missing:
        data = df.copy()
        for col in data.columns:
            if col in float_cols:
                pattern = "{:.4f}" if "p-value" in str(col) else "{:.3f}"
                data[col] = data[col].map(lambda v, pattern=pattern: "–" if pd.isna(v) else pattern.format(v))
            elif col not in progress_cols:
                data[col] = data[col].map(lambda v: "–" if v is None or (not isinstance(v, str) and pd.isna(v)) else v)
    kwargs = {"height": height} if height else {}
    st.dataframe(data, width="stretch", hide_index=True, column_config=config, **kwargs)


def spt_order(values: Iterable[object]) -> list[str]:
    def sort_key(value: object) -> tuple[int, str]:
        text = str(value)
        return (int(text), text) if text.isdigit() else (10**6, text)

    return sorted({str(value) for value in values if str(value) != ""}, key=sort_key)


def sample_label(df: pd.DataFrame, max_len: int = 26) -> pd.Series:
    vegetation = df["vegetasi"].astype(str).map(lambda text: text if len(text) <= max_len else text[: max_len - 1].rstrip(" ,") + "…")
    return "SPT " + df["SPT"].astype(str) + "." + df["unit_lahan"].astype(str) + " · " + vegetation


def status_style(label: str) -> dict[str, str]:
    return STATUS_STYLES.get(label, {"short": label, "badge": "gray", "icon": ":material/help:", "hex": "#999999"})


def short_calibration(intercept: float, slope: float) -> str:
    if pd.isna(intercept) or pd.isna(slope):
        return "Tidak cukup data"
    sign = "+" if slope >= 0 else "−"
    return f"ŷ_lab = {intercept:.3f} {sign} {abs(slope):.3f}·x"


def corr_strength(r: float) -> str:
    if pd.isna(r):
        return "tidak terhitung"
    value = abs(r)
    if value < 0.2:
        level = "sangat lemah"
    elif value < 0.4:
        level = "lemah"
    elif value < 0.6:
        level = "sedang"
    elif value < 0.8:
        level = "kuat"
    else:
        level = "sangat kuat"
    direction = "positif" if r >= 0 else "negatif"
    return f"{level} dan {direction}"


def r2_strength(r2: float) -> str:
    if pd.isna(r2):
        return "tidak terhitung"
    if r2 >= 0.7:
        return "kuat"
    if r2 >= 0.4:
        return "sedang"
    if r2 >= 0.2:
        return "lemah"
    return "sangat lemah"


def fmt_num(value: float, digits: int = 3) -> str:
    if value is None or pd.isna(value):
        return "-"
    return f"{value:,.{digits}f}"


def stable_selectbox(container, label: str, options: list[str], key: str, index: int = 0, **kwargs):
    if not options:
        return None
    safe_index = min(max(index, 0), len(options) - 1)
    if st.session_state.get(key) not in options:
        st.session_state[key] = options[safe_index]
    return container.selectbox(label, options, key=key, **kwargs)


def stable_multiselect(
    container,
    label: str,
    options: list[str],
    key: str,
    default: list[str] | None = None,
    **kwargs,
):
    default = options if default is None else default
    if key in st.session_state:
        st.session_state[key] = [item for item in st.session_state[key] if item in options]
        return container.multiselect(label, options, key=key, **kwargs)
    return container.multiselect(label, options, default=default, key=key, **kwargs)


def stable_choice(container, label: str, options: list[str], key: str, widget: str = "segmented", **kwargs):
    """Segmented control / pills yang selalu punya pilihan valid dan tidak bisa kosong."""
    if not options:
        return None
    if st.session_state.get(key) not in options:
        st.session_state[key] = options[0]
    factory = container.segmented_control if widget == "segmented" else container.pills
    value = factory(label, options, key=key, selection_mode="single", **kwargs)
    return value if value in options else options[0]


# ---------------------------------------------------------------------------
# Komponen grafik
# ---------------------------------------------------------------------------


def score_chart(matrix: pd.DataFrame, height: int = 340):
    plot_df = matrix.copy()
    plot_df["status"] = plot_df["rekomendasi"].map(lambda label: status_style(label)["short"])
    fig = px.bar(
        plot_df,
        x="parameter",
        y="skor_kelayakan",
        color="alat",
        barmode="group",
        color_discrete_map=DEVICE_COLORS,
        category_orders={"parameter": PARAMETER_ORDER},
        text=plot_df["skor_kelayakan"].round(0),
        hover_data={"status": True, "Pearson_r": ":.3f", "nRMSE_range_pct": ":.1f", "skor_kelayakan": ":.1f"},
        labels={
            "skor_kelayakan": "Skor kelayakan",
            "parameter": "",
            "alat": "Alat",
            "status": "Status",
            "Pearson_r": "r",
            "nRMSE_range_pct": "nRMSE (%)",
        },
    )
    fig.update_traces(textposition="outside", textfont={"size": 11, "color": INK}, cliponaxis=False)
    for value, label, color in SCORE_THRESHOLDS:
        fig.add_hline(y=value, line_dash="dot", line_color=color, line_width=1.2)
        fig.add_annotation(
            x=1.01,
            xref="paper",
            xanchor="left",
            y=value,
            yref="y",
            text=f"{label}<br>≥ {value}",
            showarrow=False,
            align="left",
            font={"size": 10, "color": color},
        )
    fig.update_yaxes(range=[0, 105])
    fig.update_layout(margin={"r": 78})
    return fig


def render_best_cards(best: pd.DataFrame) -> None:
    if best.empty:
        return
    best = best.set_index("parameter").reindex([p for p in PARAMETER_ORDER if p in set(best["parameter"])]).reset_index()
    columns = st.columns(len(best))
    for column, (_, row) in zip(columns, best.iterrows()):
        style = status_style(row["rekomendasi"])
        unit = PARAMETER_UNITS.get(row["parameter"], "")
        with column.container(border=True):
            st.markdown(
                f"<div class='card-param'>{row['parameter']}</div>"
                f"<div class='card-device'>{row['alat']}</div>"
                f"<div class='card-score'>{row['skor_kelayakan']:.0f}<span> / 100</span></div>",
                unsafe_allow_html=True,
            )
            st.progress(min(max(float(row["skor_kelayakan"]) / 100, 0.0), 1.0))
            st.badge(style["short"], icon=style["icon"], color=style["badge"])
            st.markdown(
                f"<div class='card-meta'>r = {fmt_num(row['Pearson_r'], 2)} · MAE {fmt_num(row['MAE'], 2)} {unit}</div>",
                unsafe_allow_html=True,
            )


def overview_insight(matrix: pd.DataFrame) -> None:
    if matrix.empty:
        return
    total = len(matrix)
    usable = matrix["skor_kelayakan"].ge(55).sum()
    top = matrix.sort_values("skor_kelayakan", ascending=False).iloc[0]
    best = matrix.sort_values("skor_kelayakan", ascending=False).groupby("parameter").first()
    device_wins = best["alat"].value_counts()
    leader = device_wins.index[0]
    avoid = matrix[matrix["rekomendasi"].eq("Tidak disarankan untuk keputusan dosis")]
    avoid_text = ", ".join(f"{r.parameter} ({r.alat})" for r in avoid.itertuples()) or "tidak ada"
    items = [
        f"<b>{usable} dari {total}</b> kombinasi parameter–alat mencapai skor ≥ 55 (layak screening atau lebih), "
        "dengan syarat dikalibrasi lokal.",
        f"Skor tertinggi: <b>{top['parameter']} – {top['alat']}</b> ({top['skor_kelayakan']:.0f}/100, "
        f"r = {fmt_num(top['Pearson_r'], 2)}).",
        f"<b>{leader}</b> menjadi alat terbaik pada <b>{device_wins.iloc[0]} dari {len(best)}</b> parameter.",
        f"Jangan dipakai sebagai dasar dosis: <b>{avoid_text}</b>.",
    ]
    insight_box("<b>Temuan utama</b><ul>" + "".join(f"<li>{item}</li>" for item in items) + "</ul>")


def render_lab_distribution(clean: pd.DataFrame) -> None:
    available = [col for col in LAB_LABELS if col in clean.columns]
    if not available:
        st.info("Kolom laboratorium tidak ditemukan.")
        return

    selected = stable_choice(
        st,
        "Parameter laboratorium",
        available,
        key="lab_dist_param",
        widget="pills",
        format_func=lambda col: LAB_LABELS[col],
    )
    left, right = st.columns([3, 2], gap="medium")
    with left:
        plot_df = clean[["SPT", "unit_lahan", "vegetasi", selected]].copy()
        plot_df[selected] = to_number(plot_df[selected])
        plot_df = plot_df.dropna(subset=[selected])
        chart_title(f"{LAB_LABELS[selected]} per SPT", "Setiap titik = satu sampel; kotak = kuartil dan median.")
        fig = px.box(
            plot_df,
            x="SPT",
            y=selected,
            points="all",
            hover_data=["unit_lahan", "vegetasi"],
            category_orders={"SPT": spt_order(plot_df["SPT"])},
            labels={selected: LAB_LABELS[selected], "SPT": "SPT"},
        )
        fig.update_traces(
            marker={"size": 8, "color": PALETTE[0], "line": {"width": 1.5, "color": "white"}},
            line={"color": PALETTE[0], "width": 1.5},
            fillcolor="rgba(37,125,224,0.12)",
            jitter=0.35,
        )
        show_chart(fig, height=360, key="lab_box")
    with right:
        chart_title("Statistik deskriptif laboratorium", "Semua parameter, seluruh sampel.")
        numeric = clean[available].apply(to_number)
        desc = pd.DataFrame(
            {
                "Parameter": [LAB_LABELS[col] for col in available],
                "n": numeric.count().to_numpy(),
                "Rata-rata": numeric.mean().to_numpy(),
                "SD": numeric.std().to_numpy(),
                "Min": numeric.min().to_numpy(),
                "Median": numeric.median().to_numpy(),
                "Maks": numeric.max().to_numpy(),
            }
        )
        show_table(desc, height=390)


def class_bar(clean: pd.DataFrame, col: str, order: list[str] | None = None):
    counts = clean[col].dropna().astype(str).str.strip()
    counts = counts[counts.ne("")].value_counts()
    if counts.empty:
        return None
    plot_df = counts.rename_axis("kelas").reset_index(name="jumlah")
    if order:
        plot_df["kelas"] = pd.Categorical(plot_df["kelas"], [o for o in order if o in set(plot_df["kelas"])] + [k for k in plot_df["kelas"] if k not in order])
        plot_df = plot_df.sort_values("kelas")
    else:
        plot_df = plot_df.sort_values("jumlah")
    fig = px.bar(plot_df, x="jumlah", y="kelas", orientation="h", text="jumlah", labels={"jumlah": "Jumlah sampel", "kelas": ""})
    fig.update_traces(marker_color=PALETTE[0], textposition="outside", textfont={"color": INK}, cliponaxis=False)
    fig.update_xaxes(showgrid=False, showticklabels=False, title="", range=[0, float(plot_df["jumlah"].max()) * 1.18])
    return fig


def render_soil_character(clean: pd.DataFrame) -> None:
    c1, c2, c3 = st.columns([1, 1, 1.3], gap="medium")
    with c1:
        chart_title("Kelas tekstur", "Jumlah sampel per kelas.")
        fig = class_bar(clean, "tekstur_kelas") if "tekstur_kelas" in clean.columns else None
        if fig is None:
            st.caption("Data kelas tekstur belum tersedia.")
        else:
            show_chart(fig, height=280, key="class_texture")
    with c2:
        chart_title("Kelas C-organik", "Diurutkan dari sangat rendah ke sangat tinggi.")
        order = ["Sangat Rendah", "Rendah", "Sedang", "Tinggi", "Sangat Tinggi"]
        fig = class_bar(clean, "C_organik_kelas", order) if "C_organik_kelas" in clean.columns else None
        if fig is None:
            st.caption("Data kelas C-organik belum tersedia.")
        else:
            fig.update_yaxes(autorange="reversed")
            show_chart(fig, height=280, key="class_corg")
    with c3:
        chart_title("Komposisi fraksi tanah per SPT", "Rata-rata pasir, debu, dan liat (%).")
        frac_cols = [col for col in ["pasir_pct", "debu_pct", "liat_pct"] if col in clean.columns]
        if not frac_cols:
            st.caption("Data fraksi tekstur belum tersedia.")
            return
        frac = clean[["SPT", *frac_cols]].copy()
        frac[frac_cols] = frac[frac_cols].apply(to_number)
        frac = frac.groupby("SPT", as_index=False)[frac_cols].mean().melt(id_vars="SPT", var_name="fraksi", value_name="persen")
        frac["fraksi"] = frac["fraksi"].map({"pasir_pct": "Pasir", "debu_pct": "Debu", "liat_pct": "Liat"})
        fig = px.bar(
            frac,
            x="persen",
            y="SPT",
            color="fraksi",
            orientation="h",
            category_orders={"SPT": spt_order(frac["SPT"])[::-1], "fraksi": ["Pasir", "Debu", "Liat"]},
            color_discrete_sequence=[PALETTE[3], PALETTE[2], PALETTE[1]],
            hover_data={"persen": ":.1f"},
            labels={"persen": "Persen (%)", "SPT": "SPT", "fraksi": "Fraksi"},
        )
        fig.update_traces(marker_line_color="white", marker_line_width=2)
        fig.update_layout(barmode="stack", bargap=0.35)
        show_chart(fig, height=280, key="frac_stack")


def render_replicate_variability(rep_summary: pd.DataFrame) -> None:
    if rep_summary.empty:
        st.info("Data ulangan alat portabel tidak tersedia.")
        return
    plot_df = rep_summary.dropna(subset=["cv_pct"]).copy()
    if plot_df.empty:
        st.info("CV ulangan tidak dapat dihitung.")
        return
    plot_df["alat"] = np.where(plot_df["variabel"].str.endswith("_1"), "Portabel 1", "Portabel 2")
    plot_df["variabel_label"] = plot_df["variabel"].map(lambda col: VAR_LABELS.get(col, col))

    left, right = st.columns([1, 1.4], gap="medium")
    with left:
        chart_title("Median CV ulangan per variabel", "Semakin kecil = pembacaan alat semakin konsisten.")
        med = plot_df.groupby(["variabel_label", "alat"], as_index=False)["cv_pct"].median()
        fig = px.bar(
            med.sort_values("cv_pct"),
            x="cv_pct",
            y="variabel_label",
            color="alat",
            orientation="h",
            color_discrete_map=DEVICE_COLORS,
            category_orders={"alat": list(DEVICE_COLORS)},
            text=med.sort_values("cv_pct")["cv_pct"].round(1),
            labels={"cv_pct": "Median CV (%)", "variabel_label": ""},
        )
        fig.update_traces(textposition="outside", textfont={"color": INK, "size": 11}, cliponaxis=False)
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        show_chart(fig, height=380, key="cv_median")
    with right:
        chart_title("15 pembacaan dengan variasi ulangan tertinggi", "Kandidat pengukuran ulang di lapangan.")
        top_df = plot_df.sort_values("cv_pct", ascending=False).head(15).copy()
        top_df["sampel"] = sample_label(top_df) + " — " + top_df["variabel_label"]
        fig = px.bar(
            top_df,
            x="cv_pct",
            y="sampel",
            color="alat",
            orientation="h",
            color_discrete_map=DEVICE_COLORS,
            category_orders={"alat": list(DEVICE_COLORS)},
            hover_data={"vegetasi": True, "rata_rata": ":.2f", "simpangan_baku": ":.2f", "rentang": ":.2f", "cv_pct": ":.1f"},
            labels={"cv_pct": "CV ulangan (%)", "sampel": "", "rata_rata": "Rata-rata", "simpangan_baku": "SD", "rentang": "Rentang"},
        )
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        show_chart(fig, height=380, key="cv_top")


def render_problem_map() -> None:
    section_title(
        "Peta analisis sesuai rumusan masalah",
        "Setiap rumusan masalah dihubungkan dengan data, metode, dan hasil yang dibaca.",
    )
    show_table(
        pd.DataFrame(
            [
                {
                    "Rumusan masalah": "Korelasi alat portabel dan laboratorium",
                    "Pertanyaan analisis": "Seberapa dekat bacaan portabel dengan hasil laboratorium?",
                    "Data yang dipakai": "Pasangan nilai lab dan portabel untuk pH, N, P, K, dan kelembapan",
                    "Metode": "r Pearson, ρ Spearman, regresi linear ŷ = β₀ + β₁x, MAE, RMSE",
                    "Output yang dibaca": "r, ρ, β₀, β₁, R², galat, bias alat, dan kesesuaian alat",
                    "Halaman": "Korelasi Lab-Portabel",
                },
                {
                    "Rumusan masalah": "Pengaruh tekstur dan C-organik terhadap kinerja alat",
                    "Pertanyaan analisis": "Seberapa baik bacaan alat portabel dan faktor tanah dapat menduga selisih alat-lab?",
                    "Data yang dipakai": "Y = galat portabel − lab; Xⱼ = bacaan portabel, tekstur, C-organik, SPT, vegetasi",
                    "Metode": "Regresi berganda Ŷ = β₀ + β₁X₁ + ... + βₚXₚ + ε",
                    "Output yang dibaca": "βⱼ, Xⱼ, R², RMSE, prediksi galat, dan residual model selisih",
                    "Halaman": "Regresi Berganda",
                },
                {
                    "Rumusan masalah": "Rekomendasi teknis penggunaan alat",
                    "Pertanyaan analisis": "Kapan alat portabel layak dipakai dan perlu dikalibrasi?",
                    "Data yang dipakai": "Hasil korelasi, galat, bias, skor kelayakan, dan persamaan kalibrasi",
                    "Metode": "Sintesis, matriks kelayakan, persamaan kalibrasi",
                    "Output yang dibaca": "Rekomendasi penggunaan alat dan arahan kalibrasi per parameter",
                    "Halaman": "Ringkasan → Kelayakan & rekomendasi",
                },
            ]
        )
    )


def matrix_display(matrix: pd.DataFrame) -> pd.DataFrame:
    display = matrix.copy()
    display["_urut"] = display["parameter"].map({name: i for i, name in enumerate(PARAMETER_ORDER)}).fillna(99)
    display = display.sort_values(["_urut", "skor_kelayakan"], ascending=[True, False])
    display["persamaan_kalibrasi_lab"] = display.apply(
        lambda row: short_calibration(row["intercept_portable_to_lab"], row["slope_portable_to_lab"]),
        axis=1,
    )
    cols = [
        "parameter",
        "alat",
        "n",
        "skor_kelayakan",
        "rekomendasi",
        "Pearson_r",
        "Spearman_rho",
        "bias",
        "MAE",
        "RMSE",
        "nRMSE_range_pct",
        "persamaan_kalibrasi_lab",
    ]
    return academic_display_table(display, cols)


def render_recommendations(matrix: pd.DataFrame) -> None:
    left, right = st.columns([3, 2], gap="medium")
    with left:
        chart_title("Skor kelayakan alat per parameter", "Garis putus-putus = ambang kategori rekomendasi.")
        show_chart(score_chart(matrix), height=360, key="score_chart")
    with right:
        with st.container(border=True):
            st.markdown("**SOP ringkas penggunaan alat portabel**")
            st.markdown(
                """
1. Ambil **≥ 5 ulangan** pada titik yang sama, gunakan rata-ratanya.
2. Catat kelembapan, tekstur, C-organik, SPT, dan vegetasi tiap sampel.
3. Pakai nilai portabel sebagai **screening**, lalu koreksi dengan persamaan kalibrasi.
4. Skor **< 55** → jangan jadikan dasar tunggal keputusan dosis.
5. Kalibrasi ulang bila pindah SPT, tekstur dominan, atau kelembapan berubah nyata.
6. Validasi lab untuk sampel bergalat tinggi, sangat liat, C-organik ekstrem, atau sangat basah.
                """
            )
    chart_title("Matriks kelayakan lengkap", "Diurutkan per parameter; persamaan kalibrasi memetakan bacaan portabel (x) ke nilai lab.")
    show_table(matrix_display(matrix), progress_cols=["Skor kelayakan"])


# ---------------------------------------------------------------------------
# Halaman
# ---------------------------------------------------------------------------


def render_overview(data: dict[str, pd.DataFrame]) -> None:
    clean = data["clean"]
    errors = data["errors"]
    matrix = recommendation_matrix(all_agreement_stats(clean))
    best = (
        matrix.sort_values("skor_kelayakan", ascending=False).groupby("parameter", as_index=False).first()
        if not matrix.empty
        else pd.DataFrame()
    )

    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Sampel tanah", f"{len(clean):,}", border=True, help="Baris data bersih setelah penggabungan semua sheet.")
    k2.metric("SPT", clean["SPT"].nunique(), border=True, help="Satuan peta tanah yang tercakup.")
    k3.metric("Jenis vegetasi", clean["vegetasi"].nunique(), border=True)
    k4.metric("Pasangan lab–portabel", f"{len(errors):,}", border=True, help="Jumlah observasi galat dari semua parameter dan alat.")
    k5.metric("Ulangan portabel", f"{len(data['replicates']):,}", border=True, help="Total pembacaan ulangan alat portabel.")

    if matrix.empty:
        st.warning("Statistik kesesuaian belum dapat dihitung dari data ini.")
        return

    overview_insight(matrix)
    section_title("Alat terbaik per parameter", "Skor kelayakan 0–100 dari korelasi, galat ternormalisasi, dan bias.")
    render_best_cards(best)

    st.write("")
    tab_rec, tab_lab, tab_soil, tab_rep, tab_map = st.tabs(
        [
            "Kelayakan & rekomendasi",
            "Sebaran data lab",
            "Karakter tanah",
            "Konsistensi ulangan",
            "Peta rumusan masalah",
        ]
    )
    with tab_rec:
        render_recommendations(matrix)
    with tab_lab:
        render_lab_distribution(clean)
    with tab_soil:
        render_soil_character(clean)
    with tab_rep:
        render_replicate_variability(data["replicate_summary"])
    with tab_map:
        render_problem_map()


def correlation_insight(stats_row: pd.Series, matrix_row: pd.Series | None, unit: str, device: str) -> None:
    r = stats_row["Pearson_r"]
    p = stats_row["Pearson_p"]
    bias = stats_row["bias"]
    unit_text = f" {unit}" if unit and unit != "pH" else ""
    signif = "signifikan (p < 0,05)" if pd.notna(p) and p < 0.05 else "belum signifikan (p ≥ 0,05)"
    if pd.isna(bias) or abs(bias) < 1e-9:
        bias_text = "Rata-rata bacaan alat hampir sama dengan lab."
    elif bias > 0:
        bias_text = f"{device} cenderung <b>lebih tinggi</b> dari lab rata-rata {abs(bias):.3f}{unit_text}."
    else:
        bias_text = f"{device} cenderung <b>lebih rendah</b> dari lab rata-rata {abs(bias):.3f}{unit_text}."
    r2 = stats_row["R2_portable_to_lab"]
    items = [
        f"Hubungan <b>{corr_strength(r)}</b> (r = {fmt_num(r)}), {signif}.",
        bias_text,
        f"Persamaan kalibrasi menjelaskan <b>{0 if pd.isna(r2) else r2 * 100:.0f}%</b> variasi nilai lab.",
    ]
    accent = "#3d6b45"
    if matrix_row is not None:
        style = status_style(matrix_row["rekomendasi"])
        accent = style["hex"]
        items.append(f"Status: <b>{matrix_row['rekomendasi']}</b> (skor {matrix_row['skor_kelayakan']:.0f}/100).")
    insight_box("<b>Interpretasi</b><ul>" + "".join(f"<li>{item}</li>" for item in items) + "</ul>", accent=accent)


def render_correlation(data: dict[str, pd.DataFrame]) -> None:
    clean = data["clean"]
    stats_df = all_agreement_stats(clean)
    if stats_df.empty:
        st.warning("Tidak ada pasangan data lab–portabel yang dapat dianalisis.")
        return
    matrix = recommendation_matrix(stats_df)

    section_title(
        "Korelasi & kesesuaian alat portabel terhadap laboratorium",
        "Galat e = y_portabel − y_lab. Persamaan kalibrasi memperkirakan ŷ_lab dari bacaan x_portabel.",
    )
    available = set(stats_df["parameter"].dropna())
    parameter_options = [p for p in PARAMETER_ORDER if p in available] + sorted(available - set(PARAMETER_ORDER))
    c1, c2 = st.columns([3, 2])
    parameter = stable_choice(c1, "Parameter", parameter_options, key="correlation_parameter")
    device_options = stats_df.loc[stats_df["parameter"].eq(parameter), "alat"].unique().tolist()
    device = stable_choice(c2, "Alat", device_options, key="correlation_device")

    spec = next(item for item in COMPARISONS if item.parameter == parameter and item.device == device)
    pair_source = clean.copy()
    pair_source["lab_value"] = to_number(pair_source[spec.lab_col])
    pair_source["portable_value"] = to_number(pair_source[spec.portable_col])
    pair_source = pair_source[pair_source["lab_value"].notna() & pair_source["portable_value"].notna()].copy()
    pair_source["galat"] = pair_source["portable_value"] - pair_source["lab_value"]

    stats_row = stats_df[(stats_df["parameter"].eq(parameter)) & (stats_df["alat"].eq(device))].iloc[0]
    matrix_match = matrix[(matrix["parameter"].eq(parameter)) & (matrix["alat"].eq(device))]
    matrix_row = matrix_match.iloc[0] if not matrix_match.empty else None
    unit = spec.unit
    unit_suffix = "" if unit == "pH" else f" {unit}"

    left, right = st.columns([3, 2], gap="medium")
    with left:
        with st.container(border=True):
            chart_title(
                f"Kalibrasi {parameter}: {device} → laboratorium",
                "Garis putus = regresi kalibrasi; garis titik = kesesuaian sempurna (1:1).",
            )
            fig = px.scatter(
                pair_source,
                x="portable_value",
                y="lab_value",
                hover_data={"SPT": True, "unit_lahan": True, "vegetasi": True, "galat": ":.3f"},
                labels={
                    "portable_value": f"x portabel ({parameter}{unit_suffix})",
                    "lab_value": f"y lab ({parameter}{unit_suffix})",
                    "galat": "Galat",
                    "unit_lahan": "Unit lahan",
                    "vegetasi": "Vegetasi",
                },
            )
            fig.update_traces(marker={"size": 10, "color": PALETTE[0], "line": {"width": 1.5, "color": "white"}}, name="Sampel", showlegend=True)
            lo = float(min(pair_source["portable_value"].min(), pair_source["lab_value"].min()))
            hi = float(max(pair_source["portable_value"].max(), pair_source["lab_value"].max()))
            fig.add_scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Garis 1:1", line={"color": AXIS, "dash": "dot", "width": 1.5})
            add_regression_line(fig, pair_source, "portable_value", "lab_value", name="Kalibrasi linear")
            for trace in fig.data:
                if str(trace.name).startswith("Kalibrasi linear"):
                    trace.line.color = PALETTE[1]
            show_chart(fig, height=400, key="calib_scatter")
    with right:
        m1, m2, m3 = st.columns(3)
        m1.metric("r Pearson", fmt_num(stats_row["Pearson_r"]), f"p = {format_p(stats_row['Pearson_p'])}", delta_color="off", delta_arrow="off", border=True)
        m2.metric("ρ Spearman", fmt_num(stats_row["Spearman_rho"]), f"p = {format_p(stats_row['Spearman_p'])}", delta_color="off", delta_arrow="off", border=True)
        m3.metric("n sampel", int(stats_row["n"]), border=True)
        m4, m5, m6 = st.columns(3)
        m4.metric("Bias ē", fmt_num(stats_row["bias"]), border=True, help=f"Rata-rata portabel − lab{unit_suffix}.")
        m5.metric("MAE", fmt_num(stats_row["MAE"]), border=True, help=f"Galat absolut rata-rata{unit_suffix}.")
        m6.metric("RMSE", fmt_num(stats_row["RMSE"]), border=True, help=f"Akar rerata kuadrat galat{unit_suffix}.")
        correlation_insight(stats_row, matrix_row, unit, device)
        b0 = stats_row["intercept_portable_to_lab"]
        b1 = stats_row["slope_portable_to_lab"]
        if pd.notna(b0) and pd.notna(b1):
            sign = "+" if b1 >= 0 else "-"
            st.latex(rf"\hat{{y}}_{{lab}} = {b0:.3f} {sign} {abs(b1):.3f}\,x_{{portabel}}")

    tab_err, tab_all, tab_table = st.tabs(
        [
            "Sebaran galat",
            "Perbandingan semua parameter",
            "Tabel statistik lengkap",
        ]
    )
    with tab_err:
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            chart_title(f"Distribusi galat {parameter} – {device}", "Garis abu = nol; garis oranye = bias rata-rata.")
            fig_hist = px.histogram(pair_source, x="galat", nbins=14, labels={"galat": f"Galat e{unit_suffix}", "count": "Jumlah"})
            fig_hist.update_traces(marker_color=PALETTE[0], marker_line_color="white", marker_line_width=2)
            fig_hist.update_layout(bargap=0.05, yaxis_title="Jumlah sampel")
            fig_hist.add_vline(x=0, line_color=AXIS, line_width=1.5)
            fig_hist.add_vline(x=float(stats_row["bias"]), line_color=PALETTE[1], line_dash="dash", line_width=2)
            show_chart(fig_hist, height=320, key="err_hist")
        with c2:
            chart_title(f"Galat {parameter} – {device} per SPT", "Kotak di atas nol = alat membaca lebih tinggi dari lab.")
            fig_box = px.box(
                pair_source,
                x="SPT",
                y="galat",
                points="all",
                hover_data=["unit_lahan", "vegetasi", "satuan_tanah"],
                category_orders={"SPT": spt_order(pair_source["SPT"])},
                labels={"galat": f"Galat e{unit_suffix}", "SPT": "SPT"},
            )
            fig_box.update_traces(
                marker={"size": 8, "color": PALETTE[0], "line": {"width": 1.5, "color": "white"}},
                line={"color": PALETTE[0], "width": 1.5},
                fillcolor="rgba(37,125,224,0.12)",
            )
            fig_box.add_hline(y=0, line_color=AXIS, line_dash="dot")
            show_chart(fig_box, height=320, key="err_box")
    with tab_all:
        c1, c2 = st.columns(2, gap="medium")
        plot_df = stats_df.copy()
        with c1:
            chart_title("Korelasi Pearson (r)", "Semakin mendekati 1 = semakin searah dengan lab.")
            fig_corr = px.bar(
                plot_df,
                x="parameter",
                y="Pearson_r",
                color="alat",
                barmode="group",
                color_discrete_map=DEVICE_COLORS,
                category_orders={"parameter": PARAMETER_ORDER},
                text=plot_df["Pearson_r"].round(2),
                labels={"parameter": "", "Pearson_r": "r (Pearson)", "alat": "Alat"},
            )
            fig_corr.update_traces(textposition="outside", textfont={"color": INK, "size": 11}, cliponaxis=False)
            fig_corr.add_hline(y=0, line_color=AXIS)
            show_chart(fig_corr, height=330, key="all_corr")
        with c2:
            chart_title("nRMSE (%)", "Galat relatif terhadap rentang nilai lab, setara antar satuan. Semakin kecil semakin baik.")
            fig_err = px.bar(
                plot_df,
                x="parameter",
                y="nRMSE_range_pct",
                color="alat",
                barmode="group",
                color_discrete_map=DEVICE_COLORS,
                category_orders={"parameter": PARAMETER_ORDER},
                text=plot_df["nRMSE_range_pct"].round(0),
                labels={"parameter": "", "nRMSE_range_pct": "nRMSE (%)", "alat": "Alat"},
            )
            fig_err.update_traces(textposition="outside", textfont={"color": INK, "size": 11}, cliponaxis=False)
            show_chart(fig_err, height=330, key="all_nrmse")
    with tab_table:
        show_cols = [
            "parameter",
            "alat",
            "n",
            "bias",
            "MAE",
            "RMSE",
            "MAPE_pct",
            "nRMSE_range_pct",
            "Pearson_r",
            "Pearson_p",
            "Spearman_rho",
            "Spearman_p",
            "R2_portable_to_lab",
            "intercept_portable_to_lab",
            "slope_portable_to_lab",
        ]
        show_table(academic_display_table(stats_df, show_cols, include_linear_equation=True))


def regression_insight(summary: dict[str, float | str], coef: pd.DataFrame, target_spec: dict[str, object]) -> None:
    r2 = float(summary["R2"])
    adj = float(summary["Adj_R2"])
    n = int(summary["n"])
    p = int(summary["jumlah_prediktor"])
    unit = str(target_spec["unit"])
    unit_suffix = "" if unit == "pH" else f" {unit}"
    items = [
        f"Model menjelaskan <b>{r2 * 100:.0f}%</b> variasi selisih alat–lab (kekuatan <b>{r2_strength(r2)}</b>).",
        f"Rata-rata prediksi meleset ±<b>{float(summary['RMSE']):.3f}{unit_suffix}</b> (RMSE).",
    ]
    terms = coef[coef["prediktor"].ne("intercept")].head(3)
    if not terms.empty:
        parts = []
        for row in terms.itertuples():
            arrow = "↑" if row.koefisien >= 0 else "↓"
            parts.append(f"{arrow} {VAR_LABELS.get(row.prediktor, row.prediktor)} ({row.koefisien:+.3f})")
        items.append("Koefisien terbesar: " + ", ".join(parts) + ".")
    accent = "#3d6b45"
    if r2 - adj > 0.1 or n < 10 * max(p, 1):
        items.append(
            f"Perhatian: rasio sampel/prediktor = {n}/{p}. R²<sub>adj</sub> ({adj:.3f}) jauh di bawah R² "
            "atau sampel sedikit: waspadai overfitting, kurangi prediktor."
            if r2 - adj > 0.1
            else f"Perhatian: rasio sampel/prediktor = {n}/{p} (< 10). Interpretasikan koefisien dengan hati-hati."
        )
        accent = "#f18a59"
    insight_box("<b>Interpretasi model</b><ul>" + "".join(f"<li>{item}</li>" for item in items) + "</ul>", accent=accent)


def all_error_regressions(clean: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for item in ERROR_REGRESSION_TARGETS:
        if item["target"] not in clean.columns:
            continue
        predictors = [col for col in item["default_predictors"] if col in clean.columns]
        _, item_summary, _ = regression_with_prediction(clean, item["target"], predictors, [])
        row = {"Y": item["label"], "parameter": item["parameter"], "alat": item["device"]}
        if "R2" not in item_summary:
            row["catatan"] = item_summary.get("catatan", "-")
        else:
            row.update(
                {
                    "n": item_summary["n"],
                    "jumlah_prediktor": item_summary["jumlah_prediktor"],
                    "R2": item_summary["R2"],
                    "Adj_R2": item_summary["Adj_R2"],
                    "MAE": item_summary["MAE"],
                    "RMSE": item_summary["RMSE"],
                    "catatan": "",
                }
            )
        rows.append(row)
    return pd.DataFrame(rows)


def render_factor_analysis(data: dict[str, pd.DataFrame]) -> None:
    clean = data["clean"]
    section_title(
        "Regresi berganda untuk menduga selisih alat–lab",
        "Y = galat alat portabel terhadap lab (portabel − lab). X = bacaan alat portabel, dengan faktor tanah opsional sebagai koreksi.",
    )

    available_targets = [item for item in ERROR_REGRESSION_TARGETS if item["target"] in clean.columns]
    if not available_targets:
        st.warning("Kolom selisih alat-lab belum tersedia untuk regresi.")
        return

    controls, results = st.columns([1, 2.7], gap="medium")
    with controls:
        with st.container(border=True):
            st.markdown("**Pengaturan model**")
            device_options = list(dict.fromkeys(item["device"] for item in available_targets))
            selected_device = stable_choice(st, "Alat ukur", device_options, key="regression_device")
            target_labels = [item["label"] for item in available_targets if item["device"] == selected_device]
            target_label = stable_selectbox(
                st,
                "Y selisih yang diduga",
                target_labels,
                key="regression_target",
                format_func=lambda label: label.replace("Selisih ", "").replace(f" - {selected_device}", ""),
            )
            target_spec = next(
                item for item in available_targets if item["label"] == target_label and item["device"] == selected_device
            )

            available_numeric = error_predictor_options(target_spec, clean)
            default_numeric = [col for col in target_spec["default_predictors"] if col in available_numeric]
            available_category = [col for col in CATEGORY_PREDICTORS if col in clean.columns]

            selected_numeric = stable_multiselect(
                st,
                "Prediktor numerik X",
                available_numeric,
                key=f"regression_numeric_predictors_{target_spec['target']}",
                default=default_numeric,
                format_func=lambda col: VAR_LABELS.get(col, col),
            )
            selected_category = stable_multiselect(
                st,
                "Prediktor kategori X",
                available_category,
                key="regression_category_predictors",
                default=[],
                format_func=lambda col: VAR_LABELS.get(col, col),
                placeholder="Opsional: pilih faktor kategori",
                help="Kategori diubah menjadi variabel dummy; tiap kategori menambah banyak prediktor.",
            )
            selected_spts = stable_multiselect(
                st,
                "Filter SPT",
                spt_order(clean["SPT"].dropna()),
                key="regression_spts",
                default=[],
                placeholder="Semua SPT",
            )
            with st.expander("Rumus model"):
                st.latex(MULTIPLE_REGRESSION_LATEX)
                st.caption("Residual = Y aktual − Y prediksi. Mendekati 0 = model membaca pola selisih dengan baik.")

    model_df = clean.copy()
    if selected_spts:
        model_df = model_df[model_df["SPT"].isin(selected_spts)].copy()

    coef, summary, prediction = regression_with_prediction(
        model_df,
        target_spec["target"],
        selected_numeric,
        selected_category,
    )
    unit = str(target_spec["unit"])
    unit_suffix = "" if unit == "pH" else f" ({unit})"

    with results:
        if coef.empty:
            st.warning(summary.get("catatan", "Regresi belum dapat dihitung."))
        else:
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("n sampel", int(summary["n"]), border=True)
            m2.metric("p prediktor", int(summary["jumlah_prediktor"]), border=True)
            m3.metric("R²", f"{summary['R2']:.3f}", border=True)
            m4.metric("R² adj", f"{summary['Adj_R2']:.3f}", border=True)
            m5.metric("RMSE", f"{summary['RMSE']:.3f}", border=True, help=f"Satuan: {unit}")
            regression_insight(summary, coef, target_spec)
            st.caption(f"Model: {summary['formula']}")

            target_col = target_spec["target"]
            prediction = prediction.copy()
            prediction["sampel"] = sample_label(prediction)
            tab_pred, tab_coef, tab_resid, tab_data = st.tabs(
                [
                    "Aktual vs prediksi",
                    "Koefisien β",
                    "Residual",
                    "Data",
                ]
            )
            with tab_pred:
                fig_pred = px.scatter(
                    prediction,
                    x=target_col,
                    y="prediksi",
                    hover_data={"sampel": True, "residual": ":.3f", target_col: ":.3f", "prediksi": ":.3f"},
                    labels={target_col: f"Selisih aktual{unit_suffix}", "prediksi": f"Selisih prediksi{unit_suffix}", "sampel": "Sampel"},
                )
                fig_pred.update_traces(marker={"size": 10, "color": PALETTE[0], "line": {"width": 1.5, "color": "white"}}, name="Sampel", showlegend=True)
                lo = float(min(prediction[target_col].min(), prediction["prediksi"].min()))
                hi = float(max(prediction[target_col].max(), prediction["prediksi"].max()))
                fig_pred.add_scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Garis 1:1 (prediksi sempurna)", line={"color": PALETTE[1], "dash": "dash", "width": 2})
                show_chart(fig_pred, height=380, key="reg_pred")
            with tab_coef:
                coef_plot = coef[coef["prediktor"].ne("intercept")].copy()
                if coef_plot.empty:
                    st.caption("Tidak ada koefisien prediktor.")
                else:
                    coef_plot["label"] = coef_plot["suku_model"] + " · " + coef_plot["prediktor"].map(lambda col: VAR_LABELS.get(col, col))
                    coef_plot["arah"] = np.where(coef_plot["koefisien"] >= 0, "Positif", "Negatif")
                    fig_coef = px.bar(
                        coef_plot,
                        x="koefisien",
                        y="label",
                        color="arah",
                        orientation="h",
                        color_discrete_map=SIGN_COLORS,
                        text=coef_plot["koefisien"].map(lambda v: f"{v:+.3f}"),
                        labels={"koefisien": "β̂ⱼ (estimasi koefisien)", "label": "", "arah": "Arah"},
                    )
                    fig_coef.update_traces(textposition="outside", textfont={"color": INK, "size": 11}, cliponaxis=False)
                    fig_coef.add_vline(x=0, line_color=AXIS)
                    fig_coef.update_layout(yaxis={"categoryorder": "total ascending"})
                    show_chart(fig_coef, height=max(260, 46 * len(coef_plot) + 80), key="reg_coef")
                show_table(coefficient_display_table(coef))
            with tab_resid:
                resid = prediction.sort_values("residual", ascending=False).copy()
                resid["arah"] = np.where(resid["residual"] >= 0, "Positif", "Negatif")
                fig_resid = px.bar(
                    resid,
                    x="sampel",
                    y="residual",
                    color="arah",
                    color_discrete_map=SIGN_COLORS,
                    hover_data={target_col: ":.3f", "prediksi": ":.3f", "residual": ":.3f"},
                    labels={"residual": f"Residual e{unit_suffix}", "sampel": "", "arah": "Residual"},
                )
                fig_resid.add_hline(y=0, line_color=AXIS)
                fig_resid.update_xaxes(tickangle=-45, tickfont={"size": 10})
                fig_resid.update_layout(bargap=0.15)
                st.caption("Positif = selisih aktual lebih besar dari prediksi; negatif = lebih kecil.")
                show_chart(fig_resid, height=400, key="reg_resid")
            with tab_data:
                prediction_display = (
                    prediction.drop(columns=["sampel"])
                    .sort_values("abs_residual", ascending=False)
                    .rename(columns={target_col: f"Y_galat aktual ({target_spec['label']})"})
                )
                show_table(academic_display_table(prediction_display), height=380)

    st.write("")
    section_title(
        "Perbandingan semua model selisih",
        "Setiap model memakai prediktor bawaan (bacaan alat terkait) tanpa filter SPT.",
    )
    summary_df = all_error_regressions(clean)
    if summary_df.empty:
        return
    left, right = st.columns([2, 3], gap="medium")
    with left:
        if "R2" in summary_df.columns:
            plot_df = summary_df.dropna(subset=["R2"])
            fig_all = px.bar(
                plot_df,
                x="parameter",
                y="R2",
                color="alat",
                barmode="group",
                color_discrete_map=DEVICE_COLORS,
                category_orders={"parameter": PARAMETER_ORDER},
                text=plot_df["R2"].round(2),
                labels={"parameter": "", "R2": "R²", "alat": "Alat"},
            )
            fig_all.update_traces(textposition="outside", textfont={"color": INK, "size": 11}, cliponaxis=False)
            fig_all.update_yaxes(range=[0, max(1.0, float(plot_df["R2"].max()) * 1.15)])
            show_chart(fig_all, height=340, key="reg_all")
    with right:
        show_table(academic_display_table(summary_df.drop(columns=["parameter"])), height=360)


# ---------------------------------------------------------------------------
# Data Kalibrasi: regresi linear sederhana X -> Y per sheet
# ---------------------------------------------------------------------------

CALIBRATION_DEFAULT_FILE = "Data_Kalibrasi.xlsx"
CALIBRATION_PAGES = ["Ringkasan Kalibrasi", "Regresi Linear", "Data per Sheet"]
DATASETS = ["Lab vs Portabel", "Data Kalibrasi"]
ALPHA = 0.05


@dataclass(frozen=True)
class CalibrationPair:
    x_key: str
    x_col: str
    y_key: str
    name: str


@dataclass(frozen=True)
class CalibrationSheetSpec:
    sheet: str
    label: str
    unit: str
    header_rows: tuple[int, int]
    last_col: str
    spt_col: str
    ffill_cols: tuple[str, ...]
    unit_col: str
    veg_col: str
    ys: tuple[tuple[str, str, str], ...]
    pairs: tuple[CalibrationPair, ...]


CALIBRATION_SHEETS = [
    CalibrationSheetSpec(
        sheet="Kadar Air Portabel",
        label="Kadar Air",
        unit="%",
        header_rows=(2, 3),
        last_col="I",
        spt_col="B",
        ffill_cols=("B",),
        unit_col="C",
        veg_col="D",
        ys=(("Y", "E", "Kadar air lab (%)"),),
        pairs=(
            CalibrationPair("X1", "H", "Y", "Kalibrasi linear KA portabel"),
            CalibrationPair("X2", "I", "Y", "Kalibrasi terkoreksi C-organik"),
        ),
    ),
    CalibrationSheetSpec(
        sheet="pH",
        label="pH",
        unit="",
        header_rows=(2, 5),
        last_col="M",
        spt_col="B",
        ffill_cols=("B", "C", "D", "E"),
        unit_col="F",
        veg_col="G",
        ys=(("Y", "H", "pH (H₂O) lab"),),
        pairs=(
            CalibrationPair("X1", "L", "Y", "Kalibrasi Portabel 1"),
            CalibrationPair("X2", "M", "Y", "Kalibrasi Portabel 2"),
        ),
    ),
    CalibrationSheetSpec(
        sheet="N",
        label="Nitrogen",
        unit="ppm",
        header_rows=(2, 6),
        last_col="S",
        spt_col="B",
        ffill_cols=("B", "C", "D", "E"),
        unit_col="F",
        veg_col="G",
        ys=(
            ("Y1", "H", "NH₄-N lab (ppm)"),
            ("Y2", "I", "NO₃-N lab (ppm)"),
            ("Y3", "J", "NH₄+NO₃ lab (ppm)"),
        ),
        pairs=(
            CalibrationPair("X1", "N", "Y1", "NH₄ · Portabel 1"),
            CalibrationPair("X2", "O", "Y1", "NH₄ · Portabel 2"),
            CalibrationPair("X3", "P", "Y2", "NO₃ · Portabel 1"),
            CalibrationPair("X4", "Q", "Y2", "NO₃ · Portabel 2"),
            CalibrationPair("X5", "R", "Y3", "NH₄+NO₃ · Portabel 1"),
            CalibrationPair("X6", "S", "Y3", "NH₄+NO₃ · Portabel 2"),
        ),
    ),
    CalibrationSheetSpec(
        sheet="P",
        label="Fosfor (P)",
        unit="ppm",
        header_rows=(1, 4),
        last_col="M",
        spt_col="B",
        ffill_cols=("B", "C", "D", "E"),
        unit_col="F",
        veg_col="G",
        ys=(("Y", "H", "P₂O₅ tersedia lab (ppm)"),),
        pairs=(
            CalibrationPair("X1", "L", "Y", "Kalibrasi Portabel 1"),
            CalibrationPair("X2", "M", "Y", "Kalibrasi Portabel 2"),
        ),
    ),
    CalibrationSheetSpec(
        sheet="K",
        label="Kalium (K)",
        unit="ppm",
        header_rows=(2, 5),
        last_col="M",
        spt_col="B",
        ffill_cols=("B", "C", "D", "E"),
        unit_col="F",
        veg_col="G",
        ys=(("Y", "H", "K₂O tersedia lab (ppm)"),),
        pairs=(
            CalibrationPair("X1", "L", "Y", "Kalibrasi Portabel 1"),
            CalibrationPair("X2", "M", "Y", "Kalibrasi Portabel 2"),
        ),
    ),
]
CALIBRATION_SPEC_BY_SHEET = {spec.sheet: spec for spec in CALIBRATION_SHEETS}

CALIBRATION_GLOSSARY = """
**Model** — regresi linear sederhana Y = β₀ + β₁X + ε, satu X terhadap satu Y.

**β₀ / β₁** — intersep dan kemiringan garis. Bila X adalah nilai hasil kalibrasi, idealnya β₀ ≈ 0 dan β₁ ≈ 1.

**SE, t, p** — galat baku koefisien, statistik uji t, dan nilai p. Koefisien signifikan bila p < 0,05.

**R² / R² adj** — proporsi variasi Y yang dijelaskan X (adj = dikoreksi jumlah prediktor).

**Uji F (ANOVA)** — menguji apakah model linear lebih baik daripada rata-rata saja.

**SEE** — galat baku estimasi, √(SSE / (n − 2)). **RMSE / MAE** — besar galat prediksi dalam satuan Y.

**Shapiro–Wilk** — uji normalitas residual (p > 0,05 = normal).

**Durbin–Watson** — autokorelasi residual (nilai ≈ 2 = tidak ada autokorelasi).

**Breusch–Pagan** — homoskedastisitas residual (p > 0,05 = ragam residual konstan).
"""


def column_index(letter: str) -> int:
    from openpyxl.utils import column_index_from_string

    return column_index_from_string(letter) - 1


def column_letters(first: str, last: str) -> list[str]:
    from openpyxl.utils import get_column_letter

    return [get_column_letter(i) for i in range(column_index(first) + 1, column_index(last) + 2)]


def first_calibration_file() -> Path | None:
    default = Path(CALIBRATION_DEFAULT_FILE)
    if default.exists():
        return default
    matches = sorted(p for p in Path(".").glob("*[Kk]alibrasi*.xlsx") if not p.name.startswith("~$"))
    return matches[0] if matches else None


def clean_header_text(value: object) -> str:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return ""
    return " ".join(str(value).split())


def header_texts(raw: pd.DataFrame, spec: CalibrationSheetSpec, letter: str) -> list[str]:
    col = column_index(letter)
    if col >= raw.shape[1]:
        return []
    first, last = spec.header_rows
    texts = [clean_header_text(raw.iat[row - 1, col]) for row in range(first, last + 1) if row - 1 < raw.shape[0]]
    return [text for text in texts if text]


def equation_text(texts: list[str]) -> str:
    for text in texts:
        if "=" in text:
            return text
    return ""


def unique_names(names: list[str]) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for name in names:
        count = seen.get(name, 0)
        out.append(name if count == 0 else f"{name} ({count + 1})")
        seen[name] = count + 1
    return out


def parse_calibration_sheet(raw: pd.DataFrame, spec: CalibrationSheetSpec) -> dict[str, object]:
    letters = column_letters("B", spec.last_col)
    y_letters = {letter: (key, label) for key, letter, label in spec.ys}
    x_letters = {pair.x_col: pair for pair in spec.pairs}

    data_start = spec.header_rows[1]
    block = raw.iloc[data_start:, :].copy()
    first_y = column_index(spec.ys[0][1])
    block = block[to_number(block.iloc[:, first_y]).notna()]

    names = []
    for letter in letters:
        texts = header_texts(raw, spec, letter)
        if letter in y_letters:
            key, label = y_letters[letter]
            names.append(f"{key} · {label}")
        elif letter in x_letters:
            pair = x_letters[letter]
            names.append(f"{pair.x_key} · {pair.name}")
        elif letter == spec.spt_col:
            names.append("SPT")
        elif letter == spec.veg_col:
            names.append("Vegetasi")
        else:
            names.append(texts[-1] if texts else f"Kolom {letter}")
    names = unique_names(names)

    table = pd.DataFrame(index=block.index)
    for letter, name in zip(letters, names):
        idx = column_index(letter)
        table[name] = block.iloc[:, idx] if idx < block.shape[1] else np.nan
    for letter in spec.ffill_cols:
        name = names[letters.index(letter)]
        table[name] = table[name].ffill()
    spt_name = names[letters.index(spec.spt_col)]
    table[spt_name] = table[spt_name].map(lambda value: f"SPT {normalize_spt(value)}" if normalize_spt(value) else "")
    for name in table.columns:
        numeric = to_number(table[name])
        if numeric.notna().sum() >= max(1, int(table[name].notna().sum() * 0.8)):
            is_whole = numeric.dropna().apply(lambda v: float(v).is_integer()).all()
            table[name] = numeric.astype("Int64") if is_whole else numeric
    table = table.reset_index(drop=True)

    analysis = pd.DataFrame(
        {
            "SPT": table[spt_name].str.replace("SPT ", "", regex=False),
            "unit_lahan": to_number(block.iloc[:, column_index(spec.unit_col)]).astype("Int64").to_numpy(),
            "vegetasi": block.iloc[:, column_index(spec.veg_col)].astype(str).str.strip().to_numpy(),
        }
    )
    for key, letter, _ in spec.ys:
        analysis[key] = to_number(block.iloc[:, column_index(letter)]).to_numpy()
    for pair in spec.pairs:
        idx = column_index(pair.x_col)
        analysis[pair.x_key] = to_number(block.iloc[:, idx]).to_numpy() if idx < block.shape[1] else np.nan

    equations = {pair.x_key: equation_text(header_texts(raw, spec, pair.x_col)) for pair in spec.pairs}
    notes = []
    tail = raw.iloc[data_start:, :]
    for row in tail.itertuples(index=False):
        for value in row:
            text = clean_header_text(value)
            if text.startswith("Alat Portabel"):
                notes.append(text)
    roles = {name: "Y" for letter, name in zip(letters, names) if letter in y_letters}
    roles.update({name: "X" for letter, name in zip(letters, names) if letter in x_letters})
    return {"table": table, "analysis": analysis, "equations": equations, "notes": notes, "roles": roles}


@st.cache_data(show_spinner=False)
def load_calibration_data(file_obj: str | Path | object) -> dict[str, object]:
    sheets = read_raw_excel(file_obj)
    parsed: dict[str, dict[str, object]] = {}
    missing = []
    for spec in CALIBRATION_SHEETS:
        if spec.sheet not in sheets:
            missing.append(spec.sheet)
            continue
        parsed[spec.sheet] = parse_calibration_sheet(sheets[spec.sheet], spec)
    return {"sheets": parsed, "missing": missing}


def simple_linear_regression(x: pd.Series, y: pd.Series) -> dict[str, object]:
    pair = pd.DataFrame({"x": to_number(x), "y": to_number(y)}).dropna()
    n = len(pair)
    if n < 4 or pair["x"].nunique() < 2:
        return {"catatan": "Data tidak cukup (butuh minimal 4 pasangan X–Y dengan X bervariasi)."}
    xv = pair["x"].to_numpy(dtype=float)
    yv = pair["y"].to_numpy(dtype=float)
    x_mean, y_mean = xv.mean(), yv.mean()
    sxx = float(np.sum((xv - x_mean) ** 2))
    sxy = float(np.sum((xv - x_mean) * (yv - y_mean)))
    b1 = sxy / sxx
    b0 = y_mean - b1 * x_mean
    fitted = b0 + b1 * xv
    resid = yv - fitted
    sse = float(np.sum(resid**2))
    sst = float(np.sum((yv - y_mean) ** 2))
    ssr = sst - sse
    df_res = n - 2
    mse = sse / df_res
    see = float(np.sqrt(mse))
    se_b1 = see / np.sqrt(sxx)
    se_b0 = see * np.sqrt(1 / n + x_mean**2 / sxx)
    r2 = ssr / sst if sst > 0 else np.nan
    adj_r2 = 1 - (1 - r2) * (n - 1) / df_res if sst > 0 else np.nan
    r = float(np.corrcoef(xv, yv)[0, 1])
    f_stat = ssr / mse if mse > 0 else np.nan

    result: dict[str, object] = {
        "n": n,
        "b0": b0,
        "b1": b1,
        "se_b0": se_b0,
        "se_b1": se_b1,
        "t_b0": b0 / se_b0,
        "t_b1": b1 / se_b1,
        "t_b1_eq1": (b1 - 1) / se_b1,
        "r": r,
        "R2": r2,
        "Adj_R2": adj_r2,
        "F": f_stat,
        "SSR": ssr,
        "SSE": sse,
        "SST": sst,
        "MSR": ssr,
        "MSE": mse,
        "df_reg": 1,
        "df_res": df_res,
        "SEE": see,
        "RMSE": float(np.sqrt(sse / n)),
        "MAE": float(np.mean(np.abs(resid))),
        "MAPE": float(np.mean(np.abs(resid) / np.abs(np.where(yv == 0, np.nan, yv)))) * 100,
        "bias": float(np.mean(xv - yv)),
        "DW": float(np.sum(np.diff(resid) ** 2) / sse) if sse > 0 else np.nan,
        "x": xv,
        "y": yv,
        "fitted": fitted,
        "resid": resid,
        "x_mean": x_mean,
        "sxx": sxx,
        "index": pair.index.to_numpy(),
    }
    if stats is not None:
        t_crit = float(stats.t.ppf(1 - ALPHA / 2, df_res))
        result.update(
            {
                "t_crit": t_crit,
                "p_b0": float(2 * stats.t.sf(abs(result["t_b0"]), df_res)),
                "p_b1": float(2 * stats.t.sf(abs(result["t_b1"]), df_res)),
                "p_b1_eq1": float(2 * stats.t.sf(abs(result["t_b1_eq1"]), df_res)),
                "ci_b0": (b0 - t_crit * se_b0, b0 + t_crit * se_b0),
                "ci_b1": (b1 - t_crit * se_b1, b1 + t_crit * se_b1),
                "p_F": float(stats.f.sf(f_stat, 1, df_res)) if pd.notna(f_stat) else np.nan,
                "p_r": float(stats.pearsonr(xv, yv).pvalue),
            }
        )
        if n >= 3:
            shapiro = stats.shapiro(resid)
            result["SW"] = float(shapiro.statistic)
            result["p_SW"] = float(shapiro.pvalue)
        resid_sq = resid**2
        aux_r2 = np.corrcoef(xv, resid_sq)[0, 1] ** 2 if np.std(resid_sq) > 0 else 0.0
        result["BP"] = float(n * aux_r2)
        result["p_BP"] = float(stats.chi2.sf(result["BP"], 1))
        paired = stats.ttest_rel(xv, yv)
        result["t_paired"] = float(paired.statistic)
        result["p_paired"] = float(paired.pvalue)
    return result


def calibration_model_rows(cal: dict[str, object]) -> pd.DataFrame:
    rows = []
    for spec in CALIBRATION_SHEETS:
        sheet = cal["sheets"].get(spec.sheet)
        if sheet is None:
            continue
        analysis = sheet["analysis"]
        y_labels = {key: label for key, _, label in spec.ys}
        for pair in spec.pairs:
            res = simple_linear_regression(analysis[pair.x_key], analysis[pair.y_key])
            row = {
                "Sheet": spec.sheet,
                "Y": f"{pair.y_key} · {y_labels[pair.y_key]}",
                "X": f"{pair.x_key} · {pair.name}",
                "model": f"{spec.sheet} · {pair.x_key} → {pair.y_key}",
                "y_key": pair.y_key,
                "x_key": pair.x_key,
            }
            if "b1" in res:
                row.update(
                    {
                        "n": res["n"],
                        "β₀": res["b0"],
                        "β₁": res["b1"],
                        "r": res["r"],
                        "R²": res["R2"],
                        "R² adj": res["Adj_R2"],
                        "F": res["F"],
                        "p (F)": res.get("p_F", np.nan),
                        "SEE": res["SEE"],
                        "RMSE": res["RMSE"],
                        "MAE": res["MAE"],
                    }
                )
            rows.append(row)
    return pd.DataFrame(rows)


def significance_text(p: float | None) -> str:
    if p is None or pd.isna(p):
        return "tidak dapat diuji"
    return "signifikan" if p < ALPHA else "tidak signifikan"


def fmt_eq(b0: float, b1: float, y: str = "Y", x: str = "X") -> str:
    sign = "+" if b1 >= 0 else "−"
    return f"{y} = {b0:.4f} {sign} {abs(b1):.4f}{x}"


def regression_scatter(res: dict[str, object], meta: pd.DataFrame, x_label: str, y_label: str):
    x = res["x"]
    y = res["y"]
    plot_df = meta.loc[res["index"]].copy()
    plot_df["x"] = x
    plot_df["y"] = y
    plot_df["prediksi"] = res["fitted"]
    plot_df["residual"] = res["resid"]
    plot_df["sampel"] = sample_label(plot_df)
    fig = px.scatter(
        plot_df,
        x="x",
        y="y",
        hover_data={"sampel": True, "x": ":.3f", "y": ":.3f", "prediksi": ":.3f", "residual": ":.3f"},
        labels={"x": x_label, "y": y_label, "sampel": "Sampel", "prediksi": "Ŷ", "residual": "Residual"},
    )
    fig.update_traces(marker={"size": 10, "color": PALETTE[0], "line": {"width": 1.5, "color": "white"}}, name="Data sampel", showlegend=True)

    grid = np.linspace(float(np.min(x)), float(np.max(x)), 80)
    line = res["b0"] + res["b1"] * grid
    if "t_crit" in res:
        se_fit = res["SEE"] * np.sqrt(1 / res["n"] + (grid - res["x_mean"]) ** 2 / res["sxx"])
        band = res["t_crit"] * se_fit
        fig.add_scatter(x=grid, y=line - band, mode="lines", line={"width": 0}, hoverinfo="skip", showlegend=False)
        fig.add_scatter(
            x=grid,
            y=line + band,
            mode="lines",
            line={"width": 0},
            fill="tonexty",
            fillcolor="rgba(244,114,48,0.14)",
            hoverinfo="skip",
            name="Selang kepercayaan 95%",
        )
    fig.add_scatter(x=grid, y=line, mode="lines", name="Garis regresi", line={"color": PALETTE[1], "width": 2.5})
    lo = float(min(np.min(x), np.min(y)))
    hi = float(max(np.max(x), np.max(y)))
    fig.add_scatter(x=[lo, hi], y=[lo, hi], mode="lines", name="Garis 1:1", line={"color": AXIS, "dash": "dot", "width": 1.5})
    return fig


def residual_fitted_chart(res: dict[str, object]):
    fig = px.scatter(x=res["fitted"], y=res["resid"], labels={"x": "Nilai prediksi Ŷ", "y": "Residual e"})
    fig.update_traces(marker={"size": 9, "color": PALETTE[0], "line": {"width": 1.5, "color": "white"}})
    fig.add_hline(y=0, line_color=AXIS, line_dash="dot")
    return fig


def qq_chart(res: dict[str, object]):
    resid = np.sort(np.asarray(res["resid"], dtype=float))
    n = len(resid)
    sd = np.std(resid, ddof=1) if n > 1 else 1.0
    standardized = (resid - resid.mean()) / (sd if sd > 0 else 1.0)
    probs = (np.arange(1, n + 1) - 0.5) / n
    if stats is not None:
        theoretical = stats.norm.ppf(probs)
    else:
        theoretical = np.sqrt(2) * np.array([np.math.erfinv(2 * p - 1) for p in probs])  # pragma: no cover
    fig = px.scatter(x=theoretical, y=standardized, labels={"x": "Kuantil teoretis normal", "y": "Residual terstandar"})
    fig.update_traces(marker={"size": 9, "color": PALETTE[0], "line": {"width": 1.5, "color": "white"}})
    lim = float(max(abs(theoretical).max(), abs(standardized).max()))
    fig.add_scatter(x=[-lim, lim], y=[-lim, lim], mode="lines", line={"color": PALETTE[1], "dash": "dash", "width": 1.5}, showlegend=False)
    return fig


def coefficient_table(res: dict[str, object]) -> pd.DataFrame:
    ci_b0 = res.get("ci_b0", (np.nan, np.nan))
    ci_b1 = res.get("ci_b1", (np.nan, np.nan))
    return pd.DataFrame(
        [
            {
                "Koefisien": "β₀ (intersep)",
                "Estimasi": res["b0"],
                "SE": res["se_b0"],
                "t hitung": res["t_b0"],
                "p-value": res.get("p_b0", np.nan),
                "Batas bawah 95%": ci_b0[0],
                "Batas atas 95%": ci_b0[1],
                "Keputusan (α = 0,05)": significance_text(res.get("p_b0")),
            },
            {
                "Koefisien": "β₁ (kemiringan X)",
                "Estimasi": res["b1"],
                "SE": res["se_b1"],
                "t hitung": res["t_b1"],
                "p-value": res.get("p_b1", np.nan),
                "Batas bawah 95%": ci_b1[0],
                "Batas atas 95%": ci_b1[1],
                "Keputusan (α = 0,05)": significance_text(res.get("p_b1")),
            },
        ]
    )


def anova_table(res: dict[str, object]) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"Sumber variasi": "Regresi", "db": res["df_reg"], "JK (SS)": res["SSR"], "KT (MS)": res["MSR"], "F hitung": res["F"], "p-value": res.get("p_F", np.nan)},
            {"Sumber variasi": "Residual (galat)", "db": res["df_res"], "JK (SS)": res["SSE"], "KT (MS)": res["MSE"], "F hitung": np.nan, "p-value": np.nan},
            {"Sumber variasi": "Total", "db": res["df_res"] + 1, "JK (SS)": res["SST"], "KT (MS)": np.nan, "F hitung": np.nan, "p-value": np.nan},
        ]
    )


def assumption_table(res: dict[str, object]) -> pd.DataFrame:
    dw = res.get("DW", np.nan)
    if pd.isna(dw):
        dw_note = "-"
    elif 1.5 <= dw <= 2.5:
        dw_note = "Tidak ada autokorelasi berarti"
    else:
        dw_note = "Indikasi autokorelasi"
    rows = [
        {
            "Uji": "Normalitas residual (Shapiro–Wilk)",
            "Statistik": res.get("SW", np.nan),
            "p-value": res.get("p_SW", np.nan),
            "Kesimpulan": "-" if pd.isna(res.get("p_SW", np.nan)) else ("Residual berdistribusi normal" if res["p_SW"] > ALPHA else "Residual tidak normal"),
        },
        {
            "Uji": "Homoskedastisitas (Breusch–Pagan)",
            "Statistik": res.get("BP", np.nan),
            "p-value": res.get("p_BP", np.nan),
            "Kesimpulan": "-" if pd.isna(res.get("p_BP", np.nan)) else ("Ragam residual konstan" if res["p_BP"] > ALPHA else "Indikasi heteroskedastisitas"),
        },
        {"Uji": "Autokorelasi (Durbin–Watson)", "Statistik": dw, "p-value": np.nan, "Kesimpulan": dw_note},
        {
            "Uji": "Kesesuaian kemiringan (H₀: β₁ = 1)",
            "Statistik": res["t_b1_eq1"],
            "p-value": res.get("p_b1_eq1", np.nan),
            "Kesimpulan": "-" if pd.isna(res.get("p_b1_eq1", np.nan)) else ("β₁ tidak berbeda nyata dari 1" if res["p_b1_eq1"] > ALPHA else "β₁ berbeda nyata dari 1"),
        },
        {
            "Uji": "Kesesuaian intersep (H₀: β₀ = 0)",
            "Statistik": res["t_b0"],
            "p-value": res.get("p_b0", np.nan),
            "Kesimpulan": "-" if pd.isna(res.get("p_b0", np.nan)) else ("β₀ tidak berbeda nyata dari 0" if res["p_b0"] > ALPHA else "β₀ berbeda nyata dari 0"),
        },
        {
            "Uji": "Beda rata-rata X dan Y (uji t berpasangan)",
            "Statistik": res.get("t_paired", np.nan),
            "p-value": res.get("p_paired", np.nan),
            "Kesimpulan": "-" if pd.isna(res.get("p_paired", np.nan)) else ("Rata-rata X dan Y tidak berbeda nyata" if res["p_paired"] > ALPHA else "Rata-rata X dan Y berbeda nyata"),
        },
    ]
    return pd.DataFrame(rows)


def calibration_interpretation(res: dict[str, object], x_name: str, y_name: str, unit: str) -> None:
    unit_text = f" {unit}" if unit else ""
    direction = "naik" if res["b1"] >= 0 else "turun"
    p_f = res.get("p_F", np.nan)
    items = [
        f"Persamaan: <b>{fmt_eq(res['b0'], res['b1'])}</b>.",
        f"Setiap kenaikan 1{unit_text} pada X, Y {direction} sebesar <b>{abs(res['b1']):.4f}{unit_text}</b>.",
        f"R² = <b>{res['R2']:.4f}</b>: X menjelaskan <b>{res['R2'] * 100:.1f}%</b> variasi Y "
        f"(hubungan {corr_strength(res['r'])}, r = {res['r']:.3f}).",
        f"Uji F: F = {res['F']:.3f}, p = {format_p(p_f)}, sehingga model <b>{significance_text(p_f)}</b> pada α = 0,05.",
        f"Galat baku estimasi (SEE) {res['SEE']:.4f}{unit_text}; RMSE {res['RMSE']:.4f}{unit_text}.",
    ]
    accent = "#0aac23" if pd.notna(p_f) and p_f < ALPHA and res["R2"] >= 0.5 else ("#e59f00" if pd.notna(p_f) and p_f < ALPHA else "#dc3c3d")
    insight_box(
        f"<b>Interpretasi: {x_name} terhadap {y_name}</b><ul>" + "".join(f"<li>{item}</li>" for item in items) + "</ul>",
        accent=accent,
    )


def calibration_sheet_label(sheet: str) -> str:
    spec = CALIBRATION_SPEC_BY_SHEET.get(sheet)
    return spec.label if spec else sheet


def render_calibration_overview(cal: dict[str, object]) -> None:
    rows = calibration_model_rows(cal)
    section_title(
        "Ringkasan regresi linear sederhana semua sheet",
        "Setiap baris adalah satu model Y = β₀ + β₁X, dengan satu X terhadap satu Y.",
    )
    if rows.empty or "R²" not in rows.columns:
        st.warning("Belum ada model yang dapat dihitung dari workbook ini.")
        return

    valid = rows.dropna(subset=["R²"])
    significant = int((valid["p (F)"] < ALPHA).sum()) if "p (F)" in valid else 0
    best = valid.sort_values("R²", ascending=False).iloc[0]
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Sheet dianalisis", len(cal["sheets"]), border=True)
    k2.metric("Model X → Y", len(valid), border=True)
    k3.metric("Model signifikan (p < 0,05)", f"{significant} / {len(valid)}", border=True)
    k4.metric("R² tertinggi", f"{best['R²']:.3f}", best["model"], delta_color="off", delta_arrow="off", border=True)

    left, right = st.columns([1.15, 1], gap="medium")
    with left:
        chart_title("Koefisien determinasi (R²) per model", "Batang berwarna penuh = model signifikan pada α = 0,05.")
        plot_df = valid.copy()
        plot_df["Status"] = np.where(plot_df["p (F)"] < ALPHA, "Signifikan", "Tidak signifikan")
        plot_df["label"] = plot_df["Sheet"] + " · " + plot_df["x_key"] + " → " + plot_df["y_key"]
        fig = px.bar(
            plot_df.sort_values("R²"),
            x="R²",
            y="label",
            orientation="h",
            color="Status",
            color_discrete_map={"Signifikan": PALETTE[0], "Tidak signifikan": "#b6d5f8"},
            category_orders={"Status": ["Signifikan", "Tidak signifikan"]},
            text=plot_df.sort_values("R²")["R²"].map(lambda v: f"{v:.3f}"),
            hover_data={"X": True, "Y": True, "p (F)": ":.4f", "RMSE": ":.3f", "label": False},
            labels={"label": ""},
        )
        fig.update_traces(textposition="outside", textfont={"color": INK, "size": 11}, cliponaxis=False)
        fig.update_xaxes(range=[0, max(1.0, float(plot_df["R²"].max()) * 1.12)])
        show_chart(fig, height=max(320, 30 * len(plot_df) + 90), key="cal_r2")
    with right:
        chart_title("Model terbaik per variabel Y", "Dipilih berdasarkan R² tertinggi di antara X yang diuji untuk Y yang sama.")
        best_rows = valid.sort_values("R²", ascending=False).groupby(["Sheet", "y_key"], as_index=False, sort=False).first()
        best_rows["_order"] = best_rows["Sheet"].map({spec.sheet: i for i, spec in enumerate(CALIBRATION_SHEETS)})
        best_rows = best_rows.sort_values(["_order", "y_key"])
        best_rows["Persamaan"] = best_rows.apply(lambda r: fmt_eq(r["β₀"], r["β₁"]), axis=1)
        best_rows["Status"] = best_rows["p (F)"].map(lambda p: "Signifikan" if p < ALPHA else "Tidak signifikan")
        show_table(best_rows[["Sheet", "Y", "X", "R²", "p (F)", "Persamaan", "Status"]])

    chart_title("Tabel lengkap semua model", "β₀ dan β₁ adalah koefisien hasil estimasi kuadrat terkecil (OLS).")
    show_table(rows.drop(columns=["model", "y_key", "x_key"]))


def render_calibration_regression(cal: dict[str, object]) -> None:
    sheets = [spec.sheet for spec in CALIBRATION_SHEETS if spec.sheet in cal["sheets"]]
    if not sheets:
        st.warning("Tidak ada sheet kalibrasi yang dikenali.")
        return

    section_title(
        "Regresi linear sederhana",
        "Pilih sheet, variabel Y, lalu variabel X. Setiap model menguji satu X terhadap satu Y.",
    )
    c1, c2, c3 = st.columns([2.2, 1.6, 2.2])
    sheet = stable_choice(c1, "Sheet", sheets, key="cal_reg_sheet", format_func=calibration_sheet_label)
    spec = CALIBRATION_SPEC_BY_SHEET[sheet]
    sheet_data = cal["sheets"][sheet]
    analysis = sheet_data["analysis"]
    y_labels = {key: label for key, _, label in spec.ys}
    y_options = [key for key, _, _ in spec.ys]
    y_key = stable_choice(c2, "Variabel Y", y_options, key=f"cal_reg_y_{sheet}", format_func=lambda key: f"{key} · {y_labels[key]}" if len(y_options) > 1 else key)
    pairs = [pair for pair in spec.pairs if pair.y_key == y_key]
    x_options = [pair.x_key for pair in pairs]
    pair_by_x = {pair.x_key: pair for pair in pairs}
    x_key = stable_choice(c3, "Variabel X", x_options, key=f"cal_reg_x_{sheet}_{y_key}", format_func=lambda key: f"{key} · {pair_by_x[key].name}")
    pair = pair_by_x[x_key]

    equation = sheet_data["equations"].get(x_key, "")
    st.caption(
        f"Y = {y_key} · {y_labels[y_key]}   |   X = {x_key} · {pair.name}"
        + (f"   |   Rumus X pada sheet: {equation}" if equation else "")
    )

    res = simple_linear_regression(analysis[x_key], analysis[y_key])
    if "b1" not in res:
        st.warning(res.get("catatan", "Regresi tidak dapat dihitung."))
        return
    unit = spec.unit
    unit_suffix = f" ({unit})" if unit else ""

    m = st.columns(6)
    m[0].metric("n", res["n"], border=True)
    m[1].metric("β₀ (intersep)", f"{res['b0']:.4f}", border=True)
    m[2].metric("β₁ (kemiringan)", f"{res['b1']:.4f}", border=True)
    m[3].metric("R²", f"{res['R2']:.4f}", f"R² adj {res['Adj_R2']:.4f}", delta_color="off", delta_arrow="off", border=True)
    m[4].metric("F hitung", f"{res['F']:.3f}", f"p = {format_p(res.get('p_F'))}", delta_color="off", delta_arrow="off", border=True)
    m[5].metric("SEE", f"{res['SEE']:.4f}", f"RMSE {res['RMSE']:.4f}", delta_color="off", delta_arrow="off", border=True)

    left, right = st.columns([1.5, 1], gap="medium")
    with left:
        with st.container(border=True):
            chart_title(
                f"{x_key} terhadap {y_key}: {pair.name}",
                "Titik = sampel; garis oranye = regresi; pita = selang kepercayaan 95%; garis titik = 1:1.",
            )
            fig = regression_scatter(res, analysis, f"{x_key} · {pair.name}{unit_suffix}", f"{y_key} · {y_labels[y_key]}")
            show_chart(fig, height=420, key="cal_scatter")
    with right:
        calibration_interpretation(res, x_key, y_key, unit)
        st.latex(
            rf"\hat{{Y}} = {res['b0']:.4f} {'+' if res['b1'] >= 0 else '-'} {abs(res['b1']):.4f}\,X"
            rf"\qquad R^2 = {res['R2']:.4f}"
        )

    tab_stats, tab_assume, tab_compare, tab_data = st.tabs(
        ["Koefisien & ANOVA", "Uji asumsi & kesesuaian", "Perbandingan X", "Data & residual"]
    )
    with tab_stats:
        chart_title("Uji koefisien regresi (uji t)", "H₀: koefisien = 0. Selang kepercayaan 95% memakai distribusi t dengan db = n − 2.")
        show_table(coefficient_table(res))
        c1, c2 = st.columns([1.4, 1], gap="medium")
        with c1:
            chart_title("Tabel ANOVA (uji F)", "H₀: model tidak menjelaskan variasi Y (β₁ = 0).")
            show_table(anova_table(res))
        with c2:
            chart_title("Ringkasan model")
            summary = pd.DataFrame(
                [
                    {"Ukuran": "r (Pearson)", "Nilai": res["r"]},
                    {"Ukuran": "R²", "Nilai": res["R2"]},
                    {"Ukuran": "R² adj", "Nilai": res["Adj_R2"]},
                    {"Ukuran": "SEE", "Nilai": res["SEE"]},
                    {"Ukuran": "RMSE", "Nilai": res["RMSE"]},
                    {"Ukuran": "MAE", "Nilai": res["MAE"]},
                    {"Ukuran": "MAPE (%)", "Nilai": res["MAPE"]},
                    {"Ukuran": "Bias rata-rata (X − Y)", "Nilai": res["bias"]},
                ]
            )
            show_table(summary)
    with tab_assume:
        show_table(assumption_table(res))
        c1, c2 = st.columns(2, gap="medium")
        with c1:
            chart_title("Residual terhadap nilai prediksi", "Pola acak di sekitar nol menandakan model linear sesuai dan ragam konstan.")
            show_chart(residual_fitted_chart(res), height=320, key="cal_resid")
        with c2:
            chart_title("Normal Q–Q plot residual", "Titik yang mengikuti garis menandakan residual mendekati normal.")
            show_chart(qq_chart(res), height=320, key="cal_qq")
    with tab_compare:
        chart_title(f"Semua X yang diuji terhadap {y_key}", "Bandingkan kekuatan dan ketepatan setiap X untuk Y yang sama.")
        compare_rows = []
        for other in pairs:
            other_res = simple_linear_regression(analysis[other.x_key], analysis[y_key])
            if "b1" not in other_res:
                continue
            compare_rows.append(
                {
                    "X": f"{other.x_key} · {other.name}",
                    "n": other_res["n"],
                    "Persamaan": fmt_eq(other_res["b0"], other_res["b1"]),
                    "r": other_res["r"],
                    "R²": other_res["R2"],
                    "R² adj": other_res["Adj_R2"],
                    "F": other_res["F"],
                    "p (F)": other_res.get("p_F", np.nan),
                    "SEE": other_res["SEE"],
                    "RMSE": other_res["RMSE"],
                    "Status": significance_text(other_res.get("p_F")),
                }
            )
        compare_df = pd.DataFrame(compare_rows)
        if not compare_df.empty:
            c1, c2 = st.columns([1, 1.6], gap="medium")
            with c1:
                fig = px.bar(
                    compare_df,
                    x="X",
                    y="R²",
                    text=compare_df["R²"].map(lambda v: f"{v:.3f}"),
                    labels={"X": ""},
                )
                fig.update_traces(marker_color=PALETTE[0], textposition="outside", textfont={"color": INK}, cliponaxis=False)
                fig.update_yaxes(range=[0, max(1.0, float(compare_df["R²"].max()) * 1.15)])
                show_chart(fig, height=300, key="cal_compare")
            with c2:
                show_table(compare_df)
    with tab_data:
        data_df = analysis.loc[res["index"], ["SPT", "unit_lahan", "vegetasi"]].copy()
        data_df.insert(0, "SPT", data_df.pop("SPT").map(lambda v: f"SPT {v}"))
        data_df = data_df.rename(columns={"unit_lahan": "Unit lahan", "vegetasi": "Vegetasi"})
        data_df[f"X ({x_key})"] = res["x"]
        data_df[f"Y ({y_key})"] = res["y"]
        data_df["Ŷ prediksi"] = res["fitted"]
        data_df["Residual e"] = res["resid"]
        show_table(data_df, height=420)


def style_calibration_table(table: pd.DataFrame, roles: dict[str, str]):
    def column_style(column: pd.Series) -> list[str]:
        role = roles.get(column.name)
        if role == "Y":
            return ["background-color: #fff6d6"] * len(column)
        if role == "X":
            return ["background-color: #e8f1fc"] * len(column)
        return [""] * len(column)

    numeric_cols = [col for col in table.columns if pd.api.types.is_numeric_dtype(table[col])]
    formats = {col: "{:.3f}" for col in numeric_cols if pd.api.types.is_float_dtype(table[col])}
    table = table.copy()
    for col in table.columns:
        if table[col].dtype == object:
            table[col] = table[col].map(lambda v: "" if v is None or (not isinstance(v, str) and pd.isna(v)) else v)
    return table.style.apply(column_style, axis=0).format(formats, na_rep="")


def render_calibration_sheets(cal: dict[str, object]) -> None:
    sheets = [spec.sheet for spec in CALIBRATION_SHEETS if spec.sheet in cal["sheets"]]
    if not sheets:
        st.warning("Tidak ada sheet kalibrasi yang dikenali.")
        return
    section_title("Data per sheet", "Tampilan tabel sesuai workbook. Kolom kuning = variabel Y (lab), kolom biru = variabel X.")
    sheet = stable_choice(st, "Sheet", sheets, key="cal_data_sheet", format_func=calibration_sheet_label)
    spec = CALIBRATION_SPEC_BY_SHEET[sheet]
    sheet_data = cal["sheets"][sheet]
    table: pd.DataFrame = sheet_data["table"]
    roles: dict[str, str] = sheet_data["roles"]

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Baris data", len(table), border=True)
    k2.metric("SPT", table["SPT"].nunique() if "SPT" in table else "-", border=True)
    k3.metric("Variabel Y", len(spec.ys), border=True)
    k4.metric("Variabel X", len(spec.pairs), border=True)

    st.dataframe(style_calibration_table(table, roles), width="stretch", hide_index=True, height=460)

    left, right = st.columns([1.4, 1], gap="medium")
    with left:
        chart_title("Statistik deskriptif variabel Y dan X")
        analysis = sheet_data["analysis"]
        y_labels = {key: label for key, _, label in spec.ys}
        var_cols = [key for key, _, _ in spec.ys] + [pair.x_key for pair in spec.pairs]
        names = {**{key: f"{key} · {y_labels[key]}" for key in y_labels}, **{pair.x_key: f"{pair.x_key} · {pair.name}" for pair in spec.pairs}}
        numeric = analysis[var_cols].apply(to_number)
        desc = pd.DataFrame(
            {
                "Variabel": [names[col] for col in var_cols],
                "n": numeric.count().to_numpy(),
                "Rata-rata": numeric.mean().to_numpy(),
                "SD": numeric.std().to_numpy(),
                "Min": numeric.min().to_numpy(),
                "Median": numeric.median().to_numpy(),
                "Maks": numeric.max().to_numpy(),
            }
        )
        show_table(desc)
    with right:
        chart_title("Pasangan model pada sheet ini")
        pair_rows = [
            {
                "Model": f"{pair.x_key} → {pair.y_key}",
                "X": pair.name,
                "Y": y_labels[pair.y_key],
                "Rumus X di sheet": sheet_data["equations"].get(pair.x_key, "") or "-",
            }
            for pair in spec.pairs
        ]
        show_table(pd.DataFrame(pair_rows))
        for note in sheet_data["notes"]:
            st.caption(note)


# ---------------------------------------------------------------------------
# Kerangka aplikasi
# ---------------------------------------------------------------------------


def data_source_picker(dataset: str) -> tuple[str | Path | object | None, str | None]:
    if dataset == "Data Kalibrasi":
        default_file = first_calibration_file()
        key = "uploaded_calibration"
        label = "Unggah workbook Data Kalibrasi (.xlsx)"
    else:
        default_file = first_existing_file()
        key = "uploaded_workbook"
        label = "Unggah workbook Lab vs Portabel (.xlsx)"
    uploaded = st.file_uploader(label, type=["xlsx"], key=key)
    if uploaded is not None:
        st.success(f"Memakai file unggahan: **{uploaded.name}**")
        return uploaded, uploaded.name
    if default_file:
        st.caption(f"Memakai file lokal **{default_file.name}**. Unggah file lain untuk menggantinya.")
        return default_file, default_file.name
    st.error("Tidak ada file Excel yang sesuai di folder kerja.")
    return None, None


def render_hero(slot, dataset: str, file_name: str | None, chips: list[str]) -> None:
    if dataset == "Data Kalibrasi":
        eyebrow = "Data kalibrasi"
        title = "Regresi Linear Kalibrasi Alat Portabel"
        subtitle = "Uji regresi linear sederhana setiap variabel X terhadap variabel Y laboratorium, per sheet: kadar air, pH, N, P, dan K."
    else:
        eyebrow = "Lab vs portabel"
        title = APP_TITLE
        subtitle = (
            "Seberapa akurat alat portabel dibanding laboratorium, dan faktor tanah apa yang memengaruhi selisihnya. "
            "Data tanah Suleman: lab, alat portabel, tekstur, C-organik, dan kelembapan."
        )
    all_chips = ([file_name] if file_name else []) + chips
    chip_html = "".join(f"<span class='hero-chip'>{chip}</span>" for chip in all_chips)
    slot.markdown(
        f"""
<div class="hero">
  <div class="hero-eyebrow">{eyebrow}</div>
  <div class="hero-title">{title}</div>
  <div class="hero-sub">{subtitle}</div>
  <div class="hero-chips">{chip_html}</div>
</div>
""",
        unsafe_allow_html=True,
    )


def main() -> None:
    st.set_page_config(page_title=APP_TITLE, page_icon=":material/grass:", layout="wide", initial_sidebar_state="collapsed")
    inject_css()
    setup_plotly_theme()

    hero_slot = st.empty()

    dataset_col, nav_col, data_col, help_col = st.columns([1.9, 4.2, 1.1, 1.1], vertical_alignment="center")
    if st.session_state.get("active_dataset") not in DATASETS:
        st.session_state["active_dataset"] = DATASETS[0]
    dataset = dataset_col.segmented_control("Dataset", DATASETS, key="active_dataset", label_visibility="collapsed")
    if dataset not in DATASETS:
        dataset = DATASETS[0]

    with data_col.popover("Sumber data", icon=":material/folder_open:", width="stretch"):
        data_source, file_name = data_source_picker(dataset)
    with help_col.popover("Istilah", icon=":material/menu_book:", width="stretch"):
        st.markdown(CALIBRATION_GLOSSARY if dataset == "Data Kalibrasi" else GLOSSARY)

    pages = CALIBRATION_PAGES if dataset == "Data Kalibrasi" else PAGES
    page_key = "cal_active_page" if dataset == "Data Kalibrasi" else "active_page"
    if st.session_state.get(page_key) not in pages:
        st.session_state[page_key] = pages[0]
    page = nav_col.segmented_control("Halaman", pages, key=page_key, label_visibility="collapsed")
    if page not in pages:
        page = pages[0]

    if data_source is None:
        render_hero(hero_slot, dataset, None, [])
        st.warning("Belum ada data. Buka menu **Sumber data** di kanan atas untuk mengunggah workbook Excel.")
        st.stop()

    if dataset == "Data Kalibrasi":
        with st.spinner("Membaca workbook kalibrasi..."):
            cal = load_calibration_data(data_source)
        sheet_names = list(cal["sheets"])
        n_models = sum(len(CALIBRATION_SPEC_BY_SHEET[name].pairs) for name in sheet_names)
        render_hero(hero_slot, dataset, file_name, [f"{len(sheet_names)} sheet", f"{n_models} model X → Y", "Regresi linear sederhana (OLS)"])
        if cal["missing"]:
            st.warning("Sheet tidak ditemukan di workbook: " + ", ".join(cal["missing"]))
        renderers = {
            "Ringkasan Kalibrasi": render_calibration_overview,
            "Regresi Linear": render_calibration_regression,
            "Data per Sheet": render_calibration_sheets,
        }
        renderers[page](cal)
        return

    with st.spinner("Membaca dan membersihkan workbook..."):
        data = load_data(data_source)
    clean = data["clean"]
    render_hero(
        hero_slot,
        dataset,
        file_name,
        [f"{len(clean)} sampel", f"{clean['SPT'].nunique()} SPT", "Lab vs Portabel 1 dan 2", "pH · N · P · K · Kelembapan"],
    )
    renderers = {
        "Ringkasan": render_overview,
        "Korelasi Lab-Portabel": render_correlation,
        "Regresi Berganda": render_factor_analysis,
    }
    renderers[page](data)


if __name__ == "__main__":
    main()
