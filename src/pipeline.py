"""
NHANES 2013-2014 Multi-Dataset Sleep Analysis Data Pipeline.

Integrates all 9 NHANES datasets on SEQN:
  1. SLQ_H.csv    - Sleep Disorders Questionnaire (Targets + Sleep Hours)
  2. DEMO_H.csv   - Demographics & Socioeconomic Status
  3. PAXDAY_H.csv - Objective Actigraphy Daily Summary (69k+ day records)
  4. PAXHD_H.csv  - Actigraphy Monitor Header Metadata
  5. DPQ_H.csv    - Mental Health Depression Screener (PHQ-9)
  6. BMX_H.csv    - Body Measures (BMI, Waist, Height, Weight, Sagittal Diameter)
  7. BPX_H.csv    - Blood Pressure & Resting Pulse
  8. PAQ_H.csv    - Physical Activity & Sedentary Behavior Questionnaire
  9. DR1TOT_H.csv - Dietary Intake & Nutrients (Caffeine, Alcohol, Sugar, Macros, Minerals)
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

SAS_ZERO_THRESHOLD = 1e-12


def clean_sas_zeros(df: pd.DataFrame) -> pd.DataFrame:
    """Replace SAS floating-point zero representation (~5.3976e-79) with exact 0.0."""
    out = df.copy()
    num_cols = out.select_dtypes(include=[np.number]).columns
    for col in num_cols:
        s = out[col]
        mask = s.notna() & (s.abs() < SAS_ZERO_THRESHOLD) & (s != 0.0)
        if mask.any():
            out.loc[mask, col] = 0.0
    return out


def replace_refused_dk(series: pd.Series, codes: Tuple[float, ...]) -> pd.Series:
    """Convert NHANES Refused / Don't Know sentinel codes to NaN."""
    return series.where(~series.isin(codes), np.nan)


def load_raw_datasets(data_dir: Path) -> Dict[str, pd.DataFrame]:
    """Load all 9 NHANES CSV datasets and clean SAS zero artifacts."""
    names = [
        "SLQ_H",
        "DEMO_H",
        "PAXDAY_H",
        "PAXHD_H",
        "DPQ_H",
        "BMX_H",
        "BPX_H",
        "PAQ_H",
        "DR1TOT_H",
    ]
    datasets: Dict[str, pd.DataFrame] = {}
    for name in names:
        path = data_dir / f"{name}.csv"
        if not path.exists():
            raise FileNotFoundError(f"Required dataset not found: {path}")
        df = pd.read_csv(path)
        datasets[name] = clean_sas_zeros(df)
    return datasets


def process_slq(df: pd.DataFrame) -> pd.DataFrame:
    """Clean Sleep Disorders Questionnaire (SLQ_H)."""
    out = pd.DataFrame({"SEQN": df["SEQN"].astype(int)})
    sleep_hrs = replace_refused_dk(df["SLD010H"], (77.0, 99.0))
    out["sleep_hours"] = sleep_hrs.where((sleep_hrs >= 1.0) & (sleep_hrs <= 16.0), np.nan)

    slq050 = replace_refused_dk(df["SLQ050"], (7.0, 9.0))
    out["trouble_sleeping"] = np.where(slq050 == 1.0, 1.0, np.where(slq050 == 2.0, 0.0, np.nan))

    slq060 = replace_refused_dk(df["SLQ060"], (7.0, 9.0))
    out["sleep_disorder"] = np.where(slq060 == 1.0, 1.0, np.where(slq060 == 2.0, 0.0, np.nan))

    out["short_sleep"] = np.where(
        out["sleep_hours"].notna(), (out["sleep_hours"] < 7.0).astype(float), np.nan
    )
    out["long_sleep"] = np.where(
        out["sleep_hours"].notna(), (out["sleep_hours"] > 9.0).astype(float), np.nan
    )
    out["sleep_duration_cat"] = pd.cut(
        out["sleep_hours"],
        bins=[0, 5.99, 6.99, 9.0, 24.0],
        labels=["Very Short (<6h)", "Insufficient (6-6.9h)", "Optimal (7-9h)", "Long (>9h)"],
    ).astype("object")
    return out


def process_demo(df: pd.DataFrame) -> pd.DataFrame:
    """Clean Demographics (DEMO_H)."""
    out = pd.DataFrame({"SEQN": df["SEQN"].astype(int)})
    out["age"] = df["RIDAGEYR"].astype(float)
    # 1 = Male, 2 = Female -> female flag (0/1)
    out["female"] = np.where(df["RIAGENDR"] == 2.0, 1.0, np.where(df["RIAGENDR"] == 1.0, 0.0, np.nan))
    out["race_ethnicity_code"] = df["RIDRETH3"].astype(float)

    educ = replace_refused_dk(df["DMDEDUC2"], (0.0, 7.0, 9.0))
    out["education_level"] = educ

    martl = replace_refused_dk(df["DMDMARTL"], (0.0, 77.0, 99.0))
    out["marital_status_code"] = martl
    out["married_or_partnered"] = np.where(
        martl.isin([1.0, 6.0]), 1.0, np.where(martl.notna(), 0.0, np.nan)
    )

    out["household_size"] = df["DMDHHSIZ"].astype(float)
    out["income_poverty_ratio"] = df["INDFMPIR"].astype(float)
    return out


def process_pax(paxday: pd.DataFrame, paxhd: pd.DataFrame) -> pd.DataFrame:
    """Aggregate Objective Actigraphy Daily Summary (PAXDAY_H) & Header (PAXHD_H) per SEQN."""
    day = paxday.copy()
    day["SEQN"] = day["SEQN"].astype(int)

    # Valid day criteria: >= 600 valid minutes (10 hours) and low quality flag
    day["is_valid_day"] = (day["PAXVMD"] >= 600.0) & (day["PAXQFD"] <= 100.0)
    # Full 24h-ish day for accurate sleep/wake minute totals (>= 1200 valid mins)
    day["is_full_day"] = (day["PAXVMD"] >= 1200.0) & (day["PAXQFD"] <= 100.0)
    day["is_weekend"] = day["PAXDAYWD"].isin([1, 7])

    valid = day[day["is_valid_day"]].copy()
    full = day[day["is_full_day"]].copy()

    # Aggregate overall valid day stats
    agg_valid = valid.groupby("SEQN").agg(
        act_valid_days=("PAXDAYD", "count"),
        act_mims_mean=("PAXMTSD", "mean"),
        act_mims_std=("PAXMTSD", "std"),
        act_lux_mean=("PAXLXSD", "mean"),
        act_nonwear_mins_mean=("PAXNWMD", "mean"),
    )

    # Aggregate full-day sleep/wake stats (avoids partial first/last day bias)
    agg_full = full.groupby("SEQN").agg(
        act_full_days=("PAXDAYD", "count"),
        act_sleep_mins_mean=("PAXSWMD", "mean"),
        act_sleep_mins_std=("PAXSWMD", "std"),
        act_wake_mins_mean=("PAXWWMD", "mean"),
    )

    # Weekday vs Weekend sleep minutes (social jetlag proxy)
    wkday_sleep = (
        full[~full["is_weekend"]]
        .groupby("SEQN")["PAXSWMD"]
        .mean()
        .rename("act_weekday_sleep_mins")
    )
    wkend_sleep = (
        full[full["is_weekend"]]
        .groupby("SEQN")["PAXSWMD"]
        .mean()
        .rename("act_weekend_sleep_mins")
    )

    # Weekday vs Weekend MIMS
    wkday_mims = (
        valid[~valid["is_weekend"]]
        .groupby("SEQN")["PAXMTSD"]
        .mean()
        .rename("act_weekday_mims")
    )
    wkend_mims = (
        valid[valid["is_weekend"]]
        .groupby("SEQN")["PAXMTSD"]
        .mean()
        .rename("act_weekend_mims")
    )

    # Header features (PAXHD_H)
    hd = pd.DataFrame({"SEQN": paxhd["SEQN"].astype(int)})
    hd["act_monitor_status"] = paxhd["PAXSTS"].astype(float)
    hand = replace_refused_dk(paxhd["PAXHAND"], (0.0, 9.0))
    hd["act_dominant_hand"] = np.where(hand == 1.0, 1.0, np.where(hand == 2.0, 0.0, np.nan))
    orient = replace_refused_dk(paxhd["PAXORENT"], (0.0, 9.0))
    hd["act_orient_up"] = np.where(orient == 1.0, 1.0, np.where(orient == 2.0, 0.0, np.nan))
    hd["act_wear_span_days"] = np.where(
        (paxhd["PAXSTS"] == 1.0) & (paxhd["PAXLDAY"] > 0),
        (paxhd["PAXLDAY"] - paxhd["PAXFDAY"]).clip(lower=0),
        np.nan,
    )

    out = hd.set_index("SEQN").join([agg_valid, agg_full, wkday_sleep, wkend_sleep, wkday_mims, wkend_mims], how="outer")
    out["act_sleep_hours_mean"] = out["act_sleep_mins_mean"] / 60.0
    out["act_wake_hours_mean"] = out["act_wake_mins_mean"] / 60.0
    out["act_sleep_wake_ratio"] = out["act_sleep_mins_mean"] / out["act_wake_mins_mean"].replace(0, np.nan)
    out["act_lux_log_mean"] = np.log1p(out["act_lux_mean"].clip(lower=0))
    out["act_social_jetlag_mins"] = out["act_weekend_sleep_mins"] - out["act_weekday_sleep_mins"]
    out["act_weekend_mims_delta"] = out["act_weekend_mims"] - out["act_weekday_mims"]
    return out.reset_index()


def process_dpq(df: pd.DataFrame) -> pd.DataFrame:
    """Clean PHQ-9 Depression Screener (DPQ_H)."""
    out = pd.DataFrame({"SEQN": df["SEQN"].astype(int)})
    items = [f"DPQ0{i}0" for i in range(1, 10)]
    cleaned_items = pd.DataFrame(index=df.index)
    for col in items:
        s = replace_refused_dk(df[col], (7.0, 9.0))
        cleaned_items[col] = s.where((s >= 0.0) & (s <= 3.0), np.nan)

    # Full PHQ-9 score (require at least 7 of 9 items answered, scale up if 7-8)
    answered = cleaned_items.notna().sum(axis=1)
    out["phq9_total"] = np.where(
        answered >= 7,
        cleaned_items.mean(axis=1) * 9.0,
        np.nan,
    )

    # Non-sleep PHQ-9 score (excludes DPQ030 sleep & DPQ040 fatigue to avoid circular leakage)
    non_sleep_cols = [c for c in items if c not in ("DPQ030", "DPQ040")]
    ans_ns = cleaned_items[non_sleep_cols].notna().sum(axis=1)
    out["phq9_non_sleep_score"] = np.where(
        ans_ns >= 6,
        cleaned_items[non_sleep_cols].mean(axis=1) * 7.0,
        np.nan,
    )

    out["dpq_anhedonia"] = cleaned_items["DPQ010"]
    out["dpq_depressed_mood"] = cleaned_items["DPQ020"]
    out["dpq_sleep_problem"] = cleaned_items["DPQ030"]
    out["dpq_fatigue"] = cleaned_items["DPQ040"]

    imp = replace_refused_dk(df["DPQ100"], (7.0, 9.0))
    out["dpq_functional_impairment"] = imp.where((imp >= 0.0) & (imp <= 3.0), np.nan)

    out["depression_moderate_plus"] = np.where(
        out["phq9_total"].notna(), (out["phq9_total"] >= 10.0).astype(float), np.nan
    )
    return out


def process_bmx(df: pd.DataFrame) -> pd.DataFrame:
    """Clean Body Measures (BMX_H)."""
    out = pd.DataFrame({"SEQN": df["SEQN"].astype(int)})
    out["weight_kg"] = df["BMXWT"].astype(float)
    out["height_cm"] = df["BMXHT"].astype(float)
    out["bmi"] = df["BMXBMI"].astype(float)
    out["waist_cm"] = df["BMXWAIST"].astype(float)
    out["arm_circ_cm"] = df["BMXARMC"].astype(float)
    out["sagittal_ab_cm"] = df["BMDAVSAD"].astype(float)
    out["waist_to_height"] = out["waist_cm"] / out["height_cm"].replace(0, np.nan)
    return out


def process_bpx(df: pd.DataFrame) -> pd.DataFrame:
    """Clean Blood Pressure & Heart Rate (BPX_H)."""
    out = pd.DataFrame({"SEQN": df["SEQN"].astype(int)})
    sbp_cols = ["BPXSY1", "BPXSY2", "BPXSY3", "BPXSY4"]
    dbp_cols = ["BPXDI1", "BPXDI2", "BPXDI3", "BPXDI4"]

    sbp = df[sbp_cols].where(df[sbp_cols] > 40.0, np.nan)
    dbp = df[dbp_cols].where(df[dbp_cols] > 20.0, np.nan)

    out["sbp_mean"] = sbp.mean(axis=1)
    out["dbp_mean"] = dbp.mean(axis=1)
    out["pulse_pressure"] = out["sbp_mean"] - out["dbp_mean"]
    out["pulse_bpm"] = df["BPXPLS"].where((df["BPXPLS"] >= 30.0) & (df["BPXPLS"] <= 200.0), np.nan)
    out["hypertension_flag"] = np.where(
        out["sbp_mean"].notna() & out["dbp_mean"].notna(),
        ((out["sbp_mean"] >= 130.0) | (out["dbp_mean"] >= 80.0)).astype(float),
        np.nan,
    )
    return out


def _pa_domain_weekly_mins(df: pd.DataFrame, yes_col: str, days_col: str, mins_col: str) -> pd.Series:
    """Compute weekly minutes for an NHANES PAQ domain (handles 7/9, 77/99, 7777/9999)."""
    yes = replace_refused_dk(df[yes_col], (0.0, 7.0, 9.0))
    days = replace_refused_dk(df[days_col], (77.0, 99.0))
    mins = replace_refused_dk(df[mins_col], (7777.0, 9999.0))
    weekly = np.where(
        yes == 2.0,
        0.0,
        np.where((yes == 1.0) & days.notna() & mins.notna(), days * mins, np.nan),
    )
    return pd.Series(weekly, index=df.index, dtype=float)


def process_paq(df: pd.DataFrame) -> pd.DataFrame:
    """Clean Physical Activity Questionnaire (PAQ_H)."""
    out = pd.DataFrame({"SEQN": df["SEQN"].astype(int)})
    vig_work = _pa_domain_weekly_mins(df, "PAQ605", "PAQ610", "PAD615")
    mod_work = _pa_domain_weekly_mins(df, "PAQ620", "PAQ625", "PAD630")
    trans = _pa_domain_weekly_mins(df, "PAQ635", "PAQ640", "PAD645")
    vig_rec = _pa_domain_weekly_mins(df, "PAQ650", "PAQ655", "PAD660")
    mod_rec = _pa_domain_weekly_mins(df, "PAQ665", "PAQ670", "PAD675")

    out["paq_vigorous_mins_wk"] = (vig_work.fillna(0) + vig_rec.fillna(0)).where(
        vig_work.notna() | vig_rec.notna(), np.nan
    )
    out["paq_moderate_mins_wk"] = (mod_work.fillna(0) + mod_rec.fillna(0) + trans.fillna(0)).where(
        mod_work.notna() | mod_rec.notna() | trans.notna(), np.nan
    )
    out["paq_total_mvpa_mins_wk"] = out["paq_vigorous_mins_wk"].fillna(0) + out["paq_moderate_mins_wk"].fillna(0)
    out.loc[out["paq_vigorous_mins_wk"].isna() & out["paq_moderate_mins_wk"].isna(), "paq_total_mvpa_mins_wk"] = np.nan

    sed = replace_refused_dk(df["PAD680"], (7777.0, 9999.0))
    # 0 in PAD680 when PAQ605 is 0 represents skipped questionnaire (under 12)
    sed = sed.where((sed > 0.0) & (sed <= 1440.0), np.nan)
    out["sedentary_mins_day"] = sed

    # Screen time codes: 8 = does not watch TV / use PC -> 0h; 0 = <1h -> 0.5h; 1..5 -> 1..5h
    def map_screen_hours(s: pd.Series) -> pd.Series:
        s = replace_refused_dk(s, (77.0, 99.0))
        return s.replace({8.0: 0.0, 0.0: 0.5})

    out["tv_hours_day"] = map_screen_hours(df["PAQ710"])
    out["pc_hours_day"] = map_screen_hours(df["PAQ715"])
    out["total_screen_hours_day"] = out["tv_hours_day"] + out["pc_hours_day"]
    return out


def process_dr1tot(df: pd.DataFrame) -> pd.DataFrame:
    """Clean Dietary Intake Total Nutrients (DR1TOT_H)."""
    out = pd.DataFrame({"SEQN": df["SEQN"].astype(int)})
    # Keep reliable dietary recall status (DR1DRSTZ == 1) when available, else NaN
    reliable = df["DR1DRSTZ"] == 1.0

    col_map = {
        "DR1TKCAL": "diet_calories_kcal",
        "DR1TPROT": "diet_protein_g",
        "DR1TCARB": "diet_carbs_g",
        "DR1TSUGR": "diet_sugar_g",
        "DR1TFIBE": "diet_fiber_g",
        "DR1TTFAT": "diet_fat_g",
        "DR1TSFAT": "diet_sat_fat_g",
        "DR1TCHOL": "diet_chol_mg",
        "DR1TMAGN": "diet_magnesium_mg",
        "DR1TCALC": "diet_calcium_mg",
        "DR1TIRON": "diet_iron_mg",
        "DR1TSODI": "diet_sodium_mg",
        "DR1TCAFF": "diet_caffeine_mg",
        "DR1TALCO": "diet_alcohol_g",
        "DR1TMOIS": "diet_moisture_g",
        "DR1TVD": "diet_vit_d_mcg",
    }
    for src, dst in col_map.items():
        if src in df.columns:
            out[dst] = np.where(reliable, df[src].astype(float), np.nan)

    kcal = out["diet_calories_kcal"].replace(0, np.nan)
    out["diet_caffeine_per_1000kcal"] = (out["diet_caffeine_mg"] / kcal) * 1000.0
    out["diet_sugar_pct_kcal"] = (out["diet_sugar_g"] * 4.0 / kcal) * 100.0
    out["diet_alcohol_any"] = np.where(
        out["diet_alcohol_g"].notna(), (out["diet_alcohol_g"] > 0.0).astype(float), np.nan
    )
    return out


def build_master_dataset(data_dir: Path | str = "data") -> pd.DataFrame:
    """Load, clean, engineer features, and merge all 9 NHANES datasets on SEQN."""
    data_path = Path(data_dir)
    raw = load_raw_datasets(data_path)

    slq = process_slq(raw["SLQ_H"])
    demo = process_demo(raw["DEMO_H"])
    pax = process_pax(raw["PAXDAY_H"], raw["PAXHD_H"])
    dpq = process_dpq(raw["DPQ_H"])
    bmx = process_bmx(raw["BMX_H"])
    bpx = process_bpx(raw["BPX_H"])
    paq = process_paq(raw["PAQ_H"])
    diet = process_dr1tot(raw["DR1TOT_H"])

    # Anchor on SLQ_H (6,464 participants with sleep questionnaire data)
    master = slq.copy()
    for part in [demo, pax, dpq, bmx, bpx, paq, diet]:
        master = master.merge(part, on="SEQN", how="left")

    # Cross-domain engineered features
    master["self_vs_actigraphy_gap_hrs"] = master["sleep_hours"] - master["act_sleep_hours_mean"]
    master["caffeine_high_flag"] = np.where(
        master["diet_caffeine_mg"].notna(), (master["diet_caffeine_mg"] >= 200.0).astype(float), np.nan
    )
    master["sedentary_high_flag"] = np.where(
        master["sedentary_mins_day"].notna(), (master["sedentary_mins_day"] >= 480.0).astype(float), np.nan
    )
    master["obesity_flag"] = np.where(
        master["bmi"].notna(), (master["bmi"] >= 30.0).astype(float), np.nan
    )

    # Composite Sleep Health Score (0-100, analytical index for exploration)
    # Rewards 7-9h sleep, no trouble sleeping, no sleep disorder, low social jetlag, regular actigraphy sleep
    score = np.full(len(master), 75.0)
    hrs = master["sleep_hours"].fillna(7.0)
    score -= np.abs(hrs - 7.5).clip(upper=4.0) * 8.0
    score -= master["trouble_sleeping"].fillna(0.0) * 20.0
    score -= master["sleep_disorder"].fillna(0.0) * 20.0
    score -= (master["act_social_jetlag_mins"].abs().fillna(0.0) / 60.0).clip(upper=3.0) * 4.0
    score += np.where(master["paq_total_mvpa_mins_wk"].fillna(0.0) >= 150.0, 5.0, 0.0)
    master["sleep_health_index"] = np.clip(score, 0.0, 100.0).round(1)

    return master


if __name__ == "__main__":
    df = build_master_dataset("data")
    print(f"Master dataset shape: {df.shape}")
    print("Target distributions:")
    print("  sleep_hours:", df["sleep_hours"].describe().to_dict())
    print("  trouble_sleeping:", df["trouble_sleeping"].value_counts(dropna=False).to_dict())
    print("  sleep_disorder:", df["sleep_disorder"].value_counts(dropna=False).to_dict())
    print("  short_sleep:", df["short_sleep"].value_counts(dropna=False).to_dict())
    print("\nMissingness summary (top 15):")
    print(df.isna().mean().sort_values(ascending=False).head(15).round(3))
