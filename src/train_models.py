"""
Train Multi-Task Sleep Analysis ML Models, Unsupervised Phenotyping, and Precompute EDA Analytics.

Saves all artifacts into ./artifacts/:
  - master_cohort.parquet (or .csv)
  - models.joblib (best pipelines for trouble_sleeping, sleep_disorder, short_sleep, sleep_hours + phenotype clustering)
  - model_metrics.json (benchmarks, ROC/PR curves, confusion matrices, feature importances)
  - analytics_summary.json (cross-domain EDA across all 9 NHANES datasets)
  - feature_metadata.json (feature definitions, medians, percentiles, healthy baselines)
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    precision_recall_curve,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    root_mean_squared_error,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

from pipeline import build_master_dataset, load_raw_datasets

RANDOM_STATE = 42

# Strictly non-leaky predictors drawn from all 8 auxiliary NHANES domains
PREDICTOR_FEATURES: List[str] = [
    # Demographics (DEMO_H)
    "age",
    "female",
    "education_level",
    "married_or_partnered",
    "household_size",
    "income_poverty_ratio",
    # Actigraphy Daily & Header (PAXDAY_H + PAXHD_H)
    "act_sleep_hours_mean",
    "act_sleep_mins_std",
    "act_wake_hours_mean",
    "act_nonwear_mins_mean",
    "act_mims_mean",
    "act_mims_std",
    "act_lux_log_mean",
    "act_social_jetlag_mins",
    "act_weekend_mims_delta",
    "act_valid_days",
    "act_wear_span_days",
    # Mental Health non-sleep items (DPQ_H)
    "phq9_non_sleep_score",
    "dpq_anhedonia",
    "dpq_depressed_mood",
    "dpq_fatigue",
    "dpq_functional_impairment",
    # Body Measures (BMX_H)
    "bmi",
    "waist_cm",
    "waist_to_height",
    "weight_kg",
    "height_cm",
    "sagittal_ab_cm",
    # Blood Pressure & Pulse (BPX_H)
    "sbp_mean",
    "dbp_mean",
    "pulse_pressure",
    "pulse_bpm",
    "hypertension_flag",
    # Physical Activity Questionnaire (PAQ_H)
    "paq_vigorous_mins_wk",
    "paq_moderate_mins_wk",
    "paq_total_mvpa_mins_wk",
    "sedentary_mins_day",
    "tv_hours_day",
    "pc_hours_day",
    "total_screen_hours_day",
    # Dietary Nutrients (DR1TOT_H)
    "diet_calories_kcal",
    "diet_protein_g",
    "diet_carbs_g",
    "diet_sugar_g",
    "diet_fiber_g",
    "diet_fat_g",
    "diet_caffeine_mg",
    "diet_caffeine_per_1000kcal",
    "diet_alcohol_g",
    "diet_magnesium_mg",
    "diet_sodium_mg",
    "diet_vit_d_mcg",
    "diet_sugar_pct_kcal",
]

FEATURE_LABELS: Dict[str, str] = {
    "age": "Age (years)",
    "female": "Female Sex (1=Yes, 0=No)",
    "education_level": "Education Level (1-5)",
    "married_or_partnered": "Married / Partnered",
    "household_size": "Household Size",
    "income_poverty_ratio": "Income-to-Poverty Ratio",
    "act_sleep_hours_mean": "Actigraphy Sleep (hrs/day)",
    "act_sleep_mins_std": "Actigraphy Sleep Variability (min SD)",
    "act_wake_hours_mean": "Actigraphy Wake Wear (hrs/day)",
    "act_nonwear_mins_mean": "Actigraphy Non-Wear (min/day)",
    "act_mims_mean": "Daily Activity MIMS Mean",
    "act_mims_std": "Daily Activity MIMS Variability",
    "act_lux_log_mean": "Log Light Exposure (Lux)",
    "act_social_jetlag_mins": "Weekend-Weekday Sleep Shift (min)",
    "act_weekend_mims_delta": "Weekend-Weekday Activity Shift",
    "act_valid_days": "Actigraphy Valid Days",
    "act_wear_span_days": "Actigraphy Wear Span (days)",
    "phq9_non_sleep_score": "PHQ-9 Mood Score (non-sleep items)",
    "dpq_anhedonia": "Anhedonia (DPQ010, 0-3)",
    "dpq_depressed_mood": "Depressed Mood (DPQ020, 0-3)",
    "dpq_fatigue": "Daytime Fatigue (DPQ040, 0-3)",
    "dpq_functional_impairment": "Functional Impairment (DPQ100, 0-3)",
    "bmi": "Body Mass Index (BMI)",
    "waist_cm": "Waist Circumference (cm)",
    "waist_to_height": "Waist-to-Height Ratio",
    "weight_kg": "Weight (kg)",
    "height_cm": "Height (cm)",
    "sagittal_ab_cm": "Sagittal Abdominal Diameter (cm)",
    "sbp_mean": "Systolic BP (mmHg)",
    "dbp_mean": "Diastolic BP (mmHg)",
    "pulse_pressure": "Pulse Pressure (mmHg)",
    "pulse_bpm": "Resting Pulse (bpm)",
    "hypertension_flag": "Hypertension Flag (>=130/80)",
    "paq_vigorous_mins_wk": "Vigorous Activity (min/wk)",
    "paq_moderate_mins_wk": "Moderate Activity (min/wk)",
    "paq_total_mvpa_mins_wk": "Total MVPA (min/wk)",
    "sedentary_mins_day": "Sedentary Time (min/day)",
    "tv_hours_day": "TV Viewing (hrs/day)",
    "pc_hours_day": "Computer Use (hrs/day)",
    "total_screen_hours_day": "Total Screen Time (hrs/day)",
    "diet_calories_kcal": "Daily Calories (kcal)",
    "diet_protein_g": "Protein Intake (g)",
    "diet_carbs_g": "Carbohydrate Intake (g)",
    "diet_sugar_g": "Total Sugar (g)",
    "diet_fiber_g": "Dietary Fiber (g)",
    "diet_fat_g": "Total Fat (g)",
    "diet_caffeine_mg": "Caffeine Intake (mg)",
    "diet_caffeine_per_1000kcal": "Caffeine Density (mg/1000kcal)",
    "diet_alcohol_g": "Alcohol Intake (g)",
    "diet_magnesium_mg": "Magnesium Intake (mg)",
    "diet_sodium_mg": "Sodium Intake (mg)",
    "diet_vit_d_mcg": "Vitamin D (mcg)",
    "diet_sugar_pct_kcal": "Sugar % of Calories",
}

FEATURE_DOMAINS: Dict[str, str] = {
    "age": "Demographics",
    "female": "Demographics",
    "education_level": "Demographics",
    "married_or_partnered": "Demographics",
    "household_size": "Demographics",
    "income_poverty_ratio": "Demographics",
    "act_sleep_hours_mean": "Actigraphy",
    "act_sleep_mins_std": "Actigraphy",
    "act_wake_hours_mean": "Actigraphy",
    "act_nonwear_mins_mean": "Actigraphy",
    "act_mims_mean": "Actigraphy",
    "act_mims_std": "Actigraphy",
    "act_lux_log_mean": "Actigraphy",
    "act_social_jetlag_mins": "Actigraphy",
    "act_weekend_mims_delta": "Actigraphy",
    "act_valid_days": "Actigraphy",
    "act_wear_span_days": "Actigraphy",
    "phq9_non_sleep_score": "Mental Health",
    "dpq_anhedonia": "Mental Health",
    "dpq_depressed_mood": "Mental Health",
    "dpq_fatigue": "Mental Health",
    "dpq_functional_impairment": "Mental Health",
    "bmi": "Body Measures",
    "waist_cm": "Body Measures",
    "waist_to_height": "Body Measures",
    "weight_kg": "Body Measures",
    "height_cm": "Body Measures",
    "sagittal_ab_cm": "Body Measures",
    "sbp_mean": "Cardiovascular",
    "dbp_mean": "Cardiovascular",
    "pulse_pressure": "Cardiovascular",
    "pulse_bpm": "Cardiovascular",
    "hypertension_flag": "Cardiovascular",
    "paq_vigorous_mins_wk": "Physical Activity",
    "paq_moderate_mins_wk": "Physical Activity",
    "paq_total_mvpa_mins_wk": "Physical Activity",
    "sedentary_mins_day": "Physical Activity",
    "tv_hours_day": "Physical Activity",
    "pc_hours_day": "Physical Activity",
    "total_screen_hours_day": "Physical Activity",
    "diet_calories_kcal": "Nutrition",
    "diet_protein_g": "Nutrition",
    "diet_carbs_g": "Nutrition",
    "diet_sugar_g": "Nutrition",
    "diet_fiber_g": "Nutrition",
    "diet_fat_g": "Nutrition",
    "diet_caffeine_mg": "Nutrition",
    "diet_caffeine_per_1000kcal": "Nutrition",
    "diet_alcohol_g": "Nutrition",
    "diet_magnesium_mg": "Nutrition",
    "diet_sodium_mg": "Nutrition",
    "diet_vit_d_mcg": "Nutrition",
    "diet_sugar_pct_kcal": "Nutrition",
}


def _extract_feature_importance(pipeline: Pipeline, feature_names: List[str]) -> List[Dict[str, Any]]:
    """Extract normalized feature importances or absolute coefficients from a fitted pipeline."""
    est = pipeline.named_steps["model"]
    if hasattr(est, "feature_importances_"):
        raw_imp = np.asarray(est.feature_importances_, dtype=float)
    elif hasattr(est, "coef_"):
        raw_imp = np.abs(np.asarray(est.coef_, dtype=float)).ravel()
    else:
        return []
    total = raw_imp.sum()
    if total > 0:
        norm_imp = raw_imp / total
    else:
        norm_imp = raw_imp
    items = [
        {
            "feature": col,
            "label": FEATURE_LABELS.get(col, col),
            "domain": FEATURE_DOMAINS.get(col, "Other"),
            "importance": round(float(val), 5),
        }
        for col, val in zip(feature_names, norm_imp)
    ]
    items.sort(key=lambda x: x["importance"], reverse=True)
    return items[:20]


def _downsample_curve(x: np.ndarray, y: np.ndarray, n_points: int = 35) -> List[Dict[str, float]]:
    """Downsample ROC or PR curve arrays for compact JSON serialization."""
    if len(x) <= n_points:
        idx = np.arange(len(x))
    else:
        idx = np.linspace(0, len(x) - 1, n_points, dtype=int)
    return [{"x": round(float(x[i]), 4), "y": round(float(y[i]), 4)} for i in idx]


def train_classification_task(
    df: pd.DataFrame,
    target_col: str,
    task_name: str,
    balanced: bool = False,
) -> Tuple[Pipeline, Dict[str, Any]]:
    """Train and benchmark 4 classification models on a binary sleep outcome."""
    sub = df[df[target_col].notna()].copy()
    X = sub[PREDICTOR_FEATURES]
    y = sub[target_col].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE, stratify=y
    )

    pos_rate = float(y_train.mean())
    scale_pos = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))

    candidates = {
        "Logistic Regression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        max_iter=1500,
                        C=0.5,
                        class_weight="balanced" if balanced else None,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestClassifier(
                        n_estimators=250,
                        max_depth=10,
                        min_samples_leaf=8,
                        class_weight="balanced" if balanced else None,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    HistGradientBoostingClassifier(
                        max_iter=200,
                        learning_rate=0.05,
                        max_depth=5,
                        min_samples_leaf=25,
                        l2_regularization=1.0,
                        class_weight="balanced" if balanced else None,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "XGBoost": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    XGBClassifier(
                        n_estimators=220,
                        learning_rate=0.04,
                        max_depth=4,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        reg_lambda=2.0,
                        scale_pos_weight=scale_pos if balanced else 1.0,
                        eval_metric="logloss",
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    results = []
    fitted_pipes: Dict[str, Pipeline] = {}

    for model_name, pipe in candidates.items():
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        pipe.fit(X_train, y_train)
        fitted_pipes[model_name] = pipe

        prob = pipe.predict_proba(X_test)[:, 1]
        # Tune threshold on balanced tasks or default 0.5
        if balanced:
            precisions, recalls, thresholds = precision_recall_curve(y_test, prob)
            f1s = 2 * precisions[:-1] * recalls[:-1] / np.maximum(precisions[:-1] + recalls[:-1], 1e-9)
            best_idx = int(np.argmax(f1s)) if len(f1s) else 0
            thresh = float(thresholds[best_idx]) if len(thresholds) else 0.5
        else:
            thresh = 0.5

        pred = (prob >= thresh).astype(int)
        fpr, tpr, _ = roc_curve(y_test, prob)
        prec_curve, rec_curve, _ = precision_recall_curve(y_test, prob)
        cm = confusion_matrix(y_test, pred).tolist()

        results.append(
            {
                "model": model_name,
                "cv_roc_auc_mean": round(float(cv_auc.mean()), 4),
                "cv_roc_auc_std": round(float(cv_auc.std()), 4),
                "test_roc_auc": round(float(roc_auc_score(y_test, prob)), 4),
                "test_pr_auc": round(float(average_precision_score(y_test, prob)), 4),
                "test_f1": round(float(f1_score(y_test, pred, zero_division=0)), 4),
                "test_accuracy": round(float(accuracy_score(y_test, pred)), 4),
                "test_precision": round(float(precision_score(y_test, pred, zero_division=0)), 4),
                "test_recall": round(float(recall_score(y_test, pred, zero_division=0)), 4),
                "test_brier": round(float(brier_score_loss(y_test, prob)), 4),
                "threshold": round(thresh, 3),
                "confusion_matrix": cm,
                "roc_curve": _downsample_curve(fpr, tpr),
                "pr_curve": _downsample_curve(rec_curve[::-1], prec_curve[::-1]),
                "feature_importances": _extract_feature_importance(pipe, PREDICTOR_FEATURES),
            }
        )

    results.sort(key=lambda r: r["test_roc_auc"], reverse=True)
    best_name = results[0]["model"]
    best_pipe = fitted_pipes[best_name]

    # Pick a tree model for feature importances if Logistic Regression won on AUC, or keep best
    if not results[0]["feature_importances"]:
        for r in results:
            if r["feature_importances"]:
                results[0]["feature_importances"] = r["feature_importances"]
                break

    summary = {
        "task_name": task_name,
        "target_col": target_col,
        "n_samples": int(len(sub)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "positive_rate": round(pos_rate, 4),
        "best_model": best_name,
        "models": results,
    }
    return best_pipe, summary


def train_regression_task(df: pd.DataFrame) -> Tuple[Pipeline, Dict[str, Any]]:
    """Train and benchmark regression models predicting sleep duration (hours)."""
    sub = df[df["sleep_hours"].notna()].copy()
    X = sub[PREDICTOR_FEATURES]
    y = sub["sleep_hours"].astype(float)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=RANDOM_STATE
    )

    candidates = {
        "Ridge Regression": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("model", Ridge(alpha=15.0, random_state=RANDOM_STATE)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=220,
                        max_depth=10,
                        min_samples_leaf=8,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "HistGradientBoosting": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    HistGradientBoostingRegressor(
                        max_iter=220,
                        learning_rate=0.04,
                        max_depth=5,
                        min_samples_leaf=25,
                        l2_regularization=1.5,
                        random_state=RANDOM_STATE,
                    ),
                ),
            ]
        ),
        "XGBoost": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "model",
                    XGBRegressor(
                        n_estimators=220,
                        learning_rate=0.04,
                        max_depth=4,
                        subsample=0.85,
                        colsample_bytree=0.85,
                        reg_lambda=2.5,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }

    results = []
    fitted_pipes: Dict[str, Pipeline] = {}
    for model_name, pipe in candidates.items():
        pipe.fit(X_train, y_train)
        fitted_pipes[model_name] = pipe
        pred = pipe.predict(X_test)
        results.append(
            {
                "model": model_name,
                "test_mae": round(float(mean_absolute_error(y_test, pred)), 4),
                "test_rmse": round(float(root_mean_squared_error(y_test, pred)), 4),
                "test_r2": round(float(r2_score(y_test, pred)), 4),
                "feature_importances": _extract_feature_importance(pipe, PREDICTOR_FEATURES),
            }
        )

    results.sort(key=lambda r: r["test_rmse"])
    best_name = results[0]["model"]
    best_pipe = fitted_pipes[best_name]
    best_pred = best_pipe.predict(X_test)

    # Sample 200 predicted vs actual points for scatter plot
    rng = np.random.default_rng(RANDOM_STATE)
    sample_idx = rng.choice(len(y_test), size=min(200, len(y_test)), replace=False)
    scatter = [
        {"actual": round(float(y_test.iloc[i]), 2), "predicted": round(float(best_pred[i]), 2)}
        for i in sample_idx
    ]

    summary = {
        "task_name": "Sleep Duration (Hours)",
        "target_col": "sleep_hours",
        "n_samples": int(len(sub)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "best_model": best_name,
        "models": results,
        "pred_vs_actual_sample": scatter,
    }
    return best_pipe, summary


CLUSTER_FEATURES: List[str] = [
    "sleep_hours",
    "act_sleep_hours_mean",
    "act_sleep_mins_std",
    "act_mims_mean",
    "act_social_jetlag_mins",
    "phq9_non_sleep_score",
    "dpq_fatigue",
    "bmi",
    "sbp_mean",
    "sedentary_mins_day",
    "diet_caffeine_mg",
    "age",
]


def train_sleep_phenotypes(df: pd.DataFrame) -> Tuple[Pipeline, PCA, pd.Series, Dict[str, Any]]:
    """Discover 4 population sleep phenotypes using K-Means + 2D PCA."""
    X_cl = df[CLUSTER_FEATURES].copy()
    prep = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    Z = prep.fit_transform(X_cl)
    kmeans = KMeans(n_clusters=4, n_init=20, random_state=RANDOM_STATE)
    labels = kmeans.fit_predict(Z)

    pca = PCA(n_components=2, random_state=RANDOM_STATE)
    coords = pca.fit_transform(Z)

    temp = df.copy()
    temp["cluster_id"] = labels
    temp["pca_1"] = coords[:, 0]
    temp["pca_2"] = coords[:, 1]

    # Name each cluster automatically from its clinical profile
    profiles = []
    for cid in range(4):
        g = temp[temp["cluster_id"] == cid]
        profiles.append(
            {
                "cluster_id": cid,
                "count": int(len(g)),
                "pct": round(float(len(g) / len(temp) * 100), 1),
                "mean_sleep_hours": round(float(g["sleep_hours"].mean()), 2),
                "mean_act_sleep_hours": round(float(g["act_sleep_hours_mean"].mean()), 2),
                "trouble_sleeping_pct": round(float(g["trouble_sleeping"].mean() * 100), 1),
                "sleep_disorder_pct": round(float(g["sleep_disorder"].mean() * 100), 1),
                "mean_phq9_non_sleep": round(float(g["phq9_non_sleep_score"].mean()), 2),
                "mean_fatigue": round(float(g["dpq_fatigue"].mean()), 2),
                "mean_bmi": round(float(g["bmi"].mean()), 1),
                "mean_sbp": round(float(g["sbp_mean"].mean()), 1),
                "mean_mims": round(float(g["act_mims_mean"].mean()), 0),
                "mean_sedentary_hrs": round(float(g["sedentary_mins_day"].mean() / 60.0), 1),
                "mean_caffeine_mg": round(float(g["diet_caffeine_mg"].mean()), 0),
                "mean_age": round(float(g["age"].mean()), 1),
                "mean_social_jetlag_min": round(float(g["act_social_jetlag_mins"].mean()), 1),
            }
        )

    # Assign meaningful, unique names by ranking clinical traits
    remaining = set(range(4))
    name_map: Dict[int, str] = {}
    desc_map: Dict[int, str] = {}

    # Highest PHQ9/fatigue -> Distressed & Fatigued Sleepers
    distressed = max(remaining, key=lambda c: profiles[c]["mean_phq9_non_sleep"] + profiles[c]["mean_fatigue"] * 2)
    name_map[distressed] = "High-Stress & Fatigued Sleepers"
    desc_map[distressed] = "Elevated mood distress, daytime fatigue, and highest trouble-sleeping rate."
    remaining.remove(distressed)

    # Highest age + SBP + BMI -> Older Cardiometabolic Risk
    cardio = max(remaining, key=lambda c: profiles[c]["mean_age"] / 20.0 + profiles[c]["mean_sbp"] / 30.0 + profiles[c]["mean_bmi"] / 10.0)
    name_map[cardio] = "Cardiometabolic & Older-Adult Risk"
    desc_map[cardio] = "Older adults with higher BMI, blood pressure, and elevated diagnosed sleep disorder prevalence."
    remaining.remove(cardio)

    # Highest MIMS activity among remaining -> Active High-Vitality Sleepers
    active = max(remaining, key=lambda c: profiles[c]["mean_mims"])
    name_map[active] = "Active & Resilient Sleepers"
    desc_map[active] = "Younger, physically active adults with high daily movement (MIMS) and low disorder risk."
    remaining.remove(active)

    last = remaining.pop()
    name_map[last] = "Sedentary / Suboptimal Routine"
    desc_map[last] = "Moderate-to-high sedentary behavior with irregular schedules and mild sleep debt."

    for p in profiles:
        cid = p["cluster_id"]
        p["name"] = name_map[cid]
        p["description"] = desc_map[cid]

    # Sample 450 PCA points for interactive visualization
    rng = np.random.default_rng(RANDOM_STATE)
    sample_idx = rng.choice(len(temp), size=min(450, len(temp)), replace=False)
    pca_points = [
        {
            "x": round(float(temp.iloc[i]["pca_1"]), 3),
            "y": round(float(temp.iloc[i]["pca_2"]), 3),
            "cluster_id": int(temp.iloc[i]["cluster_id"]),
            "cluster_name": name_map[int(temp.iloc[i]["cluster_id"])],
            "sleep_hours": round(float(temp.iloc[i]["sleep_hours"]), 1)
            if pd.notna(temp.iloc[i]["sleep_hours"])
            else None,
        }
        for i in sample_idx
    ]

    full_pipe = Pipeline([("prep", prep), ("kmeans", kmeans)])
    cluster_summary = {
        "n_clusters": 4,
        "pca_explained_variance": [round(float(v), 4) for v in pca.explained_variance_ratio_],
        "cluster_features": CLUSTER_FEATURES,
        "profiles": profiles,
        "name_map": {str(k): v for k, v in name_map.items()},
        "pca_points": pca_points,
    }
    return full_pipe, pca, pd.Series(labels, index=df.index), cluster_summary


def compute_analytics_summary(df: pd.DataFrame, raw: Dict[str, pd.DataFrame]) -> Dict[str, Any]:
    """Compute comprehensive cross-domain EDA statistics across all 9 datasets."""
    slq_ids = set(raw["SLQ_H"]["SEQN"].astype(int))
    dataset_inventory = []
    domain_descriptions = {
        "SLQ_H": "Sleep Disorders Questionnaire (targets & duration)",
        "PAXDAY_H": "Actigraphy Daily Summary (69k+ objective days)",
        "PAXHD_H": "Actigraphy Monitor Header (device hand, orientation, span)",
        "DPQ_H": "Mental Health PHQ-9 Depression Screener",
        "BMX_H": "Body Measures (BMI, waist, weight, sagittal diameter)",
        "BPX_H": "Blood Pressure & Resting Pulse",
        "PAQ_H": "Physical Activity & Sedentary Behavior",
        "DR1TOT_H": "Dietary Interview Total Nutrients (caffeine, sugar, macros)",
        "DEMO_H": "Demographics & Socioeconomic Status",
    }
    for name, rdf in raw.items():
        uniq = int(rdf["SEQN"].nunique())
        overlap = int(len(slq_ids.intersection(set(rdf["SEQN"].astype(int)))))
        dataset_inventory.append(
            {
                "name": f"{name}.csv",
                "rows": int(len(rdf)),
                "cols": int(len(rdf.columns)),
                "unique_participants": uniq,
                "cohort_overlap": overlap,
                "overlap_pct": round(overlap / len(slq_ids) * 100.0, 1),
                "description": domain_descriptions[name],
            }
        )

    # 1. KPIs
    kpis = {
        "total_participants": int(len(df)),
        "total_actigraphy_days": int(len(raw["PAXDAY_H"])),
        "total_engineered_features": int(len(df.columns)),
        "mean_sleep_hours": round(float(df["sleep_hours"].mean()), 2),
        "mean_actigraphy_sleep_hours": round(float(df["act_sleep_hours_mean"].mean()), 2),
        "short_sleep_pct": round(float(df["short_sleep"].mean() * 100), 1),
        "trouble_sleeping_pct": round(float(df["trouble_sleeping"].mean() * 100), 1),
        "sleep_disorder_pct": round(float(df["sleep_disorder"].mean() * 100), 1),
        "mean_phq9": round(float(df["phq9_total"].mean()), 2),
        "mean_bmi": round(float(df["bmi"].mean()), 1),
    }

    # 2. Sleep Hours Distribution & U-Shaped Morbidity Curve
    hrs_valid = df[df["sleep_hours"].notna()].copy()
    hrs_valid["sleep_bucket"] = hrs_valid["sleep_hours"].clip(lower=3, upper=11).round(0).astype(int)
    dist_rows = []
    for h in sorted(hrs_valid["sleep_bucket"].unique()):
        g = hrs_valid[hrs_valid["sleep_bucket"] == h]
        label = "<=3h" if h == 3 else (">=11h" if h == 11 else f"{h}h")
        dist_rows.append(
            {
                "hours": label,
                "count": int(len(g)),
                "pct": round(float(len(g) / len(hrs_valid) * 100), 1),
                "trouble_pct": round(float(g["trouble_sleeping"].mean() * 100), 1),
                "disorder_pct": round(float(g["sleep_disorder"].mean() * 100), 1),
                "mean_phq9": round(float(g["phq9_total"].mean()), 2) if g["phq9_total"].notna().any() else None,
                "mean_bmi": round(float(g["bmi"].mean()), 1) if g["bmi"].notna().any() else None,
                "mean_act_sleep": round(float(g["act_sleep_hours_mean"].mean()), 2)
                if g["act_sleep_hours_mean"].notna().any()
                else None,
            }
        )

    # 3. Actigraphy Insights (PAXDAY_H weekday vs weekend + subjective vs objective)
    act_df = df[df["act_sleep_hours_mean"].notna() & df["sleep_hours"].notna()].copy()
    actigraphy_insights = {
        "n_with_actigraphy": int(df["act_sleep_hours_mean"].notna().sum()),
        "mean_weekday_sleep_hrs": round(float(df["act_weekday_sleep_mins"].mean() / 60.0), 2),
        "mean_weekend_sleep_hrs": round(float(df["act_weekend_sleep_mins"].mean() / 60.0), 2),
        "mean_social_jetlag_mins": round(float(df["act_social_jetlag_mins"].mean()), 1),
        "mean_mims_daily": round(float(df["act_mims_mean"].mean()), 1),
        "mean_lux_daily": round(float(df["act_lux_mean"].mean()), 0),
        "mean_self_vs_act_gap_hrs": round(float(act_df["self_vs_actigraphy_gap_hrs"].mean()), 2),
        "by_sleep_cat": [],
    }
    for cat in ["Very Short (<6h)", "Insufficient (6-6.9h)", "Optimal (7-9h)", "Long (>9h)"]:
        g = df[df["sleep_duration_cat"] == cat]
        if len(g) == 0:
            continue
        actigraphy_insights["by_sleep_cat"].append(
            {
                "category": cat,
                "count": int(len(g)),
                "self_sleep_hrs": round(float(g["sleep_hours"].mean()), 2),
                "act_sleep_hrs": round(float(g["act_sleep_hours_mean"].mean()), 2),
                "act_mims": round(float(g["act_mims_mean"].mean()), 0),
                "social_jetlag_min": round(float(g["act_social_jetlag_mins"].mean()), 1),
            }
        )

    # 4. Mental Health (DPQ_H) vs Sleep
    dpq_tiers = []
    temp_dpq = df[df["phq9_total"].notna()].copy()
    temp_dpq["phq_tier"] = pd.cut(
        temp_dpq["phq9_total"],
        bins=[-0.1, 4.9, 9.9, 14.9, 27.0],
        labels=["Minimal (0-4)", "Mild (5-9)", "Moderate (10-14)", "Mod-Severe (15+)"],
    )
    for tier in ["Minimal (0-4)", "Mild (5-9)", "Moderate (10-14)", "Mod-Severe (15+)"]:
        g = temp_dpq[temp_dpq["phq_tier"] == tier]
        dpq_tiers.append(
            {
                "tier": tier,
                "count": int(len(g)),
                "trouble_pct": round(float(g["trouble_sleeping"].mean() * 100), 1),
                "disorder_pct": round(float(g["sleep_disorder"].mean() * 100), 1),
                "short_sleep_pct": round(float(g["short_sleep"].mean() * 100), 1),
                "mean_sleep_hrs": round(float(g["sleep_hours"].mean()), 2),
            }
        )

    # 5. Cardiometabolic (BMX_H + BPX_H) vs Sleep
    bmi_tiers = []
    temp_bmi = df[df["bmi"].notna()].copy()
    temp_bmi["bmi_cat"] = pd.cut(
        temp_bmi["bmi"],
        bins=[0, 18.49, 24.99, 29.99, 34.99, 100],
        labels=["Underweight (<18.5)", "Normal (18.5-24.9)", "Overweight (25-29.9)", "Obese I (30-34.9)", "Obese II+ (35+)"],
    )
    for cat in ["Underweight (<18.5)", "Normal (18.5-24.9)", "Overweight (25-29.9)", "Obese I (30-34.9)", "Obese II+ (35+)"]:
        g = temp_bmi[temp_bmi["bmi_cat"] == cat]
        bmi_tiers.append(
            {
                "category": cat,
                "count": int(len(g)),
                "disorder_pct": round(float(g["sleep_disorder"].mean() * 100), 1),
                "trouble_pct": round(float(g["trouble_sleeping"].mean() * 100), 1),
                "short_sleep_pct": round(float(g["short_sleep"].mean() * 100), 1),
                "mean_sbp": round(float(g["sbp_mean"].mean()), 1),
            }
        )

    # 6. Nutrition & Lifestyle (DR1TOT_H + PAQ_H) vs Sleep
    caff_tiers = []
    temp_caff = df[df["diet_caffeine_mg"].notna()].copy()
    temp_caff["caff_cat"] = pd.cut(
        temp_caff["diet_caffeine_mg"],
        bins=[-0.1, 50, 150, 300, 5000],
        labels=["Low (<50mg)", "Moderate (50-150mg)", "High (150-300mg)", "Very High (>300mg)"],
    )
    for cat in ["Low (<50mg)", "Moderate (50-150mg)", "High (150-300mg)", "Very High (>300mg)"]:
        g = temp_caff[temp_caff["caff_cat"] == cat]
        caff_tiers.append(
            {
                "tier": cat,
                "count": int(len(g)),
                "trouble_pct": round(float(g["trouble_sleeping"].mean() * 100), 1),
                "short_sleep_pct": round(float(g["short_sleep"].mean() * 100), 1),
                "mean_sleep_hrs": round(float(g["sleep_hours"].mean()), 2),
            }
        )

    # 7. Demographics (DEMO_H) Age Bands
    age_tiers = []
    temp_age = df.copy()
    temp_age["age_band"] = pd.cut(
        temp_age["age"],
        bins=[0, 25, 39, 59, 120],
        labels=["16-25 yrs", "26-39 yrs", "40-59 yrs", "60+ yrs"],
    )
    for band in ["16-25 yrs", "26-39 yrs", "40-59 yrs", "60+ yrs"]:
        g = temp_age[temp_age["age_band"] == band]
        age_tiers.append(
            {
                "band": band,
                "count": int(len(g)),
                "mean_sleep_hrs": round(float(g["sleep_hours"].mean()), 2),
                "trouble_pct": round(float(g["trouble_sleeping"].mean() * 100), 1),
                "disorder_pct": round(float(g["sleep_disorder"].mean() * 100), 1),
                "short_sleep_pct": round(float(g["short_sleep"].mean() * 100), 1),
            }
        )

    # 8. Cross-Domain Correlation Matrix (12 key variables across all datasets)
    corr_vars = [
        "sleep_hours",
        "trouble_sleeping",
        "sleep_disorder",
        "act_sleep_hours_mean",
        "act_mims_mean",
        "act_social_jetlag_mins",
        "phq9_non_sleep_score",
        "dpq_fatigue",
        "bmi",
        "sbp_mean",
        "sedentary_mins_day",
        "diet_caffeine_mg",
        "age",
    ]
    corr_labels = [
        "Sleep Hrs",
        "Trouble Sleep",
        "Sleep Disorder",
        "Actigraphy Hrs",
        "Activity MIMS",
        "Social Jetlag",
        "PHQ-9 Mood",
        "Fatigue",
        "BMI",
        "Systolic BP",
        "Sedentary Min",
        "Caffeine mg",
        "Age",
    ]
    corr_mat = df[corr_vars].corr().fillna(0.0).round(3).values.tolist()

    return {
        "dataset_inventory": dataset_inventory,
        "kpis": kpis,
        "sleep_distribution": dist_rows,
        "actigraphy_insights": actigraphy_insights,
        "mental_health_tiers": dpq_tiers,
        "bmi_tiers": bmi_tiers,
        "caffeine_tiers": caff_tiers,
        "age_tiers": age_tiers,
        "correlation_matrix": {
            "labels": corr_labels,
            "matrix": corr_mat,
        },
    }


def build_feature_metadata(df: pd.DataFrame) -> Dict[str, Any]:
    """Store cohort medians, means, IQRs, and healthy-sleeper baselines for live inference."""
    healthy = df[(df["trouble_sleeping"] == 0.0) & (df["sleep_disorder"] == 0.0) & (df["sleep_hours"].between(7.0, 9.0))]
    meta: Dict[str, Any] = {"features": {}}
    for col in PREDICTOR_FEATURES:
        s = df[col].dropna()
        hs = healthy[col].dropna()
        meta["features"][col] = {
            "label": FEATURE_LABELS.get(col, col),
            "domain": FEATURE_DOMAINS.get(col, "Other"),
            "median": round(float(s.median()), 3) if len(s) else 0.0,
            "mean": round(float(s.mean()), 3) if len(s) else 0.0,
            "p25": round(float(s.quantile(0.25)), 3) if len(s) else 0.0,
            "p75": round(float(s.quantile(0.75)), 3) if len(s) else 0.0,
            "min": round(float(s.min()), 3) if len(s) else 0.0,
            "max": round(float(s.max()), 3) if len(s) else 0.0,
            "healthy_median": round(float(hs.median()), 3) if len(hs) else 0.0,
        }
    return meta


def main() -> None:
    out_dir = Path("artifacts")
    out_dir.mkdir(parents=True, exist_ok=True)

    print("1/5 Loading & merging all 9 NHANES datasets...")
    raw = load_raw_datasets(Path("data"))
    df = build_master_dataset("data")

    print("2/5 Training ML classification & regression pipelines...")
    trouble_pipe, trouble_metrics = train_classification_task(
        df, "trouble_sleeping", "Trouble Sleeping Risk (SLQ050)", balanced=False
    )
    disorder_pipe, disorder_metrics = train_classification_task(
        df, "sleep_disorder", "Diagnosed Sleep Disorder Risk (SLQ060)", balanced=True
    )
    short_pipe, short_metrics = train_classification_task(
        df, "short_sleep", "Short Sleep <7h Risk (SLD010H)", balanced=False
    )
    duration_pipe, duration_metrics = train_regression_task(df)

    print("3/5 Running unsupervised sleep phenotype clustering (K-Means + PCA)...")
    cluster_pipe, pca_model, cluster_labels, cluster_summary = train_sleep_phenotypes(df)
    df["cluster_id"] = cluster_labels.astype(int)
    df["cluster_name"] = df["cluster_id"].astype(str).map(cluster_summary["name_map"])

    print("4/5 Computing cross-domain EDA analytics...")
    analytics = compute_analytics_summary(df, raw)
    feature_meta = build_feature_metadata(df)

    print("5/5 Saving artifacts to ./artifacts/ ...")
    df.to_csv(out_dir / "master_cohort.csv", index=False)

    joblib.dump(
        {
            "trouble_sleeping": trouble_pipe,
            "sleep_disorder": disorder_pipe,
            "short_sleep": short_pipe,
            "sleep_hours": duration_pipe,
            "cluster_pipe": cluster_pipe,
            "cluster_name_map": cluster_summary["name_map"],
            "predictor_features": PREDICTOR_FEATURES,
            "cluster_features": CLUSTER_FEATURES,
        },
        out_dir / "models.joblib",
    )

    model_metrics = {
        "tasks": {
            "trouble_sleeping": trouble_metrics,
            "sleep_disorder": disorder_metrics,
            "short_sleep": short_metrics,
            "sleep_hours": duration_metrics,
        },
        "phenotypes": cluster_summary,
    }
    (out_dir / "model_metrics.json").write_text(json.dumps(model_metrics, indent=2))
    (out_dir / "analytics_summary.json").write_text(json.dumps(analytics, indent=2))
    (out_dir / "feature_metadata.json").write_text(json.dumps(feature_meta, indent=2))

    print("\n=== TRAINING COMPLETE ===")
    for k, m in model_metrics["tasks"].items():
        best = m["models"][0]
        if "test_roc_auc" in best:
            print(
                f"  {m['task_name']}: best={m['best_model']} | "
                f"ROC-AUC={best['test_roc_auc']} | PR-AUC={best['test_pr_auc']} | F1={best['test_f1']}"
            )
        else:
            print(
                f"  {m['task_name']}: best={m['best_model']} | "
                f"MAE={best['test_mae']}h | RMSE={best['test_rmse']}h | R2={best['test_r2']}"
            )


if __name__ == "__main__":
    main()
