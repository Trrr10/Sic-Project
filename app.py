"""
SomniQ — NHANES Multi-Modal Sleep Analysis & ML System (FastAPI Backend).

Features:
  - User Authentication (Sign Up, Sign In, Demo Account, Sign Out) + SQLite Persistence
  - Saved Personal Sleep Assessment History
  - Cross-domain EDA & 9-dataset analytics (/api/overview)
  - ML model benchmarks, ROC/PR curves, & K-Means/PCA phenotypes (/api/models)
  - Live individual sleep risk predictor with True ML Perturbation & Counterfactual Explanations (/api/predict)
  - Filterable cohort explorer (/api/cohort, /api/participant/{seqn})
  - Batch CSV prediction endpoint (/api/predict-batch)
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from fastapi import Cookie, FastAPI, File, HTTPException, Query, Response, UploadFile
from fastapi.responses import HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.auth_db import (
    authenticate_user,
    create_session,
    create_user,
    delete_assessment,
    delete_session,
    get_user_by_session,
    init_db,
    list_assessments,
    save_assessment,
)

BASE_DIR = Path(__file__).resolve().parent
ARTIFACTS_DIR = BASE_DIR / "artifacts"
STATIC_DIR = BASE_DIR / "static"
SESSION_COOKIE = "somniq_session"

app = FastAPI(
    title="SomniQ — NHANES Multi-Modal Sleep Analysis & ML System",
    version="2.0.0",
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


class State:
    models: Dict[str, Any] = {}
    metrics: Dict[str, Any] = {}
    analytics: Dict[str, Any] = {}
    feature_meta: Dict[str, Any] = {}
    cohort: pd.DataFrame = pd.DataFrame()


state = State()


@app.on_event("startup")
def load_artifacts() -> None:
    init_db()
    if not (ARTIFACTS_DIR / "models.joblib").exists():
        raise RuntimeError("Missing artifacts/models.joblib. Run `python src/train_models.py` first.")
    state.models = joblib.load(ARTIFACTS_DIR / "models.joblib")
    # Force single-threaded inference for fast low-latency API predictions on Windows
    for key in ("trouble_sleeping", "sleep_disorder", "short_sleep", "sleep_hours"):
        pipe = state.models.get(key)
        if pipe is not None and hasattr(pipe, "named_steps") and "model" in pipe.named_steps:
            est = pipe.named_steps["model"]
            if hasattr(est, "n_jobs"):
                est.n_jobs = 1
    state.metrics = json.loads((ARTIFACTS_DIR / "model_metrics.json").read_text())
    state.analytics = json.loads((ARTIFACTS_DIR / "analytics_summary.json").read_text())
    state.feature_meta = json.loads((ARTIFACTS_DIR / "feature_metadata.json").read_text())
    state.cohort = pd.read_csv(ARTIFACTS_DIR / "master_cohort.csv")


class SignupRequest(BaseModel):
    full_name: str
    email: str
    password: str


class LoginRequest(BaseModel):
    email: str
    password: str


class PredictRequest(BaseModel):
    features: Dict[str, Any]
    label: Optional[str] = "Live Sleep Assessment"
    save_to_history: bool = True


def _parse_float(val: Any) -> Optional[float]:
    """Flexibly parse user numeric inputs; return None for blank/invalid without rejecting."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, (int, float)):
        return None if np.isnan(val) or np.isinf(val) else float(val)
    s = str(val).strip()
    if not s:
        return None
    try:
        num = float(s)
        return None if np.isnan(num) or np.isinf(num) else num
    except ValueError:
        return None


def _enrich_derived_features(raw_inputs: Dict[str, Any], medians: Dict[str, float]) -> Tuple[Dict[str, float], Dict[str, float]]:
    """Parse user inputs, fill missing with medians, and recompute consistent clinical/dietary ratios."""
    parsed: Dict[str, float] = {}
    for k, v in raw_inputs.items():
        num = _parse_float(v)
        if num is not None:
            parsed[k] = num

    filled: Dict[str, float] = {}
    for col in state.models["predictor_features"]:
        filled[col] = parsed[col] if col in parsed else float(medians[col])

    # Recompute derived features when constituent base inputs are provided
    if "weight_kg" in parsed and "height_cm" in parsed and filled["height_cm"] > 0 and "bmi" not in parsed:
        h_m = filled["height_cm"] / 100.0
        filled["bmi"] = filled["weight_kg"] / (h_m * h_m)
    if ("waist_cm" in parsed or "height_cm" in parsed) and filled["height_cm"] > 0:
        filled["waist_to_height"] = filled["waist_cm"] / filled["height_cm"]
    if "sbp_mean" in parsed or "dbp_mean" in parsed:
        filled["pulse_pressure"] = max(5.0, filled["sbp_mean"] - filled["dbp_mean"])
        filled["hypertension_flag"] = 1.0 if (filled["sbp_mean"] >= 130.0 or filled["dbp_mean"] >= 80.0) else 0.0
    if "paq_vigorous_mins_wk" in parsed or "paq_moderate_mins_wk" in parsed:
        filled["paq_total_mvpa_mins_wk"] = filled["paq_vigorous_mins_wk"] + filled["paq_moderate_mins_wk"]
    if "tv_hours_day" in parsed or "pc_hours_day" in parsed:
        filled["total_screen_hours_day"] = filled["tv_hours_day"] + filled["pc_hours_day"]
    if ("diet_caffeine_mg" in parsed or "diet_calories_kcal" in parsed) and filled["diet_calories_kcal"] > 0:
        filled["diet_caffeine_per_1000kcal"] = (filled["diet_caffeine_mg"] / filled["diet_calories_kcal"]) * 1000.0
    if ("diet_sugar_g" in parsed or "diet_calories_kcal" in parsed) and filled["diet_calories_kcal"] > 0:
        filled["diet_sugar_pct_kcal"] = (filled["diet_sugar_g"] * 4.0 / filled["diet_calories_kcal"]) * 100.0

    return filled, parsed


def _risk_tier(prob: float, thresholds=(0.22, 0.45)) -> str:
    if prob < thresholds[0]:
        return "Low"
    if prob < thresholds[1]:
        return "Moderate"
    return "Elevated"


NON_MODIFIABLE = {"age", "female", "height_cm", "education_level", "household_size"}


def _compute_ml_counterfactuals(
    filled: Dict[str, float],
    base_trouble: float,
    base_disorder: float,
    base_short: float,
    base_hours: float,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """
    True ML-driven feature attribution & counterfactual simulation.
    Measures how much each feature actually shifts the trained XGBoost / Random Forest outputs
    when moved from the healthy-sleeper baseline to the user's input.
    """
    meta = state.feature_meta["features"]
    pred_cols = state.models["predictor_features"]

    # Build one perturbation row per feature that differs meaningfully from healthy_median
    perturbed_rows: List[Dict[str, float]] = []
    perturbed_feats: List[str] = []

    for feat in pred_cols:
        fmeta = meta.get(feat)
        if not fmeta:
            continue
        baseline = float(fmeta["healthy_median"])
        val = float(filled[feat])
        iqr = max(float(fmeta["p75"] - fmeta["p25"]), 1e-3)
        if abs(val - baseline) / iqr < 0.05:
            continue
        cf_row = dict(filled)
        cf_row[feat] = baseline
        # Keep tightly coupled anthropometric ratios consistent in counterfactuals
        if feat == "bmi" and "weight_kg" in cf_row and cf_row["height_cm"] > 0:
            cf_row["weight_kg"] = baseline * ((cf_row["height_cm"] / 100.0) ** 2)
        elif feat == "waist_cm" and cf_row["height_cm"] > 0:
            cf_row["waist_to_height"] = baseline / cf_row["height_cm"]
        elif feat in ("sbp_mean", "dbp_mean"):
            cf_row["hypertension_flag"] = 1.0 if (cf_row["sbp_mean"] >= 130.0 or cf_row["dbp_mean"] >= 80.0) else 0.0
            cf_row["pulse_pressure"] = max(5.0, cf_row["sbp_mean"] - cf_row["dbp_mean"])
        perturbed_rows.append(cf_row)
        perturbed_feats.append(feat)

    if not perturbed_rows:
        return [], [
            "ML Sensitivity Check: Your profile aligns closely with the NHANES optimal-sleeper cohort across all evaluated biomarkers."
        ]

    X_cf = pd.DataFrame(perturbed_rows)[pred_cols]
    cf_trouble = state.models["trouble_sleeping"].predict_proba(X_cf)[:, 1]
    cf_disorder = state.models["sleep_disorder"].predict_proba(X_cf)[:, 1]
    cf_short = state.models["short_sleep"].predict_proba(X_cf)[:, 1]
    cf_hours = np.clip(state.models["sleep_hours"].predict(X_cf), 2.0, 12.0)

    drivers: List[Dict[str, Any]] = []
    cf_recs: List[Tuple[float, str]] = []

    for idx, feat in enumerate(perturbed_feats):
        fmeta = meta[feat]
        d_trouble = (base_trouble - float(cf_trouble[idx])) * 100.0
        d_disorder = (base_disorder - float(cf_disorder[idx])) * 100.0
        d_short = (base_short - float(cf_short[idx])) * 100.0
        d_hours = base_hours - float(cf_hours[idx])

        magnitude = abs(d_trouble) + abs(d_disorder) + 0.5 * abs(d_short) + 4.0 * abs(d_hours)
        if magnitude < 0.25:
            continue

        drivers.append(
            {
                "feature": feat,
                "label": fmeta["label"],
                "domain": fmeta["domain"],
                "user_value": round(float(filled[feat]), 2),
                "healthy_median": round(float(fmeta["healthy_median"]), 2),
                "direction": "higher" if filled[feat] > fmeta["healthy_median"] else "lower",
                "delta_trouble_pct": round(d_trouble, 1),
                "delta_disorder_pct": round(d_disorder, 1),
                "delta_sleep_hrs": round(d_hours, 2),
                "impact_score": round(float(magnitude), 3),
            }
        )

        # Modifiable counterfactual improvements: where shifting to healthy_median lowers predicted risk
        risk_reduction = max(0.0, d_trouble) + max(0.0, d_disorder) + 0.5 * max(0.0, d_short)
        if feat not in NON_MODIFIABLE and risk_reduction >= 1.0:
            parts = []
            if d_trouble >= 0.8:
                parts.append(f"-{d_trouble:.1f}% Trouble Sleeping risk")
            if d_disorder >= 0.8:
                parts.append(f"-{d_disorder:.1f}% Sleep Disorder risk")
            if d_short >= 1.0:
                parts.append(f"-{d_short:.1f}% Short Sleep risk")
            if d_hours <= -0.05:
                parts.append(f"+{abs(d_hours):.2f}h expected sleep")
            if parts:
                rec = (
                    f"ML Counterfactual ({fmeta['domain']}): Adjusting {fmeta['label']} from "
                    f"{filled[feat]:.1f} toward healthy cohort baseline ({fmeta['healthy_median']:.1f}) "
                    f"reduces model-predicted risk by {', '.join(parts)}."
                )
                cf_recs.append((risk_reduction, rec))

    drivers.sort(key=lambda d: d["impact_score"], reverse=True)
    cf_recs.sort(key=lambda x: x[0], reverse=True)

    recommendations = [txt for _, txt in cf_recs[:5]]
    if not recommendations:
        recommendations.append(
            "ML Sensitivity Check: No single modifiable factor shows >=1% excess predicted risk relative to the healthy NHANES baseline."
        )

    return drivers[:10], recommendations


# ---------- PUBLIC & AUTH ROUTES ----------

@app.get("/", response_class=HTMLResponse)
def serve_home() -> HTMLResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        return HTMLResponse("<h1>UI not found. Ensure static/index.html exists.</h1>", status_code=404)
    return HTMLResponse(index_path.read_text(encoding="utf-8"))


@app.get("/favicon.ico")
def serve_favicon() -> Response:
    svg = (
        "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'>"
        "<rect width='32' height='32' rx='8' fill='#6366f1'/>"
        "<text x='16' y='21' text-anchor='middle' font-family='sans-serif' font-size='14' font-weight='bold' fill='white'>SQ</text>"
        "</svg>"
    )
    return Response(content=svg, media_type="image/svg+xml")


@app.get("/api/auth/me")
def auth_me(somniq_session: Optional[str] = Cookie(default=None)) -> Dict[str, Any]:
    user = get_user_by_session(somniq_session)
    return {"authenticated": user is not None, "user": user}


@app.post("/api/auth/signup")
def auth_signup(payload: SignupRequest, response: Response) -> Dict[str, Any]:
    try:
        user = create_user(payload.full_name, payload.email, payload.password)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    token = create_session(user["id"])
    response.set_cookie(key=SESSION_COOKIE, value=token, httponly=True, samesite="lax", max_age=7 * 86400)
    return {"user": user}


@app.post("/api/auth/login")
def auth_login(payload: LoginRequest, response: Response) -> Dict[str, Any]:
    user = authenticate_user(payload.email, payload.password)
    if user is None:
        raise HTTPException(status_code=401, detail="Invalid email or password.")
    token = create_session(user["id"])
    response.set_cookie(key=SESSION_COOKIE, value=token, httponly=True, samesite="lax", max_age=7 * 86400)
    return {"user": user}


@app.post("/api/auth/demo")
def auth_demo(response: Response) -> Dict[str, Any]:
    user = authenticate_user("demo@somniq.ai", "SomniQ2026!")
    if user is None:
        raise HTTPException(status_code=500, detail="Demo account unavailable.")
    token = create_session(user["id"])
    response.set_cookie(key=SESSION_COOKIE, value=token, httponly=True, samesite="lax", max_age=7 * 86400)
    return {"user": user}


@app.post("/api/auth/logout")
def auth_logout(response: Response, somniq_session: Optional[str] = Cookie(default=None)) -> Dict[str, Any]:
    delete_session(somniq_session)
    response.delete_cookie(SESSION_COOKIE)
    return {"ok": True}


@app.get("/api/history")
def get_history(somniq_session: Optional[str] = Cookie(default=None)) -> Dict[str, Any]:
    user = get_user_by_session(somniq_session)
    if user is None:
        raise HTTPException(status_code=401, detail="Please sign in to view saved assessments.")
    return {"items": list_assessments(user["id"])}


@app.delete("/api/history/{assessment_id}")
def remove_history(assessment_id: int, somniq_session: Optional[str] = Cookie(default=None)) -> Dict[str, Any]:
    user = get_user_by_session(somniq_session)
    if user is None:
        raise HTTPException(status_code=401, detail="Authentication required.")
    deleted = delete_assessment(user["id"], assessment_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Assessment not found.")
    return {"ok": True}


# ---------- ANALYTICS & ML ROUTES ----------

@app.get("/api/overview")
def get_overview() -> Dict[str, Any]:
    return state.analytics


@app.get("/api/models")
def get_models() -> Dict[str, Any]:
    return state.metrics


@app.get("/api/feature-metadata")
def get_feature_metadata() -> Dict[str, Any]:
    return state.feature_meta


@app.get("/api/cohort")
def get_cohort(
    search: Optional[str] = Query(default=None),
    cluster_id: Optional[int] = Query(default=None),
    trouble: Optional[int] = Query(default=None),
    disorder: Optional[int] = Query(default=None),
    sleep_cat: Optional[str] = Query(default=None),
    page: int = Query(default=1, ge=1),
    limit: int = Query(default=20, ge=5, le=100),
) -> Dict[str, Any]:
    df = state.cohort
    if search:
        q = search.strip()
        df = df[df["SEQN"].astype(str).str.contains(q, na=False)]
    if cluster_id is not None:
        df = df[df["cluster_id"] == cluster_id]
    if trouble is not None:
        df = df[df["trouble_sleeping"] == float(trouble)]
    if disorder is not None:
        df = df[df["sleep_disorder"] == float(disorder)]
    if sleep_cat:
        df = df[df["sleep_duration_cat"] == sleep_cat]

    total = int(len(df))
    start = (page - 1) * limit
    end = start + limit
    cols = [
        "SEQN",
        "age",
        "female",
        "sleep_hours",
        "act_sleep_hours_mean",
        "trouble_sleeping",
        "sleep_disorder",
        "phq9_total",
        "bmi",
        "sbp_mean",
        "diet_caffeine_mg",
        "paq_total_mvpa_mins_wk",
        "sleep_health_index",
        "cluster_id",
        "cluster_name",
    ]
    slice_df = df.iloc[start:end][cols].copy()
    records = json.loads(slice_df.to_json(orient="records"))

    summary = {
        "filtered_count": total,
        "mean_sleep_hours": round(float(df["sleep_hours"].mean()), 2) if total and df["sleep_hours"].notna().any() else None,
        "trouble_pct": round(float(df["trouble_sleeping"].mean() * 100), 1) if total and df["trouble_sleeping"].notna().any() else None,
        "disorder_pct": round(float(df["sleep_disorder"].mean() * 100), 1) if total and df["sleep_disorder"].notna().any() else None,
        "mean_bmi": round(float(df["bmi"].mean()), 1) if total and df["bmi"].notna().any() else None,
        "mean_phq9": round(float(df["phq9_total"].mean()), 2) if total and df["phq9_total"].notna().any() else None,
    }
    return {
        "total": total,
        "page": page,
        "limit": limit,
        "total_pages": max(1, (total + limit - 1) // limit),
        "summary": summary,
        "records": records,
    }


@app.get("/api/participant/{seqn}")
def get_participant(seqn: int) -> Dict[str, Any]:
    row = state.cohort[state.cohort["SEQN"] == seqn]
    if row.empty:
        raise HTTPException(status_code=404, detail=f"Participant SEQN {seqn} not found")
    rec = json.loads(row.iloc[0].to_json())
    return {"participant": rec}


@app.post("/api/predict")
def predict_individual(
    payload: PredictRequest,
    somniq_session: Optional[str] = Cookie(default=None),
) -> Dict[str, Any]:
    medians = {k: v["median"] for k, v in state.feature_meta["features"].items()}
    filled, parsed = _enrich_derived_features(payload.features, medians)

    X_row = pd.DataFrame([filled])[state.models["predictor_features"]]

    trouble_prob = float(state.models["trouble_sleeping"].predict_proba(X_row)[0, 1])
    disorder_prob = float(state.models["sleep_disorder"].predict_proba(X_row)[0, 1])
    short_prob = float(state.models["short_sleep"].predict_proba(X_row)[0, 1])
    pred_hours = float(np.clip(state.models["sleep_hours"].predict(X_row)[0], 2.0, 12.0))

    cl_feats = state.models["cluster_features"]
    cl_row = {c: filled.get(c, pred_hours if c == "sleep_hours" else medians.get(c, 0.0)) for c in cl_feats}
    cl_row["sleep_hours"] = float(parsed.get("sleep_hours") or pred_hours)
    X_cl = pd.DataFrame([cl_row])[cl_feats]
    cid = int(state.models["cluster_pipe"].predict(X_cl)[0])
    cname = state.models["cluster_name_map"][str(cid)]

    drivers, recs = _compute_ml_counterfactuals(filled, trouble_prob, disorder_prob, short_prob, pred_hours)

    predictions = {
        "trouble_sleeping_prob": round(trouble_prob * 100.0, 1),
        "trouble_sleeping_tier": _risk_tier(trouble_prob, (0.22, 0.45)),
        "sleep_disorder_prob": round(disorder_prob * 100.0, 1),
        "sleep_disorder_tier": _risk_tier(disorder_prob, (0.35, 0.60)),
        "short_sleep_prob": round(short_prob * 100.0, 1),
        "short_sleep_tier": _risk_tier(short_prob, (0.30, 0.55)),
        "predicted_sleep_hours": round(pred_hours, 2),
        "cluster_id": cid,
        "cluster_name": cname,
    }

    saved_id = None
    user = get_user_by_session(somniq_session)
    if user is not None and payload.save_to_history:
        saved_id = save_assessment(user["id"], payload.label or "Live Sleep Assessment", parsed, predictions, drivers[:6])

    return {
        "predictions": predictions,
        "drivers": drivers,
        "recommendations": recs,
        "filled_features": {k: round(v, 3) for k, v in filled.items()},
        "saved_assessment_id": saved_id,
    }


@app.post("/api/predict-batch")
async def predict_batch(file: UploadFile = File(...)) -> StreamingResponse:
    content = await file.read()
    try:
        df_in = pd.read_csv(io.BytesIO(content))
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid CSV file: {exc}") from exc

    if df_in.empty:
        raise HTTPException(status_code=400, detail="Uploaded CSV is empty")

    pred_cols = state.models["predictor_features"]
    X = pd.DataFrame(index=df_in.index)
    for col in pred_cols:
        if col in df_in.columns:
            X[col] = pd.to_numeric(df_in[col], errors="coerce")
        else:
            X[col] = np.nan

    out = df_in.copy()
    out["pred_trouble_sleeping_pct"] = (state.models["trouble_sleeping"].predict_proba(X)[:, 1] * 100).round(1)
    out["pred_sleep_disorder_pct"] = (state.models["sleep_disorder"].predict_proba(X)[:, 1] * 100).round(1)
    out["pred_short_sleep_pct"] = (state.models["short_sleep"].predict_proba(X)[:, 1] * 100).round(1)
    out["pred_sleep_hours"] = np.clip(state.models["sleep_hours"].predict(X), 2.0, 12.0).round(2)

    buf = io.StringIO()
    out.to_csv(buf, index=False)
    buf.seek(0)
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": "attachment; filename=sleep_predictions.csv"},
    )
