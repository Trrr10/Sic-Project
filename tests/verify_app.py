"""End-to-end verification tests for SomniQ Sleep Analysis & ML Platform."""

import io
import sys
import uuid
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import pandas as pd
from fastapi import Response
import app


def main() -> None:
    print("1. Loading artifacts & initializing SQLite auth DB...", flush=True)
    app.load_artifacts()

    print("2. Verifying Home & Auth UI assets...", flush=True)
    html_resp = app.serve_home()
    assert html_resp.status_code == 200 and b"authModal" in html_resp.body and b"tab-home" in html_resp.body
    assert (app.STATIC_DIR / "styles.css").exists()
    assert (app.STATIC_DIR / "app.js").exists()

    print("3. Verifying Sign Up, Login, Demo Auth & Session History...", flush=True)
    demo_resp = Response()
    demo_out = app.auth_demo(demo_resp)
    assert demo_out["user"]["email"] == "demo@somniq.ai"
    demo_cookie = demo_resp.headers["set-cookie"].split("somniq_session=")[1].split(";")[0]
    me = app.auth_me(somniq_session=demo_cookie)
    assert me["authenticated"] is True and me["user"]["email"] == "demo@somniq.ai"
    demo_hist = app.get_history(somniq_session=demo_cookie)
    assert len(demo_hist["items"]) >= 2

    uniq_email = f"test_{uuid.uuid4().hex[:8]}@example.com"
    su_resp = Response()
    su_out = app.auth_signup(app.SignupRequest(full_name="Test User", email=uniq_email, password="secret123"), su_resp)
    assert su_out["user"]["email"] == uniq_email
    su_cookie = su_resp.headers["set-cookie"].split("somniq_session=")[1].split(";")[0]

    li_resp = Response()
    li_out = app.auth_login(app.LoginRequest(email=uniq_email, password="secret123"), li_resp)
    assert li_out["user"]["email"] == uniq_email

    print("4. Verifying flexible numeric input handling & ML counterfactuals...", flush=True)
    # Test previously "not allowed" values: odd steps (45), low/high edge numbers (15, 1550), blank strings ("")
    flex_pred = app.predict_individual(
        app.PredictRequest(
            label="Edge Input Check",
            save_to_history=True,
            features={
                "age": "15",
                "bmi": "37.4",
                "weight_kg": "108.5",
                "height_cm": "170.3",
                "waist_cm": "",
                "paq_moderate_mins_wk": "45",
                "diet_caffeine_mg": "1550",
                "dpq_fatigue": "3",
                "phq9_non_sleep_score": "11",
                "sbp_mean": "146",
            },
        ),
        somniq_session=su_cookie,
    )
    assert flex_pred["saved_assessment_id"] is not None
    assert len(flex_pred["drivers"]) > 0
    assert "delta_trouble_pct" in flex_pred["drivers"][0]
    assert any("ML Counterfactual" in r for r in flex_pred["recommendations"])
    print("   Flex prediction:", flex_pred["predictions"], flush=True)
    print("   Top ML counterfactual rec:", flex_pred["recommendations"][0], flush=True)

    user_hist = app.get_history(somniq_session=su_cookie)
    assert len(user_hist["items"]) == 1 and user_hist["items"][0]["label"] == "Edge Input Check"
    app.remove_history(user_hist["items"][0]["id"], somniq_session=su_cookie)
    assert len(app.get_history(somniq_session=su_cookie)["items"]) == 0

    print("5. Verifying overview, models, cohort, and batch scoring...", flush=True)
    ov = app.get_overview()
    assert len(ov["dataset_inventory"]) == 9
    mods = app.get_models()
    assert len(mods["tasks"]) == 4 and len(mods["phenotypes"]["profiles"]) == 4
    coh = app.get_cohort(search=None, cluster_id=None, trouble=None, disorder=None, sleep_cat=None, page=1, limit=15)
    assert coh["total"] == 6464

    df_in = pd.read_csv(io.BytesIO(b"age,bmi,dpq_fatigue,sbp_mean\n25,22.0,0,115\n60,36.0,3,148\n"))
    pred_cols = app.state.models["predictor_features"]
    X = pd.DataFrame(index=df_in.index)
    for col in pred_cols:
        X[col] = pd.to_numeric(df_in[col], errors="coerce") if col in df_in.columns else np.nan
    df_in["pred_trouble_sleeping_pct"] = (app.state.models["trouble_sleeping"].predict_proba(X)[:, 1] * 100).round(1)
    assert df_in.loc[1, "pred_trouble_sleeping_pct"] > df_in.loc[0, "pred_trouble_sleeping_pct"]

    print("ALL FULL-STACK AUTH, ML & INPUT VERIFICATION CHECKS PASSED!", flush=True)


if __name__ == "__main__":
    main()
