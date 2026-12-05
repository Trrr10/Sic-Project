# SomniQ — Multi-Modal NHANES Sleep Analysis & ML System

An end-to-end sleep data analysis, machine learning, and clinical risk prediction web application built on all 9 NHANES 2013–2014 datasets (`6,464` core sleep participants, `69,018` objective actigraphy day-records, and `89` engineered cross-domain features).

## Integrated Datasets (`./data/`)
1. `SLQ_H.csv` — Sleep Disorders Questionnaire (`SLD010H`, `SLQ050`, `SLQ060`)
2. `PAXDAY_H.csv` — Objective Actigraphy Daily Summary (sleep/wake wear, MIMS activity, Lux light, weekend vs. weekday social jetlag)
3. `PAXHD_H.csv` — Actigraphy Monitor Header (device hand, orientation, wear span)
4. `DPQ_H.csv` — Mental Health PHQ-9 Depression Screener (non-sleep mood, anhedonia, fatigue)
5. `BMX_H.csv` — Body Measures (BMI, waist circumference, waist-to-height ratio, sagittal abdominal diameter)
6. `BPX_H.csv` — Blood Pressure & Resting Pulse (mean SBP/DBP, pulse pressure, hypertension flag)
7. `PAQ_H.csv` — Physical Activity & Sedentary Behavior (MVPA minutes/week, sedentary minutes, TV/PC screen hours)
8. `DR1TOT_H.csv` — Dietary Intake & Nutrients (calories, macros, sugar, caffeine, alcohol, magnesium, vitamin D)
9. `DEMO_H.csv` — Demographics & Socioeconomic Status (age, sex, education, marital status, income-to-poverty ratio)

## Project Structure
- `src/pipeline.py` — Cleans SAS zero artifacts (`~5.3976e-79`), handles NHANES Refused/Don't Know codes, aggregates actigraphy by participant & weekday/weekend, and merges all 9 datasets on `SEQN`.
- `src/train_models.py` — Trains and benchmarks 4 model families (Logistic/Ridge, Random Forest, HistGradientBoosting, XGBoost) across 4 ML tasks + K-Means/PCA sleep phenotyping, and precomputes EDA analytics in `artifacts/`.
- `app.py` — FastAPI backend serving the dashboard, analytics APIs, live individual risk predictor, cohort explorer, and batch CSV scoring.
- `static/` — Interactive frontend (`index.html`, `styles.css`, `app.js`) with zero external CDN dependencies.

## Quick Start

1. **(Optional) Re-run data pipeline & ML training:**
   ```powershell
   python src/train_models.py
   ```
2. **Start the web application:**
   ```powershell
   uvicorn app:app --host 127.0.0.1 --port 8000
   ```
3. Open **http://127.0.0.1:8000** in your browser.
