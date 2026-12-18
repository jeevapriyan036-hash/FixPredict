# FixPredict AI

**Explainable Maintenance Escalation Early-Warning System for Apartment Communities**

FixPredict AI is a decision-support web application built with **Flask**, **SQLite**, **Bootstrap 5 / Chart.js**, and **scikit-learn (`LogisticRegression`)**. It estimates the probability that an open apartment maintenance complaint will escalate into a critical incident if left unresolved, explains *why* using exact linear feature contributions, and enforces an independent rule-based **Safety Layer** for immediate human review.

> **IMPORTANT DISCLAIMER:**
> - **Decision-Support Only:** FixPredict AI is a decision-support tool, never a replacement for human emergency judgment. A prediction is not a guarantee that an incident will or will not occur.
> - **SYNTHETIC Baseline Data:** The bundled `dataset/maintenance_complaints.csv` is **100% SYNTHETIC**. **Metrics on synthetic data do not establish real-world accuracy.** Use the built-in retraining workflow once real admin-reviewed complaint outcomes are collected.

---

## 1. Quick Start (Install -> Generate Dataset -> Train -> Seed -> Run)

### Prerequisites
- Python 3.10+

### Setup & One-Command Run Sequence (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
Copy-Item .env.example .env
# Edit .env and set a strong SECRET_KEY

# Run pipeline: generate synthetic dataset -> train & calibrate model -> seed SQLite -> start app
python ml/generate_dataset.py; if ($?) { python ml/train_model.py }; if ($?) { python database/seed.py }; if ($?) { python app.py }
```

On Linux / macOS:
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && cp .env.example .env
python ml/generate_dataset.py && python ml/train_model.py && python database/seed.py && python app.py
```

Open `http://127.0.0.1:5000` in your browser.

### Demo Credentials (Change Before Production!)
| Role | Email | Password | Notes |
| --- | --- | --- | --- |
| **Admin (Facility Lead)** | `admin@fixpredict.com` | `Admin@123` | Seeded only; public admin registration is disabled |
| **Admin (Ops Manager)** | `ops@fixpredict.com` | `Admin@123` | Seeded only |
| **Resident (1..12)** | `resident1@fixpredict.com` | `Resident@123` | Public `/register` creates resident accounts only |

---

## 2. Architecture Overview

```
+-------------------------------------------------------------------+
|                        Frontend (Bootstrap 5 + Chart.js)          |
|  Resident Portal (/resident/*)   |   Admin Workbench (/admin/*)   |
|  - Submit, Timeline, Comments    |   - Smart Priority Queue       |
|  - Friendly Risk Band + %        |   - What-If & 0-72h Forecast   |
|  - Reopen Resolved Complaints    |   - Analytics, Heatmap, Monitor|
+----------------------------------+--------------------------------+
                                   | CSRF / Session / RBAC / Limiter
+----------------------------------v--------------------------------+
|                     Flask Application (app.py)                    |
|  routes/ (auth, resident, admin, api)                             |
|  services/ (features.py, scoring.py, priority.py, scheduler.py)   |
+------------------+-------------------------------+----------------+
                   |                               |
+------------------v---------------+   +-----------v----------------+
|    ML & Safety Layer (/ml)       |   |   SQLite (database/)       |
|  1. safety_rules.py (runs FIRST) |   |  - schema.sql (FKs, CHECK) |
|  2. preprocessing.py             |   |  - Parameterized queries   |
|  3. LogisticRegression +         |   |  - Predictions history,    |
|     CalibratedClassifierCV       |   |    reviews, overrides,     |
|  4. explain.py (coef * x_trans)  |   |    audit_log, settings     |
+----------------------------------+   +----------------------------+
```

---

## 3. Target Definition (No Data Leakage)

**Class 0:** Normal Complaint  
**Class 1:** Critical Escalation Risk — recorded **after the fact** if the complaint's historical outcome satisfied ANY of:
1. Escalated to emergency/critical handling by staff, OR
2. Breached its category SLA by more than 100%, OR
3. Was reopened after being marked resolved, OR
4. Caused documented secondary damage or incident.

**Anti-Leakage Guarantees:**
- The label is strictly a post-hoc outcome, never computed as a formula of prediction-time input features.
- `pending_hours` is **not** stored statically in `complaints`; it is computed dynamically from `reported_date`.
- `avg_past_resolution_hours` uses only **other** historical resolved complaints in the same category (`complaint_id != self`), never the complaint's own resolution duration.
- `ml/preprocessing.py` enforces `assert_no_leakage()` to reject outcome columns and resident/flat identifiers.

---

## 4. Model Features (Unified `sklearn` Pipeline)

All 11 features are transformed inside a single `ColumnTransformer` before `LogisticRegression(class_weight="balanced")`:

| # | Feature | Type | Source | Preprocessing |
| --- | --- | --- | --- | --- |
| 1 | `pending_hours` | Numeric | Computed from `reported_date` | Median impute -> `log1p` -> `StandardScaler` |
| 2 | `previous_similar_count` | Numeric | Computed from DB (same category + block, 90d) | Median impute -> `StandardScaler` |
| 3 | `residents_affected` | Numeric | Resident input | Median impute -> `StandardScaler` |
| 4 | `avg_past_resolution_hours` | Numeric | Computed from DB (other same-category resolved, 180d) | Median impute -> `log1p` -> `StandardScaler` |
| 5 | `sla_elapsed_ratio` | Numeric | Computed (`pending_hours / category_SLA_hours`) | Median impute -> `StandardScaler` |
| 6 | `open_complaints_in_block` | Numeric | Computed from DB (current active block workload) | Median impute -> `StandardScaler` |
| 7 | `maintenance_available` | Binary | Computed from `technicians` availability & specialization | Mode impute (0/1) |
| 8 | `is_recurrence` | Binary | Computed from DB (same flat + category within 60d or reopened) | Mode impute (0/1) |
| 9 | `category` | Categorical | Resident input | `OneHotEncoder(handle_unknown="ignore")` |
| 10 | `severity` | Ordinal | Admin `verified_severity` if set, else `reported_severity` | `OrdinalEncoder(Low=0..Severe=3)` -> `StandardScaler` |
| 11 | `description` | Text | Resident input | `TfidfVectorizer(max_features=300, ngram_range=(1,2), stop_words="english")` |

*Encoding Justification:* `severity` uses ordinal encoding (`Low < Medium < High < Severe`) because escalation severity is strictly monotonic and yields a single interpretable risk coefficient, whereas `category` is nominal and uses `OneHotEncoder`.

---

## 5. Evaluation Metrics & Threshold Guidance

`ml/train_model.py` evaluates both **Stratified (60/20/20)** and **Time-Based** holdout splits and saves all metrics and curve points to `ml/model_metrics.json`:
- **ROC-AUC:** Ranking quality across all thresholds.
- **PR-AUC (Average Precision):** Precision-recall performance on the positive critical class.
- **Recall (Sensitivity):** Fraction of true escalations caught early (threshold selected on validation PR curve to target **Recall >= 0.85**).
- **F1 & F2:** Harmonic mean (`F1`) and recall-weighted (`F2`) scores emphasizing missed-escalation prevention.
- **Brier Score & Calibration Curve:** Probability reliability after sigmoid calibration (`CalibratedClassifierCV`).

Admins can tune the runtime classification threshold live in **Admin -> Model Monitor** (persisted in `settings`) to balance early warning sensitivity against alert volume.

---

## 6. Independent Safety Layer

Before and independently of the ML model, `ml/safety_rules.py` inspects effective severity and description text:
- If severity is `Severe` **OR** description contains emergency indicators (`gas leak`, `fire`, `sparking`, `short circuit`, `electric shock`, `lift stuck`, `trapped`, `flooding`, `ceiling collapse`, `crack in wall/beam`, `sewage overflow`, etc.), it flags **`EMERGENCY - immediate human review`** and pins the complaint to the top of the Smart Priority Queue regardless of model probability.
- Both `Model risk: X%` and `Safety rule: ...` are displayed separately in the UI.

---

## 7. Limitations, Fairness & Retraining on Real Data

- **Synthetic Data Limitation:** Initial weights and metrics in `model_metrics.json` come from `ml/generate_dataset.py` (5,500 synthetic rows). Metrics on synthetic data do not establish real-world accuracy.
- **No Causal Claims:** LogisticRegression coefficients reflect statistical associations in the training data, not causal proof.
- **Fairness Note:** The feature pipeline explicitly excludes resident identity (`user_id`, `name`, `email`, `flat_number`, `block`) to avoid demographic or unit-level bias.

### Retraining on Admin-Reviewed Outcomes
When admins resolve/close complaints and record actual outcomes (`prediction_reviews`), retrain the model via:
- **UI:** **Admin -> Model Monitor -> Retrain From Reviewed DB Outcomes**
- **CLI:**
  ```powershell
  python ml/retrain.py
  # Optional when >= 50 real reviewed rows exist without synthetic blending:
  python ml/retrain.py --strict-real-only
  ```

---

## 8. Running Tests

```powershell
pytest -v tests
```
Tests cover:
- Model training smoke test & live inference
- Zero data leakage enforcement (`assert_no_leakage` and DB feature computation)
- Safety rule overrides (`Severe` and emergency keywords)
- Prediction-time feature calculations (`verified_severity`, dynamic `pending_hours`, recurrence)
- RBAC, IDOR protection, CSRF, What-If / Forecast endpoints, manual override audit, and runtime threshold updates.
