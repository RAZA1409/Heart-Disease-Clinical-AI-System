# Explainable AI (SHAP) Integration Architecture

## 1. What SHAP Is & Why It Is Used Here
**SHAP (SHapley Additive exPlanations)** is a game-theoretic framework that attributes a machine learning model's prediction output for an individual patient to each clinical input feature relative to a training-cohort baseline expectation $E[f(x)]$.

For any individual prediction, exact or approximated Shapley values $\phi_1, \dots, \phi_M$ satisfy local additivity:

$$f(x) = E[f(X_{\text{train}})] + \sum_{i=1}^{M} \phi_i$$

where:
- **$\phi_i > 0$** pushes the model output higher towards the positive disease class;
- **$\phi_i < 0$** pushes the model output lower away from the positive disease class;
- **$\sum \phi_i$** exactly accounts for the shift from the population baseline $E[f(x)]$ to this patient's prediction $f(x)$.

Integrating SHAP transforms the Multi-Disease Clinical AI System from opaque risk scoring into an auditable decision-support tool showing clinicians **both** the statistical risk estimate and **which recorded biomarkers drove it**.

---

## 2. Model-Matched SHAP Explainers Across Disease Modules

| Disease Module | Production Model Architecture | Preprocessing Pipeline | Positive Class (`1`) | Selected SHAP Explainer | Output Space |
|---|---|---|---|---|---|
| **Heart Disease** | `LogisticRegression` (`models/best_model.pkl`) | Separate `StandardScaler` on 13 ordered features (`models/scaler.pkl`) | `1` = `Present` | `shap.LinearExplainer` (`shap.maskers.Independent`) | Exact log-odds (logit); `sigmoid(E[f(x)] + sum(phi)) == predict_proba` |
| **Diabetes Mellitus** | Balanced `RandomForestClassifier` (`max_depth=6`, 100 trees) inside `Pipeline` (`models/diabetes_pipeline.pkl`) | `ColumnTransformer`: zero-as-missing median `SimpleImputer` + `StandardScaler` on `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, `BMI`; `StandardScaler` on `Pregnancies`, `DiabetesPedigreeFunction`, `Age` | `1` = `Present` | `shap.TreeExplainer` (`tree_path_dependent`) | Exact positive-class probability (`E[f(x)] + sum(phi) == predict_proba`) |
| **Breast Cancer (WDBC)** | Balanced RBF `SVC(kernel='rbf', probability=True)` inside `Pipeline` (`models/breast_cancer_pipeline.pkl`) | `StandardScaler` across 30 WDBC nuclear morphometry features | `1` = `Malignant` | `shap.KernelExplainer` with training-only `K=40` `shap.kmeans` background | Positive-class malignancy probability (`0`–`1`) |

---

## 3. Preprocessing & Background Distribution Integrity
1. **No Independent Re-Scaling or Re-Imputation:**
   - **Heart Disease** passes raw clinical inputs in `feature_columns.pkl` order through the fitted `scaler.pkl`.
   - **Diabetes** runs raw patient DataFrames through `diabetes_pipeline.named_steps['preprocessor']` (`ColumnTransformer`), automatically applying training-derived median imputation whenever `0` is recorded for `Glucose`, `BloodPressure`, `SkinThickness`, `Insulin`, or `BMI`. Because `ColumnTransformer` reorders transformed outputs (`zero_as_missing_cols` followed by `regular_cols`), `xai/diabetes_explanation.py` dynamically inspects `preprocessor.transformers_` so each SHAP attribution maps to the exact transformed column and displays both the recorded input (`0`) and an imputation note.
   - **Breast Cancer** standardizes all 30 WDBC features via `breast_cancer_pipeline.named_steps['scaler']` before evaluating `SVC.predict_proba[:, pos_idx]`.
2. **Training-Only Background Distributions:**
   - Background summaries stored in `models/shap_reference.pkl` (`scripts/build_shap_reference.py`) are built strictly from training splits (`random_state=42`, matching training scripts) — never from held-out test records or live patient assessments.
3. **Predictions Are Never Altered:**
   - SHAP executes post-inference; if explainer initialization or evaluation fails, the clinical prediction, probability, and DB record remain completely intact and the UI displays a controlled availability notice.

---

## 4. Local vs. Global Explanations
- **Individual (Local) Explanations** (`/xai/<disease>/<patient_id>`, Result pages, and Patient Detail pages):
  - Explain **one specific patient's** prediction using a **SHAP Waterfall Plot**, **Diverging Feature Contribution Chart**, **Top 5 Influential Features**, and the **Feature Contribution Table** (`Feature | Patient Value | SHAP Contribution | Direction`).
- **Global Cohort Explanations** (`/analytics/heart`, `/analytics/diabetes`, `/analytics/breast_cancer`, and `/xai/global/<disease>`):
  - Summarize overall feature influence across training cohorts using **Mean $|SHAP|$ Bar Rankings** and **Cohort Impact Summary Plots** (`render_global_summary_png`), cleanly separated from individual patient records.

---

## 5. How to Interpret SHAP Values in This Interface
- **Baseline $E[f(x)]$:** Reference expectation before considering this patient's specific measurements.
- **Red (`+`) / Increases Output:** Parameter value moved the model output higher towards the positive disease class relative to baseline.
- **Green (`-`) / Decreases Output:** Parameter value moved the model output lower away from the positive disease class relative to baseline.
- **Linear Log-Odds vs. Probability Output:**
  - Heart Disease `LinearExplainer` reports additive **log-odds** (`logit`) because logistic regression combines features linearly prior to the logistic sigmoid transform (strictly monotonic with probability).
  - Diabetes `TreeExplainer` and Breast Cancer `KernelExplainer` report additive **probability** contributions directly on the `[0, 1]` scale.

---

## 6. Performance, Caching & Security Controls
- **Bounded Thread-Safe LRU Cache (`xai/shap_explainer.py`):** Caches structured numeric payloads (not large PNG blobs) in an in-memory `OrderedDict` (max 256 entries) keyed by `(disease_type, patient_id, model_version_hash, feature_fingerprint)`. Any change in model `.pkl` artifact metadata or feature values forces recomputation and prevents cross-patient cache leakage.
- **Thread-Safe Plotting:** Static PNG Waterfall and Global Summary plots use object-oriented Matplotlib (`Figure` + `FigureCanvasAgg`, guarded by `_PLOT_LOCK`) with `Cache-Control: private, no-store` on patient plots.
- **Authentication & Input Validation:** All XAI routes require an active authenticated session, validate disease keys (`heart`, `diabetes`, `breast_cancer`) and strict `patient_id` syntax, enforce single-table lookup (`resolve_assistant_patient`) to prevent cross-module record mixing, never expose `.pkl` or dataset files, and render zero `innerHTML`.

---

## 7. Known Limitations
1. **Correlation vs. Independence Assumptions:** `LinearExplainer` (`Independent` masker) and `KernelExplainer` evaluate interventional feature perturbations assuming feature independence when sampling coalitions, which can weight correlated clinical parameters (e.g., `mean_radius`, `mean_perimeter`, `mean_area`) across correlated groups.
2. **KernelExplainer Variance & Latency:** Evaluating 30 features via RBF `SVC` uses `shap.kmeans(..., 40)` and deterministic `nsamples=180` (~0.10–0.20 s on cache miss; sub-millisecond on cache hit) for responsive interactive UI performance rather than exhaustive $2^{30}$ coalition enumeration.
3. **Ephemeral In-Memory Cache Across Multiple Workers:** On multi-worker Gunicorn deployments without Redis, each worker maintains its own local LRU cache; historical records remain deterministically recomputable on cache miss from persisted database features.

---

## 8. Clinical Safety Disclaimer
> **Important Clinical Safety Notice:** These explanations describe how the machine learning model arrived at its prediction. They do not establish medical causation and should not replace professional clinical assessment. Predictions and SHAP feature contributions are statistical decision-support outputs for academic demonstration and must not be used independently for diagnosis or prescribing treatment.
