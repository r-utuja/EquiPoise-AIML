# Equipoise

**A cost-aware, explainable assistant that estimates, for one patient at a time, which anti-VEGF drug is likely to help their diabetic macular edema most, using causal machine learning on a randomized trial.**

> ⚠️ Research prototype built for a college AIML project. **Not for clinical use.**

<!-- SCREENSHOTS: add the Streamlit patient view (per-drug predictions + recommendation) and one SHAP explanation -->
<p align="center"><i>Screenshots coming soon</i></p>

---

## The problem

Diabetic macular edema (DME) is a leading cause of vision loss in working-age adults. It is treated with repeated eye injections of one of three drugs, whose prices are very different in India:

| Drug | Brand | Cost |
|---|---|---|
| Aflibercept | Eylea | highest |
| Ranibizumab | Lucentis (+ biosimilars) | mid |
| Bevacizumab | Avastin (off-label) | a fraction of the others |

The DRCR **Protocol T** trial found that aflibercept's extra benefit is mostly in patients with worse starting vision. Equipoise turns that population-level finding into a **per-patient estimate**, and says when a patient is in *equipoise*: no meaningful difference between drugs, so the cheapest one is a reasonable choice.

## Why causal ML

Hospital records show which patients *got* which drug, and that choice depends on the patient, so a normal model learns correlations. In Protocol T, drugs were assigned **at random**, so differences between the arms are caused by the drug. That makes the counterfactual question "what would happen to *this* patient on drug B?" answerable from data.

## What it does

For a patient's baseline profile (age, diabetes history, HbA1c, blood pressure, vision, retinal thickness…), for each drug:

- predicted letters of vision gained at 1 year, **with an uncertainty interval** (causal forest)
- predicted injections in year 1 and the probability of rescue laser
- expected cost in ₹, cost per letter gained, and a **break-even price**
- a recommendation with a strength score (fuzzy decision layer), plus a rule-based reasoning trace
- a SHAP explanation of *why* the model expects a benefit for this patient

Optional extras: early-response forecasting from weeks 4–12, and an OCT image screening demo.

## Architecture

```mermaid
flowchart LR
    RAW[DRCR Protocol T tables<br/>~20 files] --> M0[M0 Integration<br/>660 patients × 47 features]
    M0 --> M1[M1 Preprocessing<br/>imputation · OCT harmonisation · outliers]
    M1 --> M2[M2 Statistics<br/>randomisation checks · trial replication]
    M1 --> M4[M4 Feature search<br/>filter · wrapper · GA · PSO]
    M4 --> M5[M5 Outcome models<br/>Lasso · RF · GBM · logistic]
    M4 --> M6[M6 Counterfactual engine<br/>causal forest · meta-learners · TARNet]
    M6 --> M8[M8 Decision layer<br/>cost model · break-even · fuzzy rules]
    M6 --> M9[M9 SHAP + fairness]
    VIS[Visit-level data] --> M7[M7 Longitudinal<br/>early-response forecast]
    M8 --> APP[Streamlit app + FastAPI]
    M9 --> APP
    M7 --> APP
    subgraph Engineering
      DVC[DVC pipeline] --- MLF[MLflow] --- DOCK[Docker] --- CI[GitHub Actions]
    end
```

## Key results

Real Protocol T data, fixed 80/20 split; the held-out test set was used once.

- **Trial replicated:** 1-year mean letters gained of 13.3 / 9.4 / 11.2 (aflibercept / bevacizumab / ranibizumab), against 13.3 / 9.7 / 11.2 published.
- **Learner choice by simulation:** on semi-synthetic data with known effects, the **causal forest** had the lowest error (PEHE 1.8–2.8 letters) and was the only learner that didn't invent heterogeneity when there was none. The X-, T- and DR-learners did so in 100% of runs.
- **Outcome prediction:** Lasso, test RMSE 9.43 letters (R² 0.24). Gaining ≥15 letters: logistic regression, AUC 0.81.
- **Early response:** adding weeks 4–12 vision lowers the week-52 RMSE from 9.47 to 8.21.
- **Honest bottom line:** the known subgroup effect (bigger aflibercept benefit below 69 letters) is rediscovered, but per-patient intervals are wide, so held-out patients come out in equipoise. Protocol T supports the published subgroup rule, not finer per-patient choices.

All tables and figures are in [`equipoise/reports/`](equipoise/reports/).

## Tech stack

Python 3.11 · pandas · scikit-learn · EconML (causal forest, S/T/X/DR-learners) · PyTorch (TARNet) · SHAP · Optuna · statsmodels · Streamlit · FastAPI · DVC · MLflow · Docker · GitHub Actions · pytest

## Run it

```bash
cd equipoise
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
pip install -e ".[dev,app]"
```

**Without the trial data (synthetic demo):**
```bash
python -m equipoise all --synthetic
# Windows PowerShell: $env:EQUIPOISE_SYNTHETIC=1; streamlit run app/streamlit_app.py
EQUIPOISE_SYNTHETIC=1 streamlit run app/streamlit_app.py      # http://localhost:8501
```

**With the real data:** the DRCR terms don't allow redistributing it, so it is **not** in this repo. Download the Protocol T public dataset from the [DRCR Retina Network public site](https://public.jaeb.org/drcrnet), put the "Data Tables – Text files" into `equipoise/data/raw/`, then:
```bash
dvc repro
streamlit run app/streamlit_app.py
```

Full documentation, including the method for each module, the data dictionary and every result table, is in **[`equipoise/README.md`](equipoise/README.md)**. There is also a [user guide](equipoise/docs/USER_GUIDE.md) and a [demo script](equipoise/docs/DEMO_SCRIPT.md).

## Repository layout

```
equipoise/
├── src/equipoise/   pipeline modules M0–M11 (python -m equipoise <stage>)
├── app/             Streamlit clinician app
├── api/             FastAPI service
├── config/          seeds, splits, model settings, drug costs
├── data/synthetic/  fake data with the real schema (used by tests and CI)
├── reports/         generated figures, tables and metrics
├── docs/            user guide, demo script, concept explainers
├── tests/           pytest suite
├── docker/          Dockerfiles and compose
└── dvc.yaml         reproducible pipeline
```

## Team

Built as a team AIML project by Rutuja Zawar, Anushree and Poornima Surve.
