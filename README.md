# Disaster Event Severity Prediction System

Innomatics · End-to-End Machine Learning · Sprints 1–4

## Problem and scope

Classify an event as 1 (major) or 0 (non-major) from the assigned **synthetic** disaster data. The app evaluates an event after initial population, economic-loss and damage estimates are available. It is not a pre-disaster forecast, a real-world alert system, or a tool for making emergency decisions.

## Open in this order

| Sprint | LMS notebook | What it covers |
|---|---|---|
| 1 | notebooks/Sprint_1_Data_and_EDA.ipynb | Data inspection, cleaning, univariate/bivariate/multivariate charts, outlier screening, encoding, scaling and date split |
| 2 | notebooks/Sprint_2_Model_Comparison.ipynb | Logistic Regression baseline, tree, forest, SVM, Gaussian NB and majority benchmark using expanding chronological validation |
| 3 | notebooks/Sprint_3_Optimization.ipynb | Loss-per-person feature trial, selection, date-aware grid search, final held-out results, interpretation and serialization |
| 4 | notebooks/Sprint_4_Streamlit_and_MLOps.ipynb | Prediction, local Streamlit UI, artifact structure, versioning, experiment tracking and monitoring plan |

The notebook outputs are included. Keep the whole project folder together to rerun them. The LMS asks for each matching IPYNB and the GitHub URL in its comments; publish to your own repo only after confirming your institute permits redistribution of the assigned CSV. The project guide permits local deployment. No external deployment or LMS submission has been done. Amazon Reviews is separate.

## Run on Windows

In PowerShell inside this folder, use Python 3.11 or 3.12:

~~~powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app/app.py
~~~

To rebuild all outputs and the model, make a prediction, and run the tests:

~~~powershell
.\.venv\Scripts\python.exe -m src.train
.\.venv\Scripts\python.exe -m src.predict data/example_event.json
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
~~~

Use python3 and .venv/bin/python on macOS/Linux. For notebooks, use the same environment as the Python kernel in VS Code or Jupyter. If only the notebook is uploaded, a reviewer can use its saved outputs; the README and complete repository are needed to rerun cells.

## Results and what they mean

The CSV has 20,000 rows, 13 columns, 11,999 label-0 and 8,001 label-1 events, and no missing values or exact duplicates. The fixed date split trains on 15,999 older events and tests on 4,001 events from May 8, 2025 onward; the date does not straddle the boundary. Expanding validation folds use only earlier dates when fitting; preprocessing only fits inside each training fold.

The assessment model excludes recorded severity, event ID, aid, and response time. The held-out selected Random Forest scored **89.40% accuracy, 88.92% macro F1, 86.06% major precision, 87.15% major recall, and 0.9398 average precision**. It missed 202 major events and flagged 222 non-major events. The tuned model was selected before looking at the final test; it improved validation macro F1 only slightly (0.8824 → 0.8832). On the untouched test, the untuned forest had slightly higher macro F1 (0.8923 vs 0.8892). Tuning did not produce a clear generalization gain.

Two comparisons prevent overclaiming:
- **Onset-only**, using disaster type, location, coordinates and event month, scored 60.71% accuracy, 0% major recall and 0.3858 average precision (the majority baseline gave 60.71% accuracy and 0.3929 average precision).
- **Recorded-severity access** gave 99.95% holdout accuracy. The simple rule severity ≥7 matched 19,993 of all 20,000 labels. This is a near-proxy for the answer, not evidence of transferable forecasting skill. The dataset does not state when the impact estimates become available, and those estimates may also help define the synthetic label. Report performance as classification on the synthetic benchmark only.

## File structure and monitoring

- data/: assigned and cleaned CSV plus example input.
- src/: schema, cleaning, fold-safe preprocessing, training and prediction.
- models/: trained pipeline artifact (only load trusted joblib files).
- reports/: audits, evaluation JSON, experiment CSVs and charts.
- app/: Streamlit app. It writes only timestamp, predicted class, model name and model score when available to reports/prediction_log.jsonl.
- tests/: chronological splitting, input validation and Streamlit submission tests.

Experiment CSVs record algorithm, training/validation metrics, fit time and grid parameters. Keep dataset provenance/versions in Git. Track input schema/ranges, missingness, class-rate drift and eventual precision/recall once independently verified labels are available. A stream of predictions alone cannot measure model accuracy. Do not use unvalidated output for decisions involving people or resources.

## Five things to be ready to explain in your demo

1. **What is being predicted?** Binary major/non-major classification after initial impact estimates exist.
2. **Why split by date?** It tests on later examples and avoids letting the same day appear on both sides of a split.
3. **Why drop severity?** It almost recreates the label by itself, so it would conceal whether other inputs add useful signal.
4. **Why use macro F1?** It weights both classes equally. Also inspect major recall and raw false-negative counts.
5. **What would make this usable outside class?** Real labeled event data, timestamped input availability, external validation across regions, calibrated decision thresholds, and human review.
