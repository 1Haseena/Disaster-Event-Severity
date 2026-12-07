"""Rebuild the four notebooks; use --execute to embed verified outputs."""
from pathlib import Path
import argparse
import nbformat as nb
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from src.preprocessing import ROOT

START = """from pathlib import Path
import os, sys, json
import pandas as pd
from IPython.display import display, Image
ROOT = Path.cwd()
if not (ROOT / 'src').is_dir():
    ROOT = ROOT.parent
assert (ROOT / 'src').is_dir(), 'Open the whole project folder with this notebook.'
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
REPORT = ROOT / 'reports'
"""
def md(x): return nb.v4.new_markdown_cell(x)
def c(x): return nb.v4.new_code_cell(x)
def img(name): return c(f"display(Image(filename=str(REPORT/'figures'/'{name}.png'), width=720))")
def build():
    n1=[
      md("# Sprint 1 · Data understanding and preprocessing\n**Disaster Event Severity Prediction System**\n\nGoal: classify major vs non-major events from the assigned synthetic CSV. This is binary tabular ML. Read the notebook in order; see the README for a clean rerun."),
      c(START),
      md("## 1. Load and inspect"),
      c("""from src.preprocessing import SOURCE, TARGET, clean, features, preprocessor, split_dates
raw = pd.read_csv(SOURCE)
print("Rows, columns:", raw.shape)
display(raw.head(3),raw.tail(3))
raw.info()
display(raw.describe().T.round(2))"""),
      md("## 2. Clean and validate\nTrim names and categories, remove exact duplicates, validate identifiers, convert the event date, check ranges, and preserve the target. Impossible numeric values would be marked missing and imputed in the training pipeline. IQR flags are a diagnostic, not a reason to delete a plausible severe event."),
      c("""d = clean(raw)
audit = pd.read_csv(REPORT/'data_audit.csv',index_col=0)
display(audit)
display(pd.Series(json.loads((REPORT/'data_summary.json').read_text())).drop('numeric_skew'))
print("Clean CSV:", (ROOT/'data'/'clean_disaster_events.csv').name)"""),
      md("## 3. Univariate analysis · target and numeric distributions\nAbout 60% of events are non-major. A classifier that predicts only that class can look good on accuracy but catches no major disasters."),
      img("class_balance"),img("distributions"),
      c("""display(d[['affected_population','estimated_economic_loss_usd','infrastructure_damage_index','response_time_hours']].skew().rename('skew').round(3))"""),
      md("## 4. Bivariate analysis · feature versus class\nThe cutoff severity ≥7 matches all but seven rows. Exclude recorded severity from the primary model and show it only as a separate diagnostic. Use initial estimates only if they were actually available at assessment time."),
      img("severity_label"),
      c("display(pd.crosstab(d['severity_level'],d[TARGET]))"),
      img("impact_boxplots"),
      md("The impact distributions overlap, but the major class generally has higher affected population and damage. The class difference is a pattern in synthetic data, not proof of causation."),
      img("type_rate"),
      md("The disaster-type shares are close enough that type alone should not be assumed to carry strong signal."),
      md("## 5. Multivariate analysis\nThe heatmap is a rank-based comparison. The scatter plot shows that population and infrastructure damage should be examined together, without treating them as independent causes."),
      img("correlations"),img("impact_interaction"),
      md("## 6. Date split, feature policy, encoding and scaling\nIDs, post-response fields (aid and response time), and recorded severity are excluded from the primary assessment model. Encode categories with one-hot encoding, median-impute and standardize numeric values. Fit this transformer only on older training rows or the training portion of a fold."),
      c("""tr,te = split_dates(d)
xtr,xte = features(tr),features(te)
prep = preprocessor(xtr)
train_encoded = prep.fit_transform(xtr)
test_encoded = prep.transform(xte)
print("Train:", len(tr), tr.date.min().date(), "through", tr.date.max().date())
print("Test:", len(te), te.date.min().date(), "through", te.date.max().date())
print("Encoded shapes:", train_encoded.shape, test_encoded.shape)
print("Input schema:", list(xtr.columns))"""),
      md("**Deliverables:** cleaned CSV, data-audit CSV, EDA charts and insights, documented preprocessing and a chronological split. No model was selected from the held-out set.")
    ]
    n2=[
      md("# Sprint 2 · Model building and evaluation\nStart with Logistic Regression, then compare Decision Tree, Random Forest, linear SVM and Gaussian Naive Bayes. The majority dummy model is a reality check. Model selection uses three expanding date-based validation folds in the older training block."),
      c(START),
      c("""from src.preprocessing import SOURCE, TARGET, clean, features, split_dates
from src.train import constructors, pipeline
train,test = split_dates(clean(pd.read_csv(SOURCE)))
x,y = features(train), train[TARGET]
baseline = pipeline(x, constructors()['Logistic Regression'][0])
baseline.fit(x,y)
print(baseline)"""),
      md("## Fold results and diagnostics\nColumns prefixed with train_ or test_ refer to the **training/validation portions of the cross-validation folds**, not the final holdout. Macro F1 weights both classes equally. False negatives deserve special attention: a missed major event is more costly than a routine classification mistake."),
      c("""cv = pd.read_csv(REPORT/'model_comparison_cv.csv')
table = cv[['model','train_f1_macro','test_f1_macro','test_accuracy','test_precision','test_recall','test_average_precision']].copy()
table['train_validation_f1_gap'] = table.train_f1_macro - table.test_f1_macro
display(table.round(4))
display(pd.read_csv(REPORT/'validation_confusion_matrices.csv'))"""),
      md("Random Forest led on validation macro F1. The gap between its training and validation scores was small; Logistic Regression and linear SVM were close and ranked slightly higher on average precision. The dummy model's major recall is zero."),
      md("## Classification report and confusion matrix (final reference)\nThe next sprint records the separate held-out evaluation. This view is included for interpreting the required metrics, not for retuning on test rows."),
      c("display(pd.read_csv(REPORT/'classification_report.csv',index_col=0).round(4))"),img("confusion_matrix"),
      md("**Reproduce the saved experiments:** from the project root run python -m src.train. The implementation in src/train.py executes the models, folds and metrics above.")
    ]
    n3=[
      md("# Sprint 3 · Optimization and final model\nWe test loss per affected person as an optional additional feature, rather than assuming it helps. A zero denominator becomes missing and is imputed within each training fold. The main feature set excludes ID, recorded severity, response time and aid. We use paired date-based validation folds and select by macro F1."),
      c(START),
      c("""results = json.loads((REPORT/'test_results.json').read_text())
for ratio in ['without','with']:
    grid = pd.read_csv(REPORT/f'tuning_{ratio}_ratio.csv')
    cols = [k for k in grid if k.startswith('param_')] + ['mean_test_score','rank_test_score']
    print(f'Grid search {ratio} loss-per-person:')
    display(grid[cols].sort_values('rank_test_score').round(4).head(5))
print('Selected model:', results['baseline_model'])
print('Tuned configuration:', results['tuned_best_params'])
print('Selected ratio:', results['selected_uses_loss_ratio'])"""),
      md("## Unseen test dates · model and scenario comparisons"),
      c("""table = pd.DataFrame({k: v for k,v in results.items() if isinstance(v,dict) and 'accuracy' in v}).T
display(table.drop(columns='confusion_matrix').apply(pd.to_numeric).round(4))
print('Train rows:',results['train_rows'],'Test rows:',results['test_rows'],'Test begins:',results['first_test_date'])
print('Baseline CV macro F1:',round(results['baseline_cv_macro_f1'],4))
print('Tuned CV macro F1:',round(results['tuned_cv_macro_f1'],4))"""),
      img("confusion_matrix"),
      md("The selected forest was marginally better in validation, but worse on holdout macro F1 than its untuned counterpart. The onset-only model did not improve on majority accuracy. Supplying recorded severity inflates accuracy because it nearly duplicates the target. Impact estimates may also be part of the synthetic label-generation logic. The project demonstrates the complete ML workflow but does not validate operational early warnings."),
      md("## Interpretation and serialization"),
      c("""display(pd.read_csv(REPORT/'feature_importance.csv').round(4))
import joblib
artifact = joblib.load(ROOT/'models'/'disaster.joblib')
print(artifact['model_name'],list(artifact['pipeline'].named_steps))"""),
      md("Affected population was most influential under permutation on this holdout. Importance is predictive association and can be affected by correlation; it is not causal. The saved artifact contains both the fitted preprocessing and the classifier.")
    ]
    n4=[
      md("# Sprint 4 · Deployment and MLOps\nThe Streamlit form accepts disaster type, location, date, coordinates, and initial impact estimates. It uses the saved risk-assessment pipeline, displays the class, and logs minimal prediction metadata."),
      c(START),
      c("""from src.predict import predict_one
example = json.loads((ROOT/'data'/'example_event.json').read_text())
display(example)
display(predict_one(example))"""),
      md("## Run the local deployment\nFrom the project folder, install requirements.txt and run:\n\n~~~bash\npython -m streamlit run app/app.py\n~~~\n\nThen open the local URL Streamlit shows. Run python -m unittest discover -s tests -v to verify the pipeline and UI. No external publishing is needed for this local demonstration."),
      md("## Tracking, reproducibility and monitoring\n- Git: use the project tree and .gitignore. Do not commit secrets or local logs.\n- Experiments: reports/model_comparison_cv.csv and the tuning CSVs capture models, settings and results.\n- Health and drift: validate inputs, track prediction counts and alert rate, and periodically compare distributions against training. When separately verified labels arrive, compute precision, recall and false-negative counts. Predictions alone cannot verify accuracy.\n- Ethics: this is an educational synthetic benchmark. Never base emergency actions on these outputs."),
      c("""print('Key files:')
for p in ['app/app.py','src/preprocessing.py','src/train.py','src/predict.py','models/disaster.joblib','requirements.txt','README.md']:
    print(p, 'OK' if (ROOT/p).is_file() else 'MISSING')""")
    ]
    return [("Sprint_1_Data_and_EDA",n1),("Sprint_2_Model_Comparison",n2),("Sprint_3_Optimization",n3),("Sprint_4_Streamlit_and_MLOps",n4)]

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--execute',action='store_true')
    args=p.parse_args()
    for name,cells in build():
        n=nb.v4.new_notebook(cells=cells,metadata={'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'}})
        if args.execute:
            InteractiveShell.clear_instance()
            shell = InteractiveShell.instance()
            for idx, cell in enumerate((cell for cell in n.cells if cell.cell_type=='code'),1):
                with capture_output() as cap:
                    result = shell.run_cell(cell.source,store_history=False)
                if not result.success:
                    raise RuntimeError(cap.stdout + cap.stderr) from (result.error_before_exec or result.error_in_exec)
                cell.execution_count=idx
                for kind, val in [('stdout',cap.stdout),('stderr',cap.stderr)]:
                    if val:
                        cell.outputs.append(nb.v4.new_output('stream',name=kind,text=val))
                for obj in cap.outputs:
                    cell.outputs.append(nb.v4.new_output('display_data',data=obj.data,metadata=obj.metadata))
        nb.validate(n)
        nb.write(n,ROOT/'notebooks'/f'{name}.ipynb')
        print(name, 'executed' if args.execute else 'created')
