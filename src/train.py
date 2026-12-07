"""Train the four-sprint project and export reproducible reports and model."""
import json
import time
import warnings
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, classification_report,
    confusion_matrix, ConfusionMatrixDisplay, f1_score, precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, TimeSeriesSplit, cross_validate
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from src.preprocessing import ROOT, SOURCE, TARGET, clean, features, preprocessor, split_dates

OUT = ROOT / "reports"
EDA = OUT / "figures"
OUT.mkdir(exist_ok=True)
EDA.mkdir(exist_ok=True)
SEED = 42

def metrics(model, x, y):
    pred = model.predict(x)
    if hasattr(model, "predict_proba"):
        scores = model.predict_proba(x)[:, 1]
    else:
        scores = model.decision_function(x)
    return {"accuracy":accuracy_score(y,pred),"precision_major":precision_score(y,pred,zero_division=0),
            "recall_major":recall_score(y,pred,zero_division=0),"f1_macro":f1_score(y,pred,average="macro"),
            "roc_auc":roc_auc_score(y,scores),"average_precision":average_precision_score(y,scores),
            "confusion_matrix":confusion_matrix(y,pred,labels=[0,1]).tolist()}

def audit(df):
    raw = pd.read_csv(SOURCE)
    nums = [c for c in df.select_dtypes("number").columns if c != "event_id"]
    iqr = df[nums].quantile(.75) - df[nums].quantile(.25)
    flags = ((df[nums] < df[nums].quantile(.25)-1.5*iqr) |
             (df[nums] > df[nums].quantile(.75)+1.5*iqr)).sum()
    frame = pd.DataFrame({"dtype": df.dtypes.astype(str), "missing_raw": raw.isna().sum(),
                          "missing_clean":df.isna().sum(),"unique_clean":df.nunique(),"iqr_flag_count":flags})
    frame.to_csv(OUT/"data_audit.csv")
    k = df[nums].skew()
    summary = {"rows_raw":len(raw),"rows_clean":len(df),"columns":len(df.columns),
        "duplicate_rows_raw":int(raw.duplicated().sum()),
        "label_counts":df[TARGET].value_counts().sort_index().to_dict(),
        "date_first":str(df.date.min().date()),"date_last":str(df.date.max().date()),
        "severity_rule_mismatches":int(((df.severity_level >= 7).astype(int) != df[TARGET]).sum()),
        "numeric_skew":k.to_dict()}
    (OUT/"data_summary.json").write_text(json.dumps(summary, indent=2))
    df.to_csv(ROOT/"data"/"clean_disaster_events.csv",index=False)
    df[nums].describe().to_csv(OUT/"numerical_summary.csv")
    pd.crosstab(df.severity_level,df[TARGET]).to_csv(OUT/"severity_vs_label.csv")
    fig,ax=plt.subplots(figsize=(6,4)); df[TARGET].value_counts().sort_index().plot.bar(ax=ax,color=["#146f75","#e36f40"])
    ax.set(title="Target distribution",xlabel="0 = non-major, 1 = major",ylabel="Event count"); save(fig,"class_balance")
    fig,axes=plt.subplots(2,2,figsize=(10,7))
    for c,ax in zip(["affected_population","estimated_economic_loss_usd","infrastructure_damage_index","response_time_hours"],axes.flat):
        ax.hist(df[c].dropna(),bins=30,color="#146f75");ax.set(title=c.replace("_"," ").title(),ylabel="Events")
    save(fig,"distributions")
    fig,ax=plt.subplots(figsize=(8,4)); pd.crosstab(df.severity_level,df[TARGET]).plot.bar(stacked=True,ax=ax,color=["#146f75","#e36f40"])
    ax.set(title="Recorded severity versus assigned class",xlabel="Severity level",ylabel="Event count"); save(fig,"severity_label")
    corr=df[nums].corr(method="spearman")
    fig,ax=plt.subplots(figsize=(10,8)); im=ax.imshow(corr,vmin=-1,vmax=1,cmap="coolwarm")
    ax.set_xticks(range(len(nums)),labels=nums,rotation=65,ha="right");ax.set_yticks(range(len(nums)),labels=nums)
    fig.colorbar(im,ax=ax,label="Spearman correlation");save(fig,"correlations")
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    df.boxplot(column="estimated_economic_loss_usd",by=TARGET,ax=axes[0]);df.boxplot(column="affected_population",by=TARGET,ax=axes[1])
    fig.suptitle("Impact distributions by class");save(fig,"impact_boxplots")
    fig,ax=plt.subplots(figsize=(8,4)); df.groupby("disaster_type")[TARGET].mean().sort_values().plot.barh(ax=ax,color="#146f75")
    ax.set(xlabel="Share labeled major",ylabel="",title="Major-disaster share by disaster type");save(fig,"type_rate")
    fig,ax=plt.subplots(figsize=(8,4))
    for name, block in df.groupby(TARGET):
        ax.scatter(block.affected_population,block.infrastructure_damage_index,s=6,alpha=.25,label=name)
    ax.set(title="Population and infrastructure damage by class",xlabel="Affected population",ylabel="Infrastructure damage index")
    ax.legend(title="Class");save(fig,"impact_interaction")

def save(fig,name):
    fig.tight_layout();fig.savefig(EDA/f"{name}.png",dpi=140);plt.close(fig)

def constructors():
    return {
        "Dummy":(DummyClassifier(strategy="prior"),{}),
        "Logistic Regression":(LogisticRegression(max_iter=500,random_state=SEED),{"model__C":[.05,.25,1,5]}),
        "Decision Tree":(DecisionTreeClassifier(max_depth=5,min_samples_leaf=40,random_state=SEED),{"model__max_depth":[2,4,6,10],"model__min_samples_leaf":[20,70]}),
        "Random Forest":(RandomForestClassifier(n_estimators=65,max_depth=7,min_samples_leaf=30,random_state=SEED,n_jobs=2),{"model__max_depth":[4,8,12],"model__min_samples_leaf":[20,60]}),
        "Linear SVM":(LinearSVC(dual="auto",max_iter=2000,random_state=SEED),{"model__C":[.01,.1,1,5]}),
        "Gaussian Naive Bayes":(GaussianNB(),{"model__var_smoothing":[1e-9,1e-6,1e-3,.01]})
    }

def pipeline(x,model):
    return Pipeline([("preprocessing",preprocessor(x)),("model",model)])
 
def main():
    df=clean(pd.read_csv(SOURCE));audit(df)
    train,test=split_dates(df)
    y,yt=train[TARGET],test[TARGET]
    # Group rows by calendar day before defining folds; no date straddles a boundary.
    dates=train.date.drop_duplicates().tolist()
    cv=[]
    for tr,va in TimeSeriesSplit(n_splits=3).split(dates):
        cv.append((np.flatnonzero(train.date.isin([dates[i] for i in tr])),
                   np.flatnonzero(train.date.isin([dates[i] for i in va]))))
    x=features(train)
    board=[]
    pooled=[]
    for name,(model,_) in constructors().items():
        result=cross_validate(pipeline(x,model),x,y,cv=cv,
                     scoring=["f1_macro","balanced_accuracy","accuracy","precision","recall","average_precision"],
                     return_train_score=True,return_estimator=True,error_score="raise")
        observed=np.concatenate([y.iloc[va].to_numpy() for _,va in cv])
        predicted=np.concatenate([fold_model.predict(x.iloc[va]) for fold_model,(_,va) in zip(result["estimator"],cv)])
        tn,fp,fn,tp=confusion_matrix(observed,predicted,labels=[0,1]).ravel()
        pooled.append({"model":name,"true_non_major":tn,"false_major_alert":fp,"missed_major":fn,"true_major":tp})
        board.append({"model":name,"seconds":float(result["fit_time"].sum()),
                      **{key:float(np.mean(v)) for key,v in result.items() if key.startswith(("train_","test_"))}})
    board=pd.DataFrame(board).sort_values("test_f1_macro",ascending=False)
    board.to_csv(OUT/"model_comparison_cv.csv",index=False)
    pd.DataFrame(pooled).to_csv(OUT/"validation_confusion_matrices.csv",index=False)
    winner=board.loc[board.model.ne("Dummy"),"model"].iloc[0]
    base,_=constructors()[winner];base=pipeline(x,base).fit(x,y)
    final_candidates=[]
    for engineered in [False,True]:
        xe=features(train,engineered=engineered)
        est,params=constructors()[winner]
        grid=GridSearchCV(pipeline(xe,est),params,scoring="f1_macro",cv=cv,n_jobs=1,error_score="raise")
        grid.fit(xe,y)
        pd.DataFrame(grid.cv_results_).to_csv(OUT/f"tuning_{'with' if engineered else 'without'}_ratio.csv",index=False)
        final_candidates.append((grid.best_score_,engineered,grid))
    val, engineered, grid=max(final_candidates,key=lambda v:v[0])
    model=grid.best_estimator_
    xe=features(test,engineered=engineered)
    baseline_score=float(board.loc[board.model.eq(winner),"test_f1_macro"].iloc[0])
    promote = val > baseline_score
    if not promote:
        model, engineered, xe = base, False, features(test)
    results={
      "train_rows":len(train),"test_rows":len(test),"first_test_date":str(test.date.min().date()),
      "baseline_model":winner,"baseline_cv_macro_f1":baseline_score,
      "tuned_cv_macro_f1":float(val),"tuned_best_params":grid.best_params_,
      "tuned_promoted":bool(promote),"selected_cv_macro_f1":float(val if promote else baseline_score),
      "selected_uses_loss_ratio":bool(engineered),
      "baseline_test":metrics(base,features(test),yt),
      "tuned_test":metrics(grid.best_estimator_,features(test,engineered=max(final_candidates,key=lambda v:v[0])[1]),yt),
      "final_test":metrics(model,xe,yt)}
    for scenario in ["onset","recorded_severity"]:
        a=features(train,scenario); b=features(test,scenario)
        model2=pipeline(a,LogisticRegression(max_iter=500,random_state=SEED)).fit(a,y)
        results[scenario+"_test"]=metrics(model2,b,yt)
    rule=(test.severity_level >=7).astype(int)
    results["severity_rule_test"]={"accuracy":accuracy_score(yt,rule),"f1_macro":f1_score(yt,rule,average="macro"),
           "confusion_matrix":confusion_matrix(yt,rule,labels=[0,1]).tolist()}
    dummy=DummyClassifier(strategy="prior").fit(x,y)
    results["dummy_test"]=metrics(dummy,features(test),yt)
    resultpath=OUT/"test_results.json"
    resultpath.write_text(json.dumps(results,indent=2))
    preds=model.predict(xe)
    classification_report_df=pd.DataFrame(classification_report(yt,preds,labels=[0,1],
       target_names=["Non-major","Major"],output_dict=True,zero_division=0)).T
    classification_report_df.to_csv(OUT/"classification_report.csv")
    fig,ax=plt.subplots(figsize=(6,5))
    ConfusionMatrixDisplay(confusion_matrix(yt,preds,labels=[0,1]),display_labels=["Non-major","Major"]).plot(ax=ax,cmap="Blues")
    ax.set_title("Final assessment classifier: held-out dates");save(fig,"confusion_matrix")
    perm=permutation_importance(model,xe,yt,scoring="average_precision",n_repeats=4,random_state=SEED)
    pd.DataFrame({"feature":xe.columns,"ap_decrease":perm.importances_mean,
                   "std":perm.importances_std}).sort_values("ap_decrease",ascending=False).to_csv(OUT/"feature_importance.csv",index=False)
    joblib.dump({"pipeline":model,"engineered":engineered,"scenario":"assessment","model_name":winner,
                 "types":sorted(train.disaster_type.dropna().unique()),"locations":sorted(train.location.dropna().unique()),
                 "test_average_precision":results["final_test"]["average_precision"]},ROOT/"models"/"disaster.joblib",compress=3)
    print(resultpath.read_text())

if __name__=="__main__":
    main()
