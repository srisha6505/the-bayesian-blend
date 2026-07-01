"""Compute ROC-AUC (to compare like-for-like against SOTA which quotes ROC-AUC) plus
PR-AUC and macro-F1, using the EXACT overnight-best model per feature set. Group-aware
5-fold CV split by star. Reports planet-vs-rest and the binary planet-vs-false_positive
framing (what Shallue/Malik report).
"""
import warnings; warnings.filterwarnings("ignore")
import json, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score
import xgboost as xgb, lightgbm as lgb
from catboost import CatBoostClassifier

def load(featfile):
    df=pd.read_parquet(featfile); df=df[df.note==""].copy()
    old=pd.read_parquet("dataset/features.parquet")[["survey","label","id","boxiness","shape","sec_sigma","sec_depth"]]
    return df.merge(old,on=["survey","label","id"],how="left")

def build(best):
    p=best["params"]; m=p["model"]
    if m=="xgb": return xgb.XGBClassifier(n_estimators=p["n"],learning_rate=p["lr"],max_depth=p["md"],
        subsample=p["ss"],colsample_bytree=p["cs"],min_child_weight=p["mcw"],reg_lambda=p["rl"],
        gamma=p["ga"],eval_metric="mlogloss",tree_method="hist")
    if m=="lgb": return lgb.LGBMClassifier(n_estimators=p["n"],learning_rate=p["lr"],num_leaves=p["nl"],
        subsample=p["ss"],colsample_bytree=p["cs"],min_child_samples=p["mcs"],reg_lambda=p["rl"],verbose=-1)
    return CatBoostClassifier(iterations=p["it"],learning_rate=p["lr"],depth=p["dp"],l2_leaf_reg=p["l2"],
        loss_function="MultiClass",verbose=0,allow_writing_files=False)

def run(tag, featfile, bestfile):
    best=json.load(open(bestfile)); df=load(featfile)
    FEATS=best["features"]
    classes=sorted(df.label.unique()); pi=classes.index("planet")
    y=df.label.map({c:i for i,c in enumerate(classes)}).values
    groups=(df.survey.astype(str)+"_"+df.id.astype(str)).values
    X=df[FEATS].values
    cnt=np.bincount(y); sw=np.array([len(y)/(len(classes)*cnt[v]) for v in y])
    oof=np.zeros((len(y),len(classes)))
    for tr,te in StratifiedGroupKFold(5,shuffle=True,random_state=0).split(X,y,groups):
        m=build(best)
        try: m.fit(X[tr],y[tr],sample_weight=sw[tr])
        except TypeError: m.fit(X[tr],y[tr])
        oof[te]=m.predict_proba(X[te])
    yb=(y==pi).astype(int); p=oof[:,pi]
    pr=average_precision_score(yb,p); roc=roc_auc_score(yb,p)
    f1=f1_score(y,oof.argmax(1),average="macro")
    # macro one-vs-rest ROC-AUC across all 4 classes (what multiclass papers sometimes cite)
    macro_roc=roc_auc_score(y,oof,multi_class="ovr",average="macro")
    # binary planet vs false_positive only (Shallue/Malik candidate-vetting framing)
    fp=classes.index("false_positive"); mask=np.isin(y,[pi,fp])
    yb2=(y[mask]==pi).astype(int); p2=oof[mask][:,pi]/(oof[mask][:,pi]+oof[mask][:,fp]+1e-9)
    roc_pvf=roc_auc_score(yb2,p2)
    print(f"[{tag}] n={len(df)} model={best['params']['model']}",flush=True)
    print(f"  planet-vs-rest : PR-AUC {pr:.3f} | ROC-AUC {roc:.3f}",flush=True)
    print(f"  macro OvR ROC-AUC (4-class): {macro_roc:.3f}",flush=True)
    print(f"  planet-vs-FP (binary vetting): ROC-AUC {roc_pvf:.3f}",flush=True)
    print(f"  macro-F1: {f1:.3f}",flush=True)
    return dict(tag=tag,n=len(df),pr=pr,roc=roc,macro_roc=macro_roc,roc_pvf=roc_pvf,f1=f1)

if __name__=="__main__":
    run("single","data/feature_bank_single.parquet","data/BEST_single.json")
    run("multi","data/feature_bank_multi.parquet","data/BEST_multi.json")
