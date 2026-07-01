"""Kepler-only clean run (matches Malik 2022 setup: single instrument, no survey confound).
Retune (Optuna, xgb/lgb/cat) on the Kepler subset of a feature bank, then evaluate the best
model with ROC-AUC (like-for-like vs Malik 0.948) + PR-AUC + macro-F1. Group-aware 5-fold.
No tsfresh, no neural nets. FEATFILE=<bank> TAG=<name> TIMEOUT=<sec>
"""
import warnings; warnings.filterwarnings("ignore")
import os,json,numpy as np,pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import average_precision_score, roc_auc_score, f1_score
import xgboost as xgb, lightgbm as lgb
from catboost import CatBoostClassifier
import optuna; optuna.logging.set_verbosity(optuna.logging.WARNING)

FILE=os.environ.get("FEATFILE","data/feature_bank_multi.parquet")
TAG=os.environ.get("TAG","kep_multi"); TIMEOUT=int(os.environ.get("TIMEOUT","600"))
df=pd.read_parquet(FILE); df=df[(df.note=="")&(df.survey=="kepler")].copy()
old=pd.read_parquet("dataset/features.parquet")[["survey","label","id","boxiness","shape","sec_sigma","sec_depth"]]
df=df.merge(old,on=["survey","label","id"],how="left")
DROP={"survey","label","id","note","n_pts","refined_P","bls_P"}
FEATS=[c for c in df.columns if c not in DROP and df[c].dtype.kind in "fi"]
classes=sorted(df.label.unique()); pi=classes.index("planet")
y=df.label.map({c:i for i,c in enumerate(classes)}).values
groups=df.id.astype(str).values; X=df[FEATS].values
cnt=np.bincount(y); sw=np.array([len(y)/(len(classes)*cnt[v]) for v in y])
folds=list(StratifiedGroupKFold(5,shuffle=True,random_state=0).split(X,y,groups))
print(f"[{TAG}] KEPLER-ONLY n={len(df)} classes={classes} features={len(FEATS)} TIMEOUT={TIMEOUT}s",flush=True)

def build(p):
    m=p["model"]
    if m=="xgb": return xgb.XGBClassifier(n_estimators=p["n"],learning_rate=p["lr"],max_depth=p["md"],
        subsample=p["ss"],colsample_bytree=p["cs"],min_child_weight=p["mcw"],reg_lambda=p["rl"],gamma=p["ga"],
        eval_metric="mlogloss",tree_method="hist")
    if m=="lgb": return lgb.LGBMClassifier(n_estimators=p["n"],learning_rate=p["lr"],num_leaves=p["nl"],
        subsample=p["ss"],colsample_bytree=p["cs"],min_child_samples=p["mcs"],reg_lambda=p["rl"],verbose=-1)
    return CatBoostClassifier(iterations=p["it"],learning_rate=p["lr"],depth=p["dp"],l2_leaf_reg=p["l2"],
        loss_function="MultiClass",verbose=0,allow_writing_files=False)

def oof_of(p):
    oof=np.zeros((len(y),len(classes)))
    for tr,te in folds:
        m=build(p)
        try: m.fit(X[tr],y[tr],sample_weight=sw[tr])
        except TypeError: m.fit(X[tr],y[tr])
        oof[te]=m.predict_proba(X[te])
    return oof

def objective(trial):
    m=trial.suggest_categorical("model",["xgb","lgb","cat"])
    if m=="xgb": p=dict(model=m,n=trial.suggest_int("n",300,1300,step=100),lr=trial.suggest_float("lr",0.01,0.12,log=True),
        md=trial.suggest_int("md",3,9),ss=trial.suggest_float("ss",0.6,1.0),cs=trial.suggest_float("cs",0.5,1.0),
        mcw=trial.suggest_int("mcw",1,10),rl=trial.suggest_float("rl",0.0,6.0),ga=trial.suggest_float("ga",0.0,3.0))
    elif m=="lgb": p=dict(model=m,n=trial.suggest_int("n",400,1600,step=100),lr=trial.suggest_float("lr",0.01,0.12,log=True),
        nl=trial.suggest_int("nl",16,160),ss=trial.suggest_float("ss",0.6,1.0),cs=trial.suggest_float("cs",0.5,1.0),
        mcs=trial.suggest_int("mcs",5,60),rl=trial.suggest_float("rl",0.0,6.0))
    else: p=dict(model=m,it=trial.suggest_int("it",400,1200,step=100),lr=trial.suggest_float("lr",0.01,0.12,log=True),
        dp=trial.suggest_int("dp",4,8),l2=trial.suggest_float("l2",1.0,10.0))
    trial.set_user_attr("p",p)
    return average_precision_score((y==pi).astype(int), oof_of(p)[:,pi])

st=optuna.create_study(direction="maximize",sampler=optuna.samplers.TPESampler(seed=0,n_startup_trials=15))
st.optimize(objective,timeout=TIMEOUT)
bp=st.best_trial.user_attrs["p"]; oof=oof_of(bp)
yb=(y==pi).astype(int)
res=dict(tag=TAG,n=int(len(df)),classes=classes,trials=len(st.trials),params=bp,
    planet_pr_auc=round(average_precision_score(yb,oof[:,pi]),4),
    planet_roc_auc=round(roc_auc_score(yb,oof[:,pi]),4),
    macro_ovr_roc=round(roc_auc_score(y,oof,multi_class="ovr",average="macro"),4),
    macro_f1=round(f1_score(y,oof.argmax(1),average="macro"),4))
# binary planet vs FP (Malik framing)
fp=classes.index("false_positive"); mask=np.isin(y,[pi,fp]); p2=oof[mask][:,pi]/(oof[mask][:,pi]+oof[mask][:,fp]+1e-9)
res["planet_vs_fp_roc"]=round(roc_auc_score((y[mask]==pi).astype(int),p2),4)
json.dump(res,open(f"data/KEP_{TAG}.json","w"),indent=2)
print(json.dumps(res,indent=2),flush=True)
