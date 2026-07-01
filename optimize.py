"""Hyperparameter + model search to MAXIMISE planet-vs-rest PR-AUC on the feature bank.
Optuna TPE, persisted to SQLite (resumable, compaction-proof), bounded by TIMEOUT seconds
so it self-stops by the deadline. Writes BEST.json + leaderboard.csv after every trial.
No neural nets. Group-aware 5-fold CV (split by star).

FEATFILE=<feature parquet>  TAG=<single|multi|refined>  TIMEOUT=<seconds>
"""
import warnings; warnings.filterwarnings("ignore")
import os,json,time,numpy as np,pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import average_precision_score, f1_score
import xgboost as xgb, lightgbm as lgb
from catboost import CatBoostClassifier
import optuna
optuna.logging.set_verbosity(optuna.logging.WARNING)

FILE=os.environ.get("FEATFILE","data/feature_bank.parquet")
TAG=os.environ.get("TAG","single")
TIMEOUT=int(os.environ.get("TIMEOUT","3600"))
BEST=f"data/BEST_{TAG}.json"; BOARD=f"data/leaderboard_{TAG}.csv"

df=pd.read_parquet(FILE); df=df[df.note==""].copy()
old=pd.read_parquet("dataset/features.parquet")[["survey","label","id","boxiness","shape","sec_sigma","sec_depth"]]
df=df.merge(old,on=["survey","label","id"],how="left")
DROP={"survey","label","id","note","n_pts","refined_P","bls_P"}
FEATURES=[c for c in df.columns if c not in DROP and df[c].dtype.kind in "fi"]
classes=sorted(df.label.unique())
if "planet" not in classes:
    print(f"[{TAG}] ABORT: no 'planet' class in {FILE} (n={len(df)}, classes={classes})",flush=True); raise SystemExit(0)
pi=classes.index("planet")
y=df.label.map({c:i for i,c in enumerate(classes)}).values
groups=(df.survey.astype(str)+"_"+df.id.astype(str)).values
X=df[FEATURES].values
cnt=np.bincount(y); sw=np.array([len(y)/(len(classes)*cnt[v]) for v in y])
folds=list(StratifiedGroupKFold(5,shuffle=True,random_state=0).split(X,y,groups))
print(f"[{TAG}] n={len(df)} features={len(FEATURES)} classes={classes} TIMEOUT={TIMEOUT}s",flush=True)

def evaluate(make):
    oof=np.zeros((len(y),len(classes)))
    for tr,te in folds:
        m=make();
        try: m.fit(X[tr],y[tr],sample_weight=sw[tr])
        except TypeError: m.fit(X[tr],y[tr])
        oof[te]=m.predict_proba(X[te])
    ap=average_precision_score((y==pi).astype(int),oof[:,pi])
    f1=f1_score(y,oof.argmax(1),average="macro")
    return ap,f1

def objective(trial):
    mdl=trial.suggest_categorical("model",["xgb","lgb","cat"])
    if mdl=="xgb":
        p=dict(n_estimators=trial.suggest_int("n",300,1300,step=100),
               learning_rate=trial.suggest_float("lr",0.01,0.12,log=True),
               max_depth=trial.suggest_int("md",3,9),
               subsample=trial.suggest_float("ss",0.6,1.0),
               colsample_bytree=trial.suggest_float("cs",0.5,1.0),
               min_child_weight=trial.suggest_int("mcw",1,10),
               reg_lambda=trial.suggest_float("rl",0.0,6.0),
               gamma=trial.suggest_float("ga",0.0,3.0))
        make=lambda:xgb.XGBClassifier(**p,eval_metric="mlogloss",tree_method="hist")
    elif mdl=="lgb":
        p=dict(n_estimators=trial.suggest_int("n",400,1600,step=100),
               learning_rate=trial.suggest_float("lr",0.01,0.12,log=True),
               num_leaves=trial.suggest_int("nl",16,160),
               subsample=trial.suggest_float("ss",0.6,1.0),
               colsample_bytree=trial.suggest_float("cs",0.5,1.0),
               min_child_samples=trial.suggest_int("mcs",5,60),
               reg_lambda=trial.suggest_float("rl",0.0,6.0))
        make=lambda:lgb.LGBMClassifier(**p,verbose=-1)
    else:
        p=dict(iterations=trial.suggest_int("it",400,1200,step=100),
               learning_rate=trial.suggest_float("lr",0.01,0.12,log=True),
               depth=trial.suggest_int("dp",4,8),
               l2_leaf_reg=trial.suggest_float("l2",1.0,10.0))
        make=lambda:CatBoostClassifier(**p,loss_function="MultiClass",verbose=0,allow_writing_files=False)
    ap,f1=evaluate(make)
    trial.set_user_attr("macro_f1",f1)
    return ap

def cb(study,trial):
    b=study.best_trial
    json.dump({"tag":TAG,"planet_pr_auc":round(b.value,4),
               "macro_f1":round(b.user_attrs.get("macro_f1",0),4),
               "n_trials":len(study.trials),"params":b.params,
               "features":FEATURES,"n":int(len(df))},
              open(BEST,"w"),indent=2)
    hdr=not os.path.exists(BOARD)
    with open(BOARD,"a") as fh:
        if hdr: fh.write("trial,model,pr_auc,macro_f1\n")
        fh.write(f"{trial.number},{trial.params.get('model')},{trial.value:.4f},{trial.user_attrs.get('macro_f1',0):.4f}\n")

if __name__=="__main__":
    st=optuna.create_study(direction="maximize",study_name=f"ps7_{TAG}",
        storage=f"sqlite:///data/optuna_{TAG}.db",load_if_exists=True,
        sampler=optuna.samplers.TPESampler(seed=0,n_startup_trials=20))
    st.optimize(objective,timeout=TIMEOUT,callbacks=[cb],show_progress_bar=False)
    b=st.best_trial
    print(f"[{TAG}] DONE {len(st.trials)} trials | BEST planet PR-AUC {b.value:.4f} "
          f"macro-F1 {b.user_attrs.get('macro_f1',0):.4f} | {b.params}",flush=True)
