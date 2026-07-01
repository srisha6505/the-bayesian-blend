"""Generates dashboard/data.js (window.STARGAZE) from our real pipeline outputs:
aggregate metrics, class distribution, SOTA table, the full 7,943-star catalog with real
out-of-fold 4-class probabilities, and a few precomputed light curves for the object-detail view.
"""
import warnings; warnings.filterwarnings("ignore")
import os, json, numpy as np, pandas as pd
from sklearn.model_selection import StratifiedGroupKFold
import xgboost as xgb
os.makedirs("dashboard", exist_ok=True)

best=json.load(open("data/BEST_single.json")); FEATS=best["features"]; p=best["params"]
df=pd.read_parquet("data/feature_bank_single.parquet"); df=df[df.note==""].copy()
old=pd.read_parquet("dataset/features.parquet")[["survey","label","id","boxiness","shape","sec_sigma","sec_depth"]]
df=df.merge(old,on=["survey","label","id"],how="left")
bls=pd.read_parquet("data/stage1_bls.parquet")[["survey","id","sde","period","depth","duration"]].drop_duplicates(["survey","id"])
df["id"]=df.id.astype(str); bls["id"]=bls.id.astype(str)
df=df.merge(bls,on=["survey","id"],how="left",suffixes=("","_bls"))

classes=sorted(df.label.unique()); ci={c:i for i,c in enumerate(classes)}
y=df.label.map(ci).values; groups=(df.survey+"_"+df.id).values; X=df[FEATS].values
cnt=np.bincount(y); sw=np.array([len(y)/(len(classes)*cnt[v]) for v in y])
def mk(): return xgb.XGBClassifier(n_estimators=p["n"],learning_rate=p["lr"],max_depth=p["md"],
    subsample=p["ss"],colsample_bytree=p["cs"],min_child_weight=p["mcw"],reg_lambda=p["rl"],
    gamma=p["ga"],eval_metric="mlogloss",tree_method="hist")
oof=np.zeros((len(y),len(classes)))
for tr,te in StratifiedGroupKFold(5,shuffle=True,random_state=0).split(X,y,groups):
    m=mk(); m.fit(X[tr],y[tr],sample_weight=sw[tr]); oof[te]=m.predict_proba(X[te])
print("OOF computed")
pi=classes.index("planet")
short={"planet":"planet","false_positive":"false pos","eclipsing_binary":"ecl. binary","non_transiting":"non-transit"}

# ---- catalog ----
cat=[]
for k,(_,r) in enumerate(df.iterrows()):
    probs=oof[k]
    cat.append(dict(
        id=r.id, sv=r.survey, y=short[r.label], pred=short[classes[int(probs.argmax())]],
        pp=round(float(probs[pi]),3),
        P=round(float(r.get("period") or 0),3), dep=int((r.get("depth") or 0)*1e6),
        dur=round(float((r.get("duration") or 0)*24),2), sde=round(float(r.get("sde") or 0),1)))
cat.sort(key=lambda z:-z["pp"])

# ---- aggregate metrics ----
metrics=dict(
    stage1=dict(pr_auc=0.89, precision=0.94, recall_single=0.53, recall_full=0.945),
    stage2=dict(roc=0.919, macro=0.934, planet_fp=0.911, pr_auc=0.845, f1=0.770),
    xsurvey=dict(kep_to_tess_roc=0.855, kep_to_tess_pr=0.672),
    characterize=dict(period_within2pct=0.93, depth_corr=0.81))
# class distribution
dist={}
for (sv,lb),g in df.groupby(["survey","label"]): dist.setdefault(sv,{})[short[lb]]=int(len(g))
# confusion (row-normalized)
pred=oof.argmax(1); conf=np.zeros((4,4))
for a,b in zip(y,pred): conf[a,b]+=1
conf=(conf/conf.sum(1,keepdims=True)).round(3).tolist()
# feature importance
mi=mk(); mi.fit(X,y,sample_weight=sw)
imp=sorted(zip(FEATS,[round(float(v),4) for v in mi.feature_importances_]),key=lambda z:-z[1])[:12]

sota=[["Shallue 2018","Kepler DR24 TCEs","15,737","~4 yr","binary",0.988],
      ["Malik 2022","Kepler DR24 TCEs","15,737","~4 yr","binary",0.948],
      ["ExoMiner 2022","Kepler DR25 TCEs","30,609","~4 yr","binary",1.000],
      ["Ours (Stargaze)","Kepler+TESS+K2","7,943","~33 d","4-class",0.919]]

# ---- a few precomputed light curves for object detail ----
from astropy.timeseries import BoxLeastSquares
from stage2_features import flatten, DURS
PER=np.exp(np.linspace(np.log(0.5),np.log(20.0),4000))
def lc_for(kid):
    fp=f"data/lc_full/kepler_{kid}.parquet"
    if not os.path.exists(fp): return None
    d=pd.read_parquet(fp); t=d.time.to_numpy(float); f=d.flux.to_numpy(float)
    ok=np.isfinite(t)&np.isfinite(f); t,f=t[ok],f[ok]; f=f/np.nanmedian(f)
    ff=flatten(t,f); ok=np.isfinite(t)&np.isfinite(ff); t,ff=t[ok],ff[ok]; bt=t-t.min()
    bl=BoxLeastSquares(bt,ff).power(PER,DURS); pw=np.asarray(bl.power,float)
    i=int(np.nanargmax(pw)); P=float(bl.period[i]); t0=float(bl.transit_time[i])
    ph=((bt-t0+0.5*P)%P)/P-0.5
    def ds(a,n=800):
        idx=np.linspace(0,len(a)-1,min(n,len(a))).astype(int); return [round(float(v),5) for v in np.asarray(a)[idx]]
    m=np.abs(ph)<0.12
    return dict(P=round(P,4),
        raw_t=ds(bt), raw_f=ds(f), det_f=ds(ff),
        pg_p=[round(float(x),3) for x in bl.period[::4]], pg_pw=[round(float(x),2) for x in pw[::4]],
        ph=ds(ph[m]*P*24,600), phf=ds(ff[m],600))
lcs={}
for kid in ["3440118","6061773","5784777","4263293"]:
    r=lc_for(kid)
    if r: lcs[kid]=r
print("light curves for", list(lcs))

payload=dict(
    meta=dict(project="Project Stargaze", team="The Bayesian Blend", ps="PS-7",
              stars=len(df), candidates=int((oof[:,pi]>0.5).sum()),
              surveys=sorted(df.survey.unique().tolist()), updated="static build"),
    metrics=metrics, dist=dist, conf=dict(labels=[short[c] for c in classes], m=conf),
    importance=imp, sota=sota, features=FEATS, catalog=cat, lcs=lcs)
open("dashboard/data.js","w").write("window.STARGAZE="+json.dumps(payload,separators=(",",":"))+";")
print("wrote dashboard/data.js", os.path.getsize("dashboard/data.js")//1024,"KB | catalog", len(cat), "rows")
