"""Score the full-data BLS Stage 1 run. polars for wrangling, sklearn for metrics.

Same logic as stage1_score.py but on ALL stars (data/stage1_bls.parquet):
positive = real periodic dip present (planet / eclipsing_binary / false_positive),
negative = non_transiting. Threshold calibrated on train, reported on held-out test.
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, polars as pl, csv, re
from sklearn.metrics import roc_auc_score, average_precision_score, confusion_matrix

df=pl.read_parquet("data/stage1_bls.parquet")
n0=df.height
df=df.filter(pl.col("sde").is_finite())
df=df.with_columns([(pl.col("label")!="non_transiting").cast(pl.Int8).alias("pos")])
print(f"usable {df.height}/{n0} stars (dropped {n0-df.height} no-data)")

print("\nSDE distribution by class:")
print(df.group_by("label").agg(
    pl.len().alias("n"),
    pl.col("sde").quantile(0.25).round(2).alias("q25"),
    pl.col("sde").median().round(2).alias("median"),
    pl.col("sde").quantile(0.75).round(2).alias("q75"),
).sort("median"))

# ---- catalog periods for recovery ----
def fnum(x):
    try: return float(x)
    except: return np.nan
def dg(x): return str(int(re.sub(r"\D","",str(x)))) if re.sub(r"\D","",str(x)) else ""
per={"kepler":{},"tess":{},"k2":{}}
for r in csv.DictReader(open("data/catalogs/kepler_koi.csv")):
    p=fnum(r.get("koi_period"))
    if r["kepid"].strip() and not np.isnan(p): per["kepler"][r["kepid"].strip()]=p
for r in csv.DictReader(open("data/catalogs/toi.csv")):
    p=fnum(r.get("Period (days)"))
    if r["TIC ID"].strip() and not np.isnan(p): per["tess"][dg(r["TIC ID"])]=p
for r in csv.DictReader(open("data/catalogs/k2pandc.csv")):
    p=fnum(r.get("pl_orbper")); h=r.get("epic_hostname","").strip()
    if h and not np.isnan(p): per["k2"][dg(h)]=p
def recov(survey,ident,Pf):
    Pt=per[survey].get(dg(ident),np.nan)
    if not (Pt and Pf and np.isfinite(Pt) and np.isfinite(Pf)): return None
    for k in (1,2,0.5,3,1/3.0):
        if abs(Pf-Pt*k)/(Pt*k)<0.02: return True
    return False

pdf=df.to_pandas()
pdf["recovered"]=[recov(s,i,p) for s,i,p in zip(pdf.survey,pdf.id,pdf.period)]

# ---- stratified 60/20/20 ----
rng=np.random.RandomState(11); pdf["u"]=rng.rand(len(pdf))
pdf["split"]=np.where(pdf.u<0.6,"train",np.where(pdf.u<0.8,"val","test"))
tr,va,te=[pdf[pdf.split==s] for s in ("train","val","test")]

grid=np.linspace(pdf.sde.min(),pdf.sde.max(),600)
def youden(d,thr):
    pred=(d.sde>=thr).astype(int)
    tp=((pred==1)&(d.pos==1)).sum(); fn=((pred==0)&(d.pos==1)).sum()
    tn=((pred==0)&(d.pos==0)).sum(); fp=((pred==1)&(d.pos==0)).sum()
    return tp/max(1,tp+fn) - fp/max(1,fp+tn)
thr=float(grid[int(np.argmax([youden(tr,t) for t in grid]))])
print(f"\nchosen SDE threshold (Youden J on train): {thr:.2f}")

def report(name,d,thr):
    pred=(d.sde>=thr).astype(int); y=d.pos.values
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    prec=tp/max(1,tp+fp); rec=tp/max(1,tp+fn); spec=tn/max(1,tn+fp)
    f1=2*prec*rec/max(1e-9,prec+rec)
    roc=roc_auc_score(y,d.sde); pr=average_precision_score(y,d.sde)
    print(f"\n[{name}] n={len(d)}  ROC-AUC={roc:.3f}  PR-AUC={pr:.3f}")
    print(f"  at SDE>={thr:.1f}: precision={prec:.3f} recall={rec:.3f} specificity={spec:.3f} F1={f1:.3f}")
    print(f"  confusion [tn fp / fn tp] = [{tn} {fp} / {fn} {tp}]")
for nm,d in [("VAL",va),("TEST",te)]: report(nm,d,thr)

rec=pdf[(pdf.pos==1)&pdf.recovered.notna()].copy(); rec["recovered"]=rec["recovered"].astype(bool)
if len(rec):
    print(f"\nperiod recovery (real-transit, within 2% incl aliases): {rec.recovered.mean():.1%} (n={len(rec)})")
    print(rec.groupby("label")["recovered"].mean().round(3).to_string())
    hi=rec[rec.sde>=thr]
    if len(hi): print(f"among DETECTED (SDE>={thr:.1f}): {hi.recovered.mean():.1%} (n={len(hi)})")

# save scored table + per-class hist data for the figure
pdf.to_parquet("data/stage1_bls_scored.parquet")
print("\nsaved data/stage1_bls_scored.parquet")
