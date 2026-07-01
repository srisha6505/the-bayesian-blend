"""Objectives 4 and 5 of PS-7: CHARACTERIZATION and SIGNIFICANCE, validated against catalog truth.
For every star we detected as a planet, compare our Stage-1 recovered parameters (period, depth,
duration) to the published KOI/TOI values, and report detection significance (SDE) against the
standard 7.1-sigma expectation. Writes data/characterization.json + figures/characterize_*.png.
No neural nets. Truth: KOI (Kepler), TOI (TESS).
"""
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, polars as pl, json, csv
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"figure.dpi":120,"font.size":10})

rec = pl.read_parquet("data/stage1_bls.parquet").filter(pl.col("note")=="").to_pandas()
rec_pl = rec[rec.label=="planet"].copy()
rec_pl["id"] = rec_pl["id"].astype(str)

# ---------- TRUTH TABLES ----------
# Kepler KOI: period(d), duration(hr), depth(ppm)
koi = pd.read_csv("data/catalogs/kepler_koi.csv", low_memory=False)
koi = koi[koi.koi_disposition=="CONFIRMED"][["kepid","koi_period","koi_duration","koi_depth"]].dropna(subset=["koi_period"])
koi["kepid"] = koi["kepid"].astype(int).astype(str)
koi_by = {k:g for k,g in koi.groupby("kepid")}

# TESS TOI: Period(d), Duration(hr), Depth(mmag)->fractional
toi = pd.read_csv("data/catalogs/toi.csv", low_memory=False)
toi = toi.rename(columns={"TIC ID":"tic","Period (days)":"P","Duration (hours)":"dur_hr","Depth (mmag)":"depth_mmag"})
toi = toi[["tic","P","dur_hr","depth_mmag"]].dropna(subset=["P"])
toi["tic"] = toi["tic"].astype(str)
toi["depth_frac"] = 1 - 10**(-toi["depth_mmag"]/1000/2.5)   # mmag -> fractional flux drop
toi_by = {k:g for k,g in toi.groupby("tic")}

def alias_ok(pr, pt, tol=0.03):
    if pt<=0 or pr<=0: return False
    r = pr/pt
    for f in (1,2,0.5,3,1/3,4,0.25):
        if abs(r-f)/f < tol: return True
    return False

rows=[]
for _,r in rec_pl.iterrows():
    surv, sid = r["survey"], r["id"]
    Pr, Dr, dur_r = r["period"], r["depth"], r["duration"]*24.0   # recovered: days, frac, hours
    g=None; Pt=Dt=durt=np.nan
    if surv=="kepler" and sid in koi_by:
        g=koi_by[sid]; # pick KOI whose period best matches recovered
        j=(np.abs(np.log(g.koi_period.values/Pr))).argmin()
        Pt=g.koi_period.values[j]; durt=g.koi_duration.values[j]; Dt=g.koi_depth.values[j]/1e6
    elif surv=="tess" and sid in toi_by:
        g=toi_by[sid]
        j=(np.abs(np.log(g.P.values/Pr))).argmin()
        Pt=g.P.values[j]; durt=g.dur_hr.values[j]; Dt=g.depth_frac.values[j]
    if np.isfinite(Pt):
        rows.append(dict(survey=surv,id=sid,sde=r["sde"],
            P_rec=Pr,P_true=Pt,dep_rec=Dr,dep_true=Dt,dur_rec=dur_r,dur_true=durt,
            P_ok=alias_ok(Pr,Pt)))
m=pd.DataFrame(rows)
print(f"matched planets to truth: {len(m)}  (kepler {sum(m.survey=='kepler')}, tess {sum(m.survey=='tess')})",flush=True)

def frac_err(a,b):
    x=np.abs(a-b)/np.abs(b); return x[np.isfinite(x)]

res={}
# ---- PERIOD ----
res["period"]=dict(
    n=int(len(m)),
    recovered_within_2pct_incl_alias=round(float(m.P_ok.mean()),3),
    exact_within_2pct=round(float((frac_err(m.P_rec.values,m.P_true.values)<0.02).mean()),3),
    median_frac_err=round(float(np.median(frac_err(m.P_rec.values,m.P_true.values))),3))
# among confidently detected (SDE>=7.1)
det=m[m.sde>=7.1]
res["period"]["recovered_within_2pct_among_SDE>=7.1"]=round(float(det.P_ok.mean()),3) if len(det) else None
res["period"]["n_SDE>=7.1"]=int(len(det))

# ---- DEPTH ----
fe=frac_err(m.dep_rec.values,m.dep_true.values)
lr=np.log10(np.clip(m.dep_rec.values,1e-6,None)); lt=np.log10(np.clip(m.dep_true.values,1e-6,None))
fin=np.isfinite(lr)&np.isfinite(lt)
res["depth"]=dict(median_frac_err=round(float(np.median(fe)),3),
    within_30pct=round(float((fe<0.30).mean()),3),
    corr_log=round(float(np.corrcoef(lr[fin],lt[fin])[0,1]),3))
# ---- DURATION (coarse BLS grid; report with caveat) ----
fd=frac_err(m.dur_rec.values,m.dur_true.values)
res["duration"]=dict(median_frac_err=round(float(np.median(fd)),3),
    within_30pct=round(float((fd<0.30).mean()),3),
    note="BLS duration grid is coarse (6 values 1-7.2h); refine per-star for finer estimate")
# ---- SIGNIFICANCE ----
allrec=pl.read_parquet("data/stage1_bls.parquet").filter(pl.col("note")=="").to_pandas()
sig={}
for lab in ["planet","eclipsing_binary","false_positive","non_transiting"]:
    s=allrec[allrec.label==lab]["sde"].values; s=s[np.isfinite(s)]
    sig[lab]={"median_SDE":round(float(np.median(s)),2),
              "frac_above_7.1sigma":round(float((s>=7.1).mean()),3), "n":int(len(s))}
res["significance"]=dict(threshold="7.1 sigma (Kepler/TESS standard)", by_class=sig)

json.dump(res,open("data/characterization.json","w"),indent=2)
print(json.dumps(res,indent=2),flush=True)

# ---------- FIGURES ----------
fig,ax=plt.subplots(1,2,figsize=(11,4.2))
c={"kepler":"#5bc0de","tess":"#d9534f"}
for s in ["kepler","tess"]:
    d=m[m.survey==s]
    ax[0].scatter(d.P_true,d.P_rec,s=8,alpha=0.5,c=c[s],label=f"{s} (n={len(d)})")
lim=[m.P_true.min()*0.8,m.P_true.max()*1.2]
ax[0].plot(lim,lim,"k--",lw=0.8); ax[0].set_xscale("log");ax[0].set_yscale("log")
ax[0].set(xlabel="catalog period (days)",ylabel="recovered period (days)",title="Period recovery")
ax[0].legend(fontsize=8)
for s in ["kepler","tess"]:
    d=m[m.survey==s]
    ax[1].scatter(d.dep_true*1e6,d.dep_rec*1e6,s=8,alpha=0.5,c=c[s])
lim2=[10,2e5]; ax[1].plot(lim2,lim2,"k--",lw=0.8); ax[1].set_xscale("log");ax[1].set_yscale("log")
ax[1].set(xlabel="catalog depth (ppm)",ylabel="recovered depth (ppm)",title="Depth recovery")
plt.tight_layout(); plt.savefig("figures/characterize_recovery.png"); print("saved figures/characterize_recovery.png")
