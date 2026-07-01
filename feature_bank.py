"""RESEARCH-BACKED feature bank (no neural nets). Extends the strong features with the
families the vetting literature uses (Malik 2022 tsfresh-style; Kepler Robovetter modshift;
periodogram diagnostics; model-comparison shape). Computed from raw light curves.

DATA STAGE: this is the extraction / compression step of the pipeline. Input is a raw light
curve (roughly 1 to 5 MB per star, fetched from MAST / AWS S3 stpubdata, not stored in the
repo). Output is one ~1 KB row of 28 numeric features per star. The published dataset
(bayesian_blend_dataset.parquet, a GitHub Release asset) is the accumulated output of THIS
stage across 7,943 stars, which is why it is a few MB and not gigabytes of raw photometry.

SOURCE=cache -> single-quarter FITS cache (like stage2_features.py)
SOURCE=full  -> multi-sector stitched parquets in data/lc_full/
OUT=<parquet>  WORKERS=8
"""
import warnings; warnings.filterwarnings("ignore")
import os,glob,time,numpy as np,polars as pl,pandas as pd
from concurrent.futures import ProcessPoolExecutor, as_completed
from astropy.timeseries import BoxLeastSquares
from stage2_features import (read_lc, flatten, strong_features, build_index, load_periods,
                             digits, DURS)
SOURCE=os.environ.get("SOURCE","cache")
WORKERS=int(os.environ.get("WORKERS","8"))
OUT=os.environ.get("OUT","data/feature_bank.parquet")
PMAX=float(os.environ.get("PMAX","20.0"))
PERIODS=np.exp(np.linspace(np.log(0.5),np.log(PMAX),6000))

def binned_fold(t,f,P,t0_phase,nb=201):
    ph=(((t/P - t0_phase + 0.5)%1.0))           # 0..1, transit near 0.5
    edges=np.linspace(0,1,nb+1); idx=np.clip(np.digitize(ph,edges)-1,0,nb-1)
    b=np.full(nb,np.nan)
    for i in range(nb):
        m=idx==i
        if m.any(): b[i]=np.median(f[m])
    # fill gaps
    good=np.isfinite(b)
    if good.sum()<10: return None
    b=np.interp(np.arange(nb),np.arange(nb)[good],b[good]); return b

def entropy_of(x,nbins=10):
    x=x[np.isfinite(x)]
    if len(x)<5: return 0.0
    h,_=np.histogram(x,bins=nbins); p=h/max(h.sum(),1); p=p[p>0]
    return float(-(p*np.log(p)).sum())

def new_feats(t,f,P,dur,power):
    out={}
    # periodogram diagnostics
    pw=np.asarray(power,float); pw=pw[np.isfinite(pw)]
    if len(pw)>10:
        med=np.median(pw); sd=pw.std()+1e-9; peak=pw.max()
        out["sde"]=float((peak-med)/sd)
        srt=np.sort(pw)[::-1]; out["peak_ratio"]=float(srt[0]/(srt[max(1,len(srt)//200)]+1e-9))
    else: out["sde"]=0.0; out["peak_ratio"]=1.0
    # fold
    ph0=((t/P)%1.0); nb=200; e=np.linspace(0,1,nb+1); ix=np.digitize(ph0,e)-1
    bm=np.array([np.median(f[ix==i]) if np.any(ix==i) else np.nan for i in range(nb)])
    c=0.5*(e[:-1]+e[1:]); t0_phase=c[np.nanargmin(bm)]
    b=binned_fold(t,f,P,t0_phase,201)
    if b is None: return {**out, **{k:0.0 for k in
        ["binned_entropy","fft_ratio","autocorr_p","cid_ce","c3","n_peaks",
         "mod_sec_sig","mod_ter_sig","mod_pos_sig","sine_chi2_ratio","pt_snr_std"]}}
    base=np.median(b); resid=b-base; rs=1.4826*np.median(np.abs(resid-np.median(resid)))+1e-9
    # tsfresh-style on binned curve
    out["binned_entropy"]=entropy_of(b)
    fftp=np.abs(np.fft.rfft(b-base))**2; fftp[0]=0
    out["fft_ratio"]=float(fftp.max()/(fftp.sum()+1e-9))            # high -> sinusoidal (EB/variable)
    d=b-base; out["cid_ce"]=float(np.sqrt(np.sum(np.diff(d)**2)))   # complexity
    out["c3"]=float(np.mean(d[:-2]*d[1:-1]*d[2:])) if len(d)>3 else 0.0
    ac=np.correlate(d,d,"full"); ac=ac[ac.size//2:]; ac/= (ac[0]+1e-9)
    out["autocorr_p"]=float(ac[min(len(ac)-1,50)])
    # n_peaks: significant dips
    dips=resid< -3*rs; out["n_peaks"]=int(np.sum(np.diff(dips.astype(int))==1))
    # modshift: primary at centre (phase 0.5 bin ~100), secondary/tertiary/positive
    centre=100; prim=np.argmin(b)
    win=8; mask=np.ones(201,bool)
    for j in range(max(0,prim-win),min(201,prim+win)): mask[j]=False
    sec_i=np.argmin(np.where(mask,b,np.inf)); sec_d=base-b[sec_i]
    out["mod_sec_sig"]=float(sec_d/rs)
    mask2=mask.copy()
    for j in range(max(0,sec_i-win),min(201,sec_i+win)): mask2[j]=False
    ter_i=np.argmin(np.where(mask2,b,np.inf)); out["mod_ter_sig"]=float((base-b[ter_i])/rs)
    pos_d=np.max(b)-base; out["mod_pos_sig"]=float(pos_d/rs)
    # sine vs box: fit single sine at P over the folded curve, residual ratio
    x=np.linspace(0,2*np.pi,201); A=np.c_[np.sin(x),np.cos(x),np.ones(201)]
    coef,_,_,_=np.linalg.lstsq(A,b,rcond=None); sine_resid=np.sum((b-A@coef)**2)
    box_resid=np.sum(resid**2)+1e-9
    out["sine_chi2_ratio"]=float(sine_resid/box_resid)             # <1 -> sinusoidal fits better -> EB
    # per-transit SNR spread
    epoch=np.round(t/P - t0_phase).astype(int); full=np.abs((((t/P-t0_phase+0.5)%1.0)-0.5)*P)<dur
    depths=[base-np.median(f[full&(epoch==ep)]) for ep in np.unique(epoch[full]) if (full&(epoch==ep)).sum()>=3]
    out["pt_snr_std"]=float(np.std(depths)/(np.mean(depths)+1e-9)) if len(depths)>=2 else 0.0
    return out

def work(args):
    survey,label,ident,paths=args
    try:
        if SOURCE=="full":
            d=pd.read_parquet(paths); t=d["time"].to_numpy(float); f=d["flux"].to_numpy(float)
            ok=np.isfinite(t)&np.isfinite(f); t,f=t[ok],f[ok]; f=f/np.nanmedian(f)
        else:
            t,f=read_lc(paths)
            if t is None: return dict(survey=survey,label=label,id=ident,note="no_data")
        if len(t)<200: return dict(survey=survey,label=label,id=ident,note="short")
        f=flatten(t,f); ok=np.isfinite(t)&np.isfinite(f); t,f=t[ok],f[ok]; bt=t-t.min()
        bl=BoxLeastSquares(bt,f).power(PERIODS,DURS); pw=np.asarray(bl.power,float)
        i=int(np.nanargmax(pw)); P=float(bl.period[i]); dur=float(bl.duration[i])
        sf=strong_features(bt,f,P,dur); nf=new_feats(bt,f,P,dur,pw)
        return dict(survey=survey,label=label,id=ident,note="",**sf,**nf)
    except Exception as e:
        return dict(survey=survey,label=label,id=ident,note=str(e)[:40])

if __name__=="__main__":
    LABELS=os.environ.get("LABELS","dataset/features.parquet")
    feat=pl.read_parquet(LABELS).select(["survey","label","id"])
    jobs=[]
    if SOURCE=="full":
        lab={f"{s}_{i}":(s,l,i) for s,l,i in feat.iter_rows()}
        for fp in glob.glob("data/lc_full/*.parquet"):
            k=os.path.basename(fp)[:-8]
            if k in lab: s,l,i=lab[k]; jobs.append((s,l,i,fp))
    else:
        idx=build_index()
        for s,l,i in feat.iter_rows():
            k=digits(i)
            if k in idx[s]: jobs.append((s,l,i,idx[s][k]))
    LIMIT=os.environ.get("LIMIT")
    if LIMIT: jobs=jobs[:int(LIMIT)]
    print(f"SOURCE={SOURCE} {len(jobs)} stars -> feature bank on {WORKERS} workers",flush=True)
    rows=[]; t0=time.time()
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        for k,fu in enumerate(as_completed([ex.submit(work,j) for j in jobs]),1):
            rows.append(fu.result())
            if k%500==0 or k==len(jobs): print(f"[{k}/{len(jobs)}] {int(time.time()-t0)}s",flush=True); pl.DataFrame(rows).write_parquet(OUT)
    pl.DataFrame(rows).write_parquet(OUT)
    ok=sum(1 for r in rows if r.get("note")=="")
    print(f"DONE {ok}/{len(rows)} ok -> {OUT}",flush=True)
