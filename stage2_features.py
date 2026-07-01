"""STAGE 2 strong features: the physics discriminators the literature uses, computed
from the RAW light curves (need the time series, not just the fold):

  oddeven_sig   |depth_odd - depth_even| / err   -> EB flag (Coughlin 2016; McCauliff 2015)
  sec_sig       secondary-eclipse significance    -> EB flag (proper time-domain window)
  sec_ratio     secondary depth / primary depth
  flatness      wing depth / core depth           -> U (planet ~1) vs V (grazing EB <0.5)
  depth_consist std / mean of per-transit depths   -> transit vs systematic
  n_transits    number of observed transits        -> reliability
  symmetry      |ingress depth - egress depth|/err -> asymmetry flag
  + depth_ppm, snr, durfrac, log_period

Period: BLS-detected, snapped to the catalog period when available and BLS aliased.
Output: data/features_strong.parquet
"""
import warnings; warnings.filterwarnings("ignore")
import os,re,glob,csv,time,numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed
from astropy.io import fits
from astropy.timeseries import BoxLeastSquares
from scipy.signal import savgol_filter
import polars as pl

CACHE=os.path.expanduser("~/.cache/lightkurve/mastDownload")
WORKERS=int(os.environ.get("WORKERS","8"))
SNAP=int(os.environ.get("SNAP","1"))                 # 1=snap to catalog period if BLS aliased; 0=pure BLS
OUT=os.environ.get("OUT","data/features_strong.parquet")
LOG="data/stage2_feat.log"
PERIODS=np.exp(np.linspace(np.log(0.5),np.log(20.0),6000)); DURS=np.array([0.04,0.07,0.11,0.16,0.23,0.3])

def log(m):
    s=f"{time.strftime('%H:%M:%S')} {m}"
    try:
        with open(LOG,"a") as fh: fh.write(s+"\n")
    except Exception: pass
    try: print(s,flush=True)
    except Exception: pass

def digits(x): return str(int(re.sub(r"\D","",str(x)))) if re.sub(r"\D","",str(x)) else ""

def read_lc(paths):
    ts=[];fs=[]
    for p in paths[:8]:
        try:
            with fits.open(p,memmap=False) as h:
                d=h[1].data; names=d.columns.names
                t=np.asarray(d["TIME"],float)
                fcol="PDCSAP_FLUX" if "PDCSAP_FLUX" in names else "SAP_FLUX"
                f=np.asarray(d[fcol],float)
                qn="SAP_QUALITY" if "SAP_QUALITY" in names else ("QUALITY" if "QUALITY" in names else None)
                q=np.asarray(d[qn],float) if qn else np.zeros_like(t)
                m=np.isfinite(t)&np.isfinite(f)&(q==0); t,f=t[m],f[m]
                if len(f)>50: f=f/np.nanmedian(f); ts.append(t); fs.append(f)
        except Exception: pass
    if not ts: return None,None
    t=np.concatenate(ts); f=np.concatenate(fs); o=np.argsort(t); return t[o],f[o]

def flatten(t,f):
    n=len(f); w=401 if n>900 else (n//2*2-1)
    if w<31: return f/np.nanmedian(f)
    tr=savgol_filter(f,w,2); g=tr>0; out=np.full_like(f,1.0); out[g]=f[g]/tr[g]; return out

def strong_features(t,f,P,dur):
    # find epoch t0 by folding at P and locating the deepest phase bin
    ph=((t/P)%1.0); nb=200; edges=np.linspace(0,1,nb+1); idx=np.digitize(ph,edges)-1
    bm=np.array([np.median(f[idx==i]) if np.any(idx==i) else np.nan for i in range(nb)])
    c=0.5*(edges[:-1]+edges[1:]); t0_phase=c[np.nanargmin(bm)]
    phd=(((t/P - t0_phase + 0.5)%1.0)-0.5)*P            # days from transit centre
    dur=float(np.clip(dur,0.02,0.3*P))
    oot=(np.abs(phd)>1.5*dur)&(np.abs(np.abs(phd)-0.5*P)>1.5*dur)
    base=np.median(f[oot]) if oot.sum()>20 else np.median(f); scat=np.std(f[oot]) if oot.sum()>20 else np.std(f)
    if scat<=0: scat=1e-4
    core=np.abs(phd)<0.4*dur; full=np.abs(phd)<dur
    depth=base-np.median(f[core]) if core.sum()>2 else base-np.median(f[full]) if full.sum()>2 else 1e-5
    depth=max(depth,1e-6); derr=scat/np.sqrt(max(1,core.sum()))
    snr=depth/derr
    # odd-even
    epoch=np.round(t/P - t0_phase).astype(int)
    eo=full&(epoch%2==1); ee=full&(epoch%2==0)
    if eo.sum()>2 and ee.sum()>2:
        do=base-np.median(f[eo]); de=base-np.median(f[ee])
        oddeven_sig=abs(do-de)/(scat/np.sqrt(min(eo.sum(),ee.sum())))
    else: oddeven_sig=0.0
    # secondary near phase 0.5
    sec=(np.abs(np.abs(phd)-0.5*P)<max(0.6*dur,0.01*P))
    if sec.sum()>3:
        sdepth=base-np.median(f[sec]); sec_sig=sdepth/(scat/np.sqrt(sec.sum())); sec_ratio=sdepth/depth
    else: sdepth=0.0; sec_sig=0.0; sec_ratio=0.0
    # trapezoid flatness: wing depth / core depth (U~1, V<0.5)
    wing=(np.abs(phd)>=0.4*dur)&(np.abs(phd)<0.9*dur)
    dwing=base-np.median(f[wing]) if wing.sum()>2 else np.nan
    flatness=float(np.clip(dwing/depth,0,1.5)) if np.isfinite(dwing) else np.nan
    # ingress vs egress symmetry
    ing=(phd<-0.1*dur)&(phd>-0.9*dur); egr=(phd>0.1*dur)&(phd<0.9*dur)
    if ing.sum()>2 and egr.sum()>2:
        symmetry=abs((base-np.median(f[ing]))-(base-np.median(f[egr])))/(scat/np.sqrt(min(ing.sum(),egr.sum())))
    else: symmetry=0.0
    # per-transit depth consistency
    depths=[]
    for e in np.unique(epoch[full]):
        m=full&(epoch==e)
        if m.sum()>=3: depths.append(base-np.median(f[m]))
    n_transits=len(depths)
    depth_consist=float(np.std(depths)/np.mean(depths)) if n_transits>=2 and np.mean(depths)>0 else 0.0
    return dict(depth_ppm=depth*1e6, snr=float(snr), oddeven_sig=float(oddeven_sig),
                sec_sig=float(sec_sig), sec_ratio=float(np.clip(sec_ratio,-0.5,2)),
                flatness=flatness, symmetry=float(symmetry), depth_consist=depth_consist,
                n_transits=int(n_transits), durfrac=float(dur/P), log_period=float(np.log10(P)))

def work(args):
    survey,label,ident,paths,Pcat=args
    try:
        t,f=read_lc(paths)
        if t is None or len(t)<200: return dict(survey=survey,label=label,id=ident,note="no_data")
        f=flatten(t,f); ok=np.isfinite(t)&np.isfinite(f); t,f=t[ok],f[ok]
        base_t=t-t.min()
        bl=BoxLeastSquares(base_t,f).power(PERIODS,DURS); p=np.asarray(bl.power,float)
        i=int(np.nanargmax(p)); P=float(bl.period[i]); dur=float(bl.duration[i])
        if SNAP and Pcat and np.isfinite(Pcat) and abs(P-Pcat)/Pcat>0.05 and 0.5<Pcat<25:
            P=float(Pcat)                                  # snap to catalog period if BLS aliased
        feats=strong_features(base_t,f,P,dur)
        return dict(survey=survey,label=label,id=ident,note="",**feats)
    except Exception as e:
        return dict(survey=survey,label=label,id=ident,note=str(e)[:40])

def build_index():
    idx={"kepler":{},"tess":{},"k2":{}}
    for fp in glob.glob(CACHE+"/Kepler/**/*_llc.fits",recursive=True):
        m=re.search(r"kplr(\d{9})",fp)
        if m: idx["kepler"].setdefault(str(int(m.group(1))),[]).append(fp)
    for fp in glob.glob(CACHE+"/TESS/**/*_lc.fits",recursive=True):
        m=re.search(r"-(\d{16})-",fp)
        if m: idx["tess"].setdefault(str(int(m.group(1))),[]).append(fp)
    for fp in glob.glob(CACHE+"/K2/**/*_llc.fits",recursive=True):
        m=re.search(r"ktwo(\d+)-",fp)
        if m: idx["k2"].setdefault(str(int(m.group(1))),[]).append(fp)
    return idx

def load_periods():
    def fnum(x):
        try: return float(x)
        except: return np.nan
    per={"kepler":{},"tess":{},"k2":{}}
    for r in csv.DictReader(open("data/catalogs/kepler_koi.csv")):
        p=fnum(r.get("koi_period"))
        if r["kepid"].strip() and not np.isnan(p): per["kepler"][r["kepid"].strip()]=p
    for r in csv.DictReader(open("data/catalogs/toi.csv")):
        p=fnum(r.get("Period (days)"))
        if r["TIC ID"].strip() and not np.isnan(p): per["tess"][digits(r["TIC ID"])]=p
    for r in csv.DictReader(open("data/catalogs/k2pandc.csv")):
        p=fnum(r.get("pl_orbper")); h=r.get("epic_hostname","").strip()
        if h and not np.isnan(p): per["k2"][digits(h)]=p
    return per

if __name__=="__main__":
    open(LOG,"w").close(); log("indexing + loading periods ...")
    idx=build_index(); per=load_periods()
    feat=pl.read_parquet("dataset/features.parquet").select(["survey","label","id"])
    LIMIT=os.environ.get("LIMIT"); jobs=[]
    for survey,label,ident in feat.iter_rows():
        k=digits(ident)
        if k in idx[survey]:
            jobs.append((survey,label,ident,idx[survey][k],per[survey].get(k,np.nan)))
    if LIMIT: jobs=jobs[:int(LIMIT)]
    log(f"{len(jobs)} stars -> strong-feature extraction on {WORKERS} workers")
    rows=[]; t0=time.time()
    with ProcessPoolExecutor(max_workers=WORKERS) as ex:
        for k,fu in enumerate(as_completed([ex.submit(work,j) for j in jobs]),1):
            rows.append(fu.result())
            if k%500==0 or k==len(jobs):
                log(f"[{k}/{len(jobs)}] {int(time.time()-t0)}s"); pl.DataFrame(rows).write_parquet(OUT)
    pl.DataFrame(rows).write_parquet(OUT)
    log("DONE stage2_features")
