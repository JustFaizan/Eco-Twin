"""Revision-3 analyses: full-precision threshold chain, fixed-point error stats, z-score domain rule, CF calibration, Wilson CIs.
Replicates final_run.py draw order (seed 2026) through the 10,000-frame benchmark so frames are identical."""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = Path(os.environ.get("ECOTWIN_OUT", ROOT / "results")); OUT.mkdir(parents=True, exist_ok=True)
import numpy as np, json, math
from math import log2
from ecotwin import ecosim as E
rng=np.random.default_rng(2026)
Xn=np.vstack([E.features(*E.synth(rng,'normal',3000,f)[:2]) for f in (30.0,40.0)])
forest=E.IForest(50,256,8,seed=7).fit(Xn)
Xv=np.vstack([E.features(*E.synth(rng,'normal',2000,f)[:2]) for f in (30.0,40.0)])
sth=float(np.quantile(forest.score(Xv),0.99))
R={}
Hex=sum(1.0/j for j in range(1,256)); gam=0.5772156649
c_app=2*(math.log(255)+gam)-2*255/256; c_ex=2*Hex-2*255/256
l2=log2(sth)
R['chain']=dict(s_th=sth,log2_s_th=l2,c_app=c_app,c_exact=c_ex,h_th_app=-c_app*l2,h_th_exact=-c_ex*l2,
                bound_app=16*50*(-c_app*l2),bound_exact=16*50*(-c_ex*l2))
classes=['normal','unbalance','misalign','bearing','shock']; L=5; NS=400
allF=[];lab=[]
for ci,c in enumerate(classes):
    for s_ in range(NS):
        f=30.0 if s_%2==0 else 40.0
        if c=='shock':
            fidx=rng.integers(0,L); A=E.lognorm(rng,E.P['shock_A_med'],E.P['shock_A_sig'],1)[0]
            tau=E.lognorm(rng,E.P['shock_tau_med'],E.P['shock_tau_sig'],1)[0]
            frq=rng.uniform(*E.P['shock_fr']); t0_=fidx*1.28+rng.uniform(0,1.28); Xs=[]
            for k in range(L):
                x,I,_=E.synth(rng,'normal',1,f); tt=np.arange(256)/200+k*1.28; d=tt-t0_
                x=x+np.where(d>=0,A*np.exp(-np.clip(d,0,None)/tau)*np.sin(2*np.pi*frq*d),0)
                Xs.append(E.features(x,I)[0])
            F=np.array(Xs)
        else:
            F=np.array([E.features(*E.synth(rng,c,1,f)[:2])[0] for _ in range(L)])
        allF.append(F); lab+= [c]*L
Fall=np.vstack(allF); lab=np.array(lab)
# ---- fixed-point error statistics ----
QF=np.array([8,8,12,8,8,12])
def quant(X): return np.clip(np.round(X*2.0**QF[None,:]),-32768,32767)
def fixed_sumq4(X):
    Xq=quant(X); tot=np.zeros(len(X),np.int64); ar=np.arange(len(X))
    for feat,thr,leaf in forest.trees:
        thq=np.clip(np.round(thr.astype(np.float64)*2.0**QF[np.maximum(feat,0)]),-32768,32767)
        node=np.zeros(len(X),np.int64)
        for _ in range(forest.depth):
            f=feat[node]; isl=f<0; xv=Xq[ar,np.where(isl,0,f)]
            node=np.where(isl,node,np.where(xv<thq[node],2*node+1,2*node+2))
        tot+=leaf[node]
    return tot
sf=forest.sum_path_q4(Fall); sq=fixed_sumq4(Fall); bound=R['chain']['bound_app']
err=np.abs(sf-sq)/16.0/50   # error in mean path length h
ff=sf<bound; fq=sq<bound; dis=np.where(ff!=fq)[0]
R['fixed']=dict(n=len(Fall),mean_abs_err=float(err.mean()),p95=float(np.percentile(err,95)),p99=float(np.percentile(err,99)),max=float(err.max()),
    agree=float((ff==fq).mean()),n_dis=int(len(dis)),
    fn=int(((ff)&(~fq)).sum()),fp=int(((~ff)&(fq)).sum()),
    dis_classes=[lab[i] for i in dis],dis_margin_h=[float((sf[i]-bound)/16/50) for i in dis],
    dis_float_flag=[bool(ff[i]) for i in dis],dis_fixed_flag=[bool(fq[i]) for i in dis])
sat=np.where(np.abs(Fall[:,4])>=127.996)[0]
print('sat frames',sat,[ (lab[i],Fall[i,4],bool(ff[i]),bool(fq[i]),int(sf[i]),int(sq[i])) for i in sat])
print('is among disagreements',[int(i in dis) for i in sat])
