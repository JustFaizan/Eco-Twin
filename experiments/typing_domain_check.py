"""Consolidated, seeded Eco-Twin simulation (revision). Produces final.json and roc_persist.pdf."""
import os, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = Path(os.environ.get("ECOTWIN_OUT", ROOT / "results")); OUT.mkdir(parents=True, exist_ok=True)
import numpy as np, json, math, time
from ecotwin import ecosim as E
from math import log2
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, roc_auc_score
t0=time.time()
rng=np.random.default_rng(2026)
R={}
Xn=np.vstack([E.features(*E.synth(rng,'normal',3000,f)[:2]) for f in (30.0,40.0)])
forest=E.IForest(50,256,8,seed=7).fit(Xn)
Xv=np.vstack([E.features(*E.synth(rng,'normal',2000,f)[:2]) for f in (30.0,40.0)])
sth=float(np.quantile(forest.score(Xv),0.99))
# --- normalizer arithmetic ---
Hexact=sum(1.0/j for j in range(1,256)); gam=0.5772156649
Happ=math.log(255)+gam
c_exact=2*Hexact-2*255/256; c_app=2*Happ-2*255/256
assert abs(c_app-E.cfun(256))<1e-12
hth=-c_app*log2(sth); hth_ex=-c_exact*log2(sth)
q4thr=16*50*hth; q4thr_ex=16*50*hth_ex
R.update(H255_exact=Hexact,H255_approx=Happ,c_exact=c_exact,c_approx=c_app,s_th=sth,h_th=hth,h_th_exact=hth_ex,q4_bound=q4thr,q4_bound_exact=q4thr_ex,
         q4_int=int(math.ceil(q4thr))-1 if q4thr==int(q4thr) else int(math.floor(q4thr)))
def isflag(X): return forest.score(X)>sth
# --- fixed-point model check ---
QF=np.array([8,8,12,8,8,12])  # f_p,f_c,x_rms,CF,kappa,I_rms fractional bits
def quant(X): return np.clip(np.round(X*2.0**QF[None,:]),-32768,32767)
def fixed_sumq4(X):
    Xq=quant(X); tot=np.zeros(len(X),np.int64); ar=np.arange(len(X))
    for feat,thr,leaf in forest.trees:
        thq=np.clip(np.round(thr.astype(np.float64)*2.0**QF[np.maximum(feat,0)]),-32768,32767)
        node=np.zeros(len(X),np.int64)
        for _ in range(forest.depth):
            f=feat[node]; isl=f<0
            xv=Xq[ar,np.where(isl,0,f)]
            nxt=np.where(xv<thq[node],2*node+1,2*node+2); node=np.where(isl,node,nxt)
        tot+=leaf[node]
    return tot
# --- 10,000-frame sequence benchmark ---
classes=['normal','unbalance','misalign','bearing','shock']; L=5; NS=400; M=3
def fold(f):
    f=f%200.0; return 200.0-f if f>100 else f
def typ(F,f0):
    fp=np.median(F[:,0]); exp={'unbalance':f0,'misalign':2*f0,'bearing':fold(3.08*f0)}
    return min(exp,key=lambda k:abs(exp[k]-fp))
def run3(fl,m=M):
    r=0
    for v in fl:
        r=r+1 if v else 0
        if r>=m: return True
    return False
conf=np.zeros((5,5),int); ff={c:[0,0] for c in classes}; allF=[]
conf2=np.zeros((5,6),int); dom4={c:{'mech':0,'elec':0,'coup':0,'unres':0,'n':0} for c in classes}; dists=[]
mu_a=Xn[:,2].mean(); sd_a=Xn[:,2].std(); mu_I=Xn[:,5].mean(); sd_I=Xn[:,5].std(); TOL=1.5*200/256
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
        allF.append(F); fl=isflag(F); ff[c][0]+=int(fl.sum()); ff[c][1]+=L
        if run3(fl): pred=typ(F[fl],f)
        elif fl.any() and F[fl,3].max()>3.7: pred='shock'
        else: pred='normal'
        conf[ci,classes.index(pred)]+=1
        # v9 rules: tolerance-gated typing, majority-vote domain label
        if run3(fl):
            Ff=F[fl]; fp=np.median(Ff[:,0]); exp={'unbalance':f,'misalign':2*f,'bearing':fold(3.08*f)}
            k=min(exp,key=lambda q:abs(exp[q]-fp)); dd=abs(exp[k]-fp); dists.append((c,float(dd)))
            pred2=k if dd<=TOL else 'unres'
            za=(Ff[:,2]-mu_a)/sd_a; zI=(Ff[:,5]-mu_I)/sd_I
            lab=np.where((za>3)&(zI<=3),0,np.where((zI>3)&(za<=3),1,np.where((za>3)&(zI>3),2,3)))
            maj=np.bincount(lab,minlength=4).argmax(); dom4[c][['mech','elec','coup','unres'][maj]]+=1; dom4[c]['n']+=1
        elif fl.any() and F[fl,3].max()>3.7: pred2='shock'
        else: pred2='normal'
        conf2[ci,(classes+['unres']).index(pred2)]+=1

import json
d=np.array([x[1] for x in dists]); cl=np.array([x[0] for x in dists])
out=dict(conf_orig=conf.tolist(),conf_tol=conf2.tolist(),dom4=dom4,
 dist_by_class={c:dict(n=int((cl==c).sum()),frac_within=float((d[cl==c]<=TOL).mean()) if (cl==c).any() else None,max=float(d[cl==c].max()) if (cl==c).any() else None) for c in classes})
json.dump(out,open(OUT/'typing_domain_check.json','w'),indent=1); print(json.dumps(out,indent=1))
