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
res={}
for j,c in enumerate(classes):
    tp=conf[j,j]; fn=conf[j].sum()-tp; fp=conf[:,j].sum()-tp; tn=conf.sum()-tp-fn-fp
    p=tp/(tp+fp); r=tp/(tp+fn); res[c]=dict(prec=p,typ_rec=r,f1=2*p*r/(p+r),fpr=fp/(fp+tn),frame_rec=ff[c][0]/ff[c][1])
# alarm-level recall: fault sequences with persistent alarm = not predicted normal/shock
R['alarm_rec']={c:float(1-(conf[i,0]+conf[i,4])/400) for i,c in enumerate(classes) if c in('unbalance','misalign','bearing')}
R['conf']=conf.tolist(); R['res']=res; R['frame_flag']=ff
# quantization equivalence on all 10,000 test frames
Fall=np.vstack(allF); sf=forest.sum_path_q4(Fall); sq=fixed_sumq4(Fall)
Ths=int(math.floor(q4thr))
ffl=sf<q4thr; fqq=sq<q4thr
R['quant']=dict(n=int(len(Fall)),sum_equal=float((sf==sq).mean()),flag_agree=float((ffl==fqq).mean()),
                flag_disagree=int((ffl!=fqq).sum()),max_abs_sum_diff=int(np.abs(sf-sq).max()),
                sat=[float((np.abs(Fall[:,i]*2.0**QF[i])>32767).mean()) for i in range(6)],
                feat_max=[float(Fall[:,i].max()) for i in range(6)])
# --- long healthy stream (600 h, both speeds), unfiltered & persistent ---
H=600; FPH=3600/1.28; nfr=int(H*FPH); flagged=0; run=0; alarms=0
for k in range(0,nfr,50000):
    n=min(50000,nfr-k); f=30.0 if (k//50000)%2==0 else 40.0
    fl=isflag(E.features(*E.synth(rng,'normal',n,f)[:2])); flagged+=int(fl.sum())
    for v in fl:
        run=run+1 if v else 0
        if run==M: alarms+=1
p=flagged/nfr; R.update(stream_frames=nfr,p_frame=p,bg_unfiltered_h=flagged/H,bg_persistent_h=alarms/H,bg_events=alarms)
# --- shock persistence sweep (20000 events, 6-frame windows) ---
ns=20000; MM=6; flags=np.zeros((ns,MM),bool)
for i in range(ns):
    A=E.lognorm(rng,E.P['shock_A_med'],E.P['shock_A_sig'],1)[0]; tau=E.lognorm(rng,E.P['shock_tau_med'],E.P['shock_tau_sig'],1)[0]
    fr=rng.uniform(*E.P['shock_fr']); t0_=rng.uniform(0,1.28); X=[]
    for k in range(MM):
        x,I,_=E.synth(rng,'normal',1,30.0 if i%2==0 else 40.0); tt=np.arange(256)/200+k*1.28; d=tt-t0_
        x=x+np.where(d>=0,A*np.exp(-np.clip(d,0,None)/tau)*np.sin(2*np.pi*fr*d),0); X.append(E.features(x,I)[0])
    flags[i]=isflag(np.array(X))
p_any=float(flags.any(1).mean()); lam=4.2/p_any
ms=[1,2,3,4,5]; pr=[]
for m in ms:
    r_=np.zeros(ns,bool)
    for j in range(MM-m+1): r_|=flags[:,j:j+m].all(1)
    pr.append(float(r_.mean()))
bg=[FPH*p**m for m in ms]; sh=[lam*q for q in pr]; tot=[a+b for a,b in zip(bg,sh)]
R.update(shock_p_any=p_any,lambda_s=lam,P_run=dict(zip(map(str,ms),pr)),bg_analytic=dict(zip(map(str,ms),bg)),shock_rate=dict(zip(map(str,ms),sh)),total_rate=dict(zip(map(str,ms),tot)),
         unfiltered_total=4.2+flagged/H)
eta_req=1-0.02/tot[2]; R['eta_required_m3']=eta_req; R['rate_eta070']=tot[2]*0.30
# --- ROC (independent draw) ---
rng2=np.random.default_rng(555)
Sn=forest.score(np.vstack([E.features(*E.synth(rng2,'normal',1000,f)[:2]) for f in (30.0,40.0)]))
plt.rcParams.update({'font.size':7,'font.family':'serif'}); fig,ax=plt.subplots(1,2,figsize=(7.1,2.35)); auc={}
for c,ls in zip(['unbalance','misalign','bearing','shock'],['-','--','-.',':']):
    Sc=forest.score(np.vstack([E.features(*E.synth(rng2,c,1000,f)[:2]) for f in (30.0,40.0)]))
    y=np.r_[np.zeros(len(Sn)),np.ones(len(Sc))]; s_=np.r_[Sn,Sc]; fp_,tp_,_=roc_curve(y,s_); auc[c]=float(roc_auc_score(y,s_))
    ax[0].plot(np.clip(fp_,5e-4,1),tp_,ls,lw=1.1,label=f'{c} (AUC {auc[c]:.4f})')
R['auc']=auc
ax[0].set_xscale('log'); ax[0].set_xlabel('False-positive rate (healthy frames)'); ax[0].set_ylabel('True-positive rate'); ax[0].set_xlim(5e-4,1); ax[0].set_ylim(0.9,1.002)
ax[0].legend(loc='lower right',fontsize=6); ax[0].grid(alpha=.3); ax[0].set_title('(a) Frame-level ROC, Isolation Forest [S]',fontsize=7)
ax[1].semilogy(ms,np.maximum(tot,1e-5),'k-o',ms=3,lw=1.1,label='total after persistence')
ax[1].semilogy(ms,np.maximum(bg,1e-5),'b--s',ms=3,lw=1,label='healthy background')
ax[1].semilogy(ms,np.maximum(sh,1e-5),'r-.^',ms=3,lw=1,label='shock-induced')
ax[1].axhline(0.02,color='g',lw=.8,ls=':'); ax[1].text(3.6,0.026,'0.02 h$^{-1}$ target',color='g',fontsize=6)
ax[1].set_xlabel('Persistence length $m$ (frames)'); ax[1].set_ylabel('False alarms per hour'); ax[1].set_xticks(ms); ax[1].grid(alpha=.3,which='both')
ax[1].legend(fontsize=6,loc='upper right'); ax[1].set_title('(b) Persistence sweep (4.2 shock alarms/h unfiltered) [S]',fontsize=7)
plt.tight_layout(); plt.savefig(OUT/'roc_persist.pdf')
R['runtime_s']=time.time()-t0
json.dump(R,open(OUT/'final.json','w'),indent=1,default=float)
print('done',R['runtime_s'])
