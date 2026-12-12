from pathlib import Path
import os
import numpy as np
ROOT=Path(os.environ.get('CASMI_ROOT', 'casmi26')); meta=np.load(ROOT/'obscure_meta.npz'); ds=np.load(ROOT/'obscure_d2_scores.npz')
truth=np.asarray(meta['truth'],bool); fpn=np.asarray(meta['score'],float); d2=np.asarray(ds['score'],float)
lsid=np.asarray(meta['lsid'],float);lpmid=np.asarray(meta['lpmid'],float);npf=(np.asarray(meta['np'],float)>0).astype(float)
lotus=np.log1p(np.asarray(meta['lotus_refs'],float));lsyn=np.asarray(meta['lsyn'],float);plant=np.asarray(meta['plant'],float)
mi=np.asarray(meta['molecule']);mols=np.unique(mi);pop=lsid+lpmid;chan=pop+npf+.5*lotus+.5*lsyn
def zs(a):
 a=np.asarray(a,float);a=np.where(np.isfinite(a),a,-1e9);s=a.std();return (a-a.mean())/s if s>1e-9 else np.zeros_like(a)
def evalw(w,unlock=False,cap=25,formula=False):
 rr=[];t1=0;ups=downs=0
 for m in mols:
  ix=np.flatnonzero(mi==m); b=zs(fpn[ix])+.2*chan[ix]+plant[ix]+npf[ix]; d=zs(d2[ix]); t=np.flatnonzero(truth[ix])[0]
  o=np.argsort(-b,kind='stable'); start=0 if unlock else 1
  rest=o[start:cap]; s=b[rest]+w*d[rest]; new=np.r_[o[:start],rest[np.argsort(-s,kind='stable')],o[cap:]]
  r=int(np.flatnonzero(new==t)[0])+1
  rr.append(1/r if r<=25 else 0);t1+=r==1;ups+=r<o.tolist().index(t)+1;downs+=r>o.tolist().index(t)+1
 return np.mean(rr),t1,ups,downs
print('base',evalw(0))
for unlock in [False,True]:
 for w in [.5,1,1.5,2,3,5,8,12,20,50]:
  print('unlock' if unlock else 'lock1',w,evalw(w,unlock))
