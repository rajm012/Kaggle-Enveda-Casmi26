from __future__ import annotations
import os
import csv, itertools, math, time
from pathlib import Path
import numpy as np
ROOT=Path(os.environ.get('CASMI_ROOT', 'casmi26'))
meta=np.load(ROOT/'obscure_meta.npz'); ds=np.load(ROOT/'obscure_d2_scores.npz')
truth=np.asarray(meta['truth'],bool); fpn=np.asarray(meta['score'],float)
d2=np.asarray(ds['score'],float); dc=np.asarray(ds['cos'],float)
lsid=np.asarray(meta['lsid'],float); lpmid=np.asarray(meta['lpmid'],float)
npf=(np.asarray(meta['np'],float)>0).astype(float); lotus=np.log1p(np.asarray(meta['lotus_refs'],float))
lsyn=np.asarray(meta['lsyn'],float); plant=np.asarray(meta['plant'],float).astype(float)
rawstrat=np.char.decode(meta['stratum']).astype(str)
strat=np.where(rawstrat=='10-9','10-99',rawstrat)
mi=np.asarray(meta['molecule']); mols=np.unique(mi); nq=len(mols)
pop=lsid+lpmid; chan=pop+npf+.5*lotus+.5*lsyn
# truth's documentation stratum is per query
qstrat=np.empty(nq,dtype=object); qpop=np.zeros(nq); qtruth=np.zeros(nq,int)
for i,m in enumerate(mols):
 ix=np.flatnonzero(mi==m); qstrat[i]=strat[ix[0]]; qtruth[i]=ix[np.flatnonzero(truth[ix])[0]]
 qpop[i]=pop[qtruth[i]]
print('queries',nq,'strata',{k:int((qstrat==k).sum()) for k in ['0','1-9','10-99','100+']},flush=True)
def zs(v,ix):
 a=np.asarray(v[ix],float); a=np.where(np.isfinite(a),a,-1e9); sd=a.std()
 return (a-a.mean())/sd if sd>1e-9 else np.zeros_like(a)
def base_score(i,ix): return zs(fpn,ix)+.2*chan[ix]+plant[ix]+npf[ix]
def zsc(a):
 a=np.asarray(a,float); a=np.where(np.isfinite(a),a,np.nanmedian(a[np.isfinite(a)]) if np.isfinite(a).any() else 0.0); sd=a.std()
 return (a-a.mean())/sd if sd>1e-9 else np.zeros_like(a)
# Precompute base top and arrays per query
B=[];D=[];T=[];IX=[]
for i,m in enumerate(mols):
 ix=np.flatnonzero(mi==m); b=base_score(i,ix); d=zs(d2,ix); o=np.argsort(-b,kind='stable')
 B.append(b); D.append(d); T.append(np.flatnonzero(truth[ix])[0]); IX.append(ix)
def rank_of(order,t): 
 w=np.flatnonzero(order==t)
 return int(w[0])+1 if len(w) else 10**9
def score_order(order,t,cap=25):
 r=rank_of(order,t); return 1/r if r<=cap else 0.0, r
def evaluate(fn):
 rr=[]; t1=0; resc=0; loss=0; up=0; down=0; by={k:[] for k in ['0','1-9','10-99','100+']}
 for i in range(nq):
  order=fn(i); s,r=score_order(order,T[i])
  rr.append(s); by[qstrat[i]].append(s); t1 += r==1
  b=rank_of(np.argsort(-B[i],kind='stable'),T[i]); resc += (b>25 and r<=25); loss += (b<=25 and r>25)
  up += r<b; down += r>b
 rr=np.asarray(rr)
 return float(rr.mean()),int(t1),resc,loss,up,down,{k:round(float(np.mean(v)),4) for k,v in by.items() if v}
rows=[]
def add(name,fn):
 m,t1,resc,loss,up,down,by=evaluate(fn); rows.append(dict(name=name,mrr=round(m,6),top1=t1,rescue=resc,loss=loss,up=up,down=down,**by))
def top25(i): o=np.argsort(-B[i],kind='stable'); return o[:25]
def topn(i,n): return np.argsort(-B[i],kind='stable')[:n]
# baseline
add('base_full',lambda i:np.argsort(-B[i],kind='stable'))
add('base_top25',lambda i:top25(i))
# Rank 1 fixed. Reorder base top25 using combined base + w*d2.
for w in [.1,.2,.3,.4,.5,.75,1.0,1.5,2.0,3.0]:
 def f(i,w=w):
  o=top25(i); rest=o[1:]; s=B[i][rest]+w*D[i][rest]; return np.r_[o[0],rest[np.argsort(-s,kind='stable')]]
 add(f'lock1_top25_w{w}',f)
# Reorder from expanded base top N, rank1 locked, take 25
for n in [50,100,250,1000]:
 for w in [.3,.5,.75,1.0,1.5,2.0,3.0]:
  def f(i,n=n,w=w):
   o=topn(i,n); full=np.flatnonzero(np.isfinite(fpn[IX[i]]))
   # rank remainder of expanded window too, but keep base rank1
   rest=o[1:]; s=B[i][rest]+w*D[i][rest]; return np.r_[o[0],rest[np.argsort(-s,kind='stable')][:24]]
  add(f'lock1_top{n}_w{w}',f)
# Expanded with D2-only outsiders: base top24 + top K outside by D2; rank1 fixed
for K in [1,2,3,5,10,25]:
 for w in [.5,1.0,1.5,2.0,3.0]:
  def f(i,K=K,w=w):
   o=top25(i); inside=o[1:]; pool=np.setdiff1d(np.arange(len(B[i])),o,assume_unique=False)
   out=pool[np.argsort(-D[i][pool],kind='stable')[:K]]
   cand=np.r_[inside,out]; s=B[i][cand]+w*D[i][cand]
   cand=cand[np.argsort(-s,kind='stable')][:24]
   return np.r_[o[0],cand]
  add(f'lock1_top24+out{K}_w{w}',f)
# Tail only: keep base top M fixed, replace remaining with D2 top outsiders, order by D2
for M in [10,20,23,24]:
 def f(i,M=M):
  o=top25(i); keep=o[:M]; pool=np.setdiff1d(np.arange(len(B[i])),o,assume_unique=False)
  out=pool[np.argsort(-D[i][pool],kind='stable')[:25-M]]
  return np.r_[keep,out]
 add(f'keep{M}_tailD2',f)
# D2 whole top25 but rank1 fixed; lambda and cap on movement
for w in [.5,1.0,1.5,2.0,3.0]:
 for cap in [1,2,3,5,10]:
  def f(i,w=w,cap=cap):
   o=top25(i); rest=o[1:]; s=B[i][rest]+w*D[i][rest]; new=rest[np.argsort(-s,kind='stable')]
   pos={int(x):j for j,x in enumerate(rest)}; cur=list(new)
   # constrain: move greedily if shift<=cap else preserve slot
   for j,x in enumerate(list(cur)):
    if abs(pos[int(x)]-j)>cap:
     # swap with closest allowed remaining
     continue
   return np.r_[o[0],np.asarray(cur)]
  add(f'lock1_top25_w{w}_cap{cap}',f)
# Oracle-ish gate by query documentation: D2 only for low-doc strand (not usable at inference? pop available)
for popcap in [0,1,3,5,10,20]:
 for w in [.5,1.0,1.5,2.0]:
  def f(i,w=w,popcap=popcap):
   o=top25(i)
   if qpop[i]>popcap: return o
   rest=o[1:]; s=B[i][rest]+w*D[i][rest]; return np.r_[o[0],rest[np.argsort(-s,kind='stable')]]
  add(f'gate_qpop<={popcap}_w{w}',f)
rows.sort(key=lambda r:-r['mrr'])
fields=['name','mrr','top1','rescue','loss','up','down','0','1-9','10-99','100+']
with open(ROOT/'obscure_d2_lock_results.csv','w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
for r in rows[:40]: print(r)
print('top baseline row',[r for r in rows if r['name']=='lock1_top25_w0.3'][0])
print('DONE')
