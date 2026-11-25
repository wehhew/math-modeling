#!/usr/bin/env python3
# Chapter: 21_random_forest; dependency: numpy; run: python3 examples/21_random_forest.py
"""Synthetic teaching example. Emits JSON; no files or network writes."""
import json
import numpy as np
SEED=2026
rng=np.random.default_rng(SEED)
X=rng.uniform(-1,1,(60,2)); y=(X[:,0]+0.35*X[:,1]>0).astype(int)
Xt=rng.uniform(-1,1,(24,2)); yt=(Xt[:,0]+0.35*Xt[:,1]>0).astype(int)
def gini(v):
    p=v.mean(); return 2*p*(1-p)
def build(A,v,depth=0):
    prob=float(v.mean())
    if depth==3 or len(v)<4 or prob in (0.,1.): return dict(p=prob)
    j=int(rng.integers(2)); vals=np.unique(A[:,j]); best=None
    for cut in (vals[:-1]+vals[1:])/2:
        left=A[:,j]<=cut
        score=left.mean()*gini(v[left])+(~left).mean()*gini(v[~left])
        if best is None or score<best[0]: best=(score,float(cut),left)
    if best is None or best[0]>=gini(v)-1e-12: return dict(p=prob)
    _,cut,left=best
    return dict(j=j,cut=cut,left=build(A[left],v[left],depth+1),right=build(A[~left],v[~left],depth+1))
def predict(tree,A):
    if 'p' in tree: return np.full(len(A),tree['p'])
    mask=A[:,tree['j']]<=tree['cut']; out=np.empty(len(A))
    out[mask]=predict(tree['left'],A[mask]); out[~mask]=predict(tree['right'],A[~mask]); return out
T=41; tests=[]; trains=[]; oob_sum=np.zeros(60); oob_n=np.zeros(60,int); first=None
for i in range(T):
    idx=rng.integers(0,60,60); tree=build(X[idx],y[idx]); tests.append(predict(tree,Xt)); trains.append(predict(tree,X))
    mask=np.ones(60,bool); mask[np.unique(idx)]=False
    oob_sum[mask]+=predict(tree,X[mask]); oob_n[mask]+=1
    if i==0: first=dict(bootstrap_first12=idx[:12].tolist(),unique_inbag=int(len(np.unique(idx))),oob_count=int(mask.sum()),tree=tree)
covered=oob_n>0; op=oob_sum[covered]/oob_n[covered]; tp=np.mean(tests,axis=0)
test_acc=float(np.mean((tp>=0.5)==yt)); oob_acc=float(np.mean((op>=0.5)==y[covered]))
assert np.all(covered) and ((tp>=0)&(tp<=1)).all()
print(json.dumps(dict(seed=SEED,input=dict(source='independent synthetic uniform draws',label_rule='x0+0.35*x1>0',train_n=60,test_n=24,features=2,first_train_x=X[0].tolist(),first_train_y=int(y[0])),parameters=dict(n_estimators=T,max_depth=3,min_samples_split=4,max_features=1,bootstrap=True,aggregation='mean leaf class proportions, threshold 0.5'),output=dict(train_accuracy=float(np.mean((np.mean(trains,axis=0)>=0.5)==y)),test_accuracy=test_acc,oob_accuracy=oob_acc,oob_coverage=float(covered.mean()),oob_votes_min=int(oob_n.min()),oob_votes_max=int(oob_n.max()),first_tree=first,first_test=dict(x=Xt[0].tolist(),truth=int(yt[0]),mean_probability=float(tp[0]),prediction=int(tp[0]>=0.5))),checks=dict(all_oob_covered=True,probabilities_bounded=True),warnings=['NumPy educational forest; not sklearn implementation.','Small noiseless synthetic data; accuracy is not evidence for real-world performance.'])))
