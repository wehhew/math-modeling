#!/usr/bin/env python3
# Chapter: 22_decision_tree; dependency: numpy; run: python3 examples/22_decision_tree.py
"""Synthetic teaching example. Emits JSON; no files or network writes."""
import json
import numpy as np
SEED=2026
x=np.arange(1,7,dtype=float); y=np.array([0,0,1,1,1,0])
def gini(v):
    p=v.mean(); return float(2*p*(1-p))
rows=[]
for cut in (x[:-1]+x[1:])/2:
    m=x<=cut; weighted=m.mean()*gini(y[m])+(~m).mean()*gini(y[~m])
    rows.append(dict(threshold=float(cut),left_n=int(m.sum()),right_n=int((~m).sum()),left_gini=gini(y[m]),right_gini=gini(y[~m]),weighted_gini=float(weighted),gain=float(gini(y)-weighted)))
best=min(rows,key=lambda d:d['weighted_gini']); cut=best['threshold']; m=x<=cut
# Binary majority with ties assigned to 0.
l=int(y[m].mean()>0.5); r=int(y[~m].mean()>0.5)
pred=np.where(m,l,r); tx=np.array([1.5,3.5,6.5]); tp=np.where(tx<=cut,l,r)
assert cut==2.5 and abs(best['weighted_gini']-0.25)<1e-12
assert np.array_equal(tp,[0,1,1])
print(json.dumps(dict(seed=SEED,input=dict(train_x=x.tolist(),train_y=y.tolist(),query_x=tx.tolist()),parameters=dict(criterion='gini',max_depth=1,tie_break='first smallest threshold; class tie -> 0'),output=dict(parent_gini=gini(y),candidate_splits=rows,best=best,leaf_labels=[l,r],train_prediction=pred.tolist(),train_accuracy=float(np.mean(pred==y)),query_prediction=tp.tolist()),checks=dict(best_split_verified=True,weighted_impurity_verified=True),warnings=['NumPy exhaustive one-split classifier; pruning discussed but not executed.','Queries lack independent ground-truth labels; not a test accuracy.'])))
