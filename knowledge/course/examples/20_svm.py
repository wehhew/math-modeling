#!/usr/bin/env python3
# Chapter: 20_svm; dependency: numpy; run: python3 examples/20_svm.py
"""Synthetic teaching example. Emits JSON; no files or network writes."""
import json
import numpy as np
SEED=2026
x=np.array([-3.,-1.,1.,3.]); y=np.array([-1.,-1.,1.,1.])
mu=float(x.mean()); sd=float(x.std()); z=(x-mu)/sd; C=10.0
# For this symmetric 1-D separable set only: closest opposite points
# fix b=0 and minimum feasible positive slope. Not a general SVM solver.
w=1/z[2]; b=0.; margins=y*(w*z+b)
a=np.array([0.,sd*sd/2,sd*sd/2,0.])
primal=0.5*w*w+C*np.maximum(0,1-margins).sum()
dual=a.sum()-0.5*np.sum(a*y*z)**2
assert np.all(a>=0) and np.all(a<=C) and abs(np.dot(a,y))<1e-12
assert abs(primal-dual)<1e-12 and np.all(margins>=1-1e-12)
test=np.array([-2.,-0.5,0.5,2.]); scores=w*(test-mu)/sd+b
assert np.array_equal(np.sign(scores),[-1,-1,1,1])
print(json.dumps(dict(seed=SEED,input=dict(train_x=x.tolist(),train_y=y.tolist(),test_x=test.tolist(),test_y=[-1,-1,1,1]),parameters=dict(kernel='linear',C=C,solver='analytic symmetric special case; not sklearn.SVC'),output=dict(train_mean=mu,train_std=sd,w_scaled=float(w),b=b,dual_coefficients=a.tolist(),margins=margins.tolist(),support_indices=np.flatnonzero(a>1e-9).tolist(),support_raw=x[a>1e-9].tolist(),test_decision_scores=scores.tolist(),test_prediction=np.sign(scores).astype(int).tolist(),primal=float(primal),dual=float(dual),raw_margin_width=float(2*sd/abs(w))),checks=dict(dual_feasible=True,primal_dual_equal=True,test_correct=True),warnings=['scikit-learn unavailable; analytic verification only for this symmetric toy.','Decision scores are not probabilities.'])))
