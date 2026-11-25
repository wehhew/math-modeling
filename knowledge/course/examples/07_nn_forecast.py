#!/usr/bin/env python3
# Chapter: 07_nn_forecast; dependency: numpy; run: python3 examples/07_nn_forecast.py
"""Synthetic teaching example. Emits JSON; no files or network writes."""
import json
import numpy as np
SEED=2026
rng=np.random.default_rng(SEED)
t=np.arange(90); s=10+np.sin(2*np.pi*t/12)+0.2*np.cos(2*np.pi*t/6)
# Target index k uses only s[k-3:k]. Never random-split windows.
k=np.arange(3,90); X=np.array([s[i-3:i] for i in k]); y=s[k,None]
tr=k<54; va=(k>=54)&(k<72); te=k>=72
mu=X[tr].mean(0); sd=X[tr].std(0); ym=y[tr].mean(); ys=y[tr].std()
Z=(X-mu)/sd; q=(y-ym)/ys
best=None; summaries=[]
for width in [2,4]:
    # Reset seed for independently reproducible candidate initialization.
    r=np.random.default_rng(SEED); W=r.normal(0,0.2,(3,width)); b=np.zeros(width)
    v=r.normal(0,0.2,(width,1)); c=np.zeros(1); rate=0.03
    for epoch in range(2500):
        H=np.tanh(Z[tr]@W+b); e=(H@v+c-q[tr])/int(tr.sum())
        dh=(e@v.T)*(1-H*H)
        gradients=(Z[tr].T@dh,dh.sum(0),H.T@e,e.sum(0))
        W-=rate*gradients[0]; b-=rate*gradients[1]; v-=rate*gradients[2]; c-=rate*gradients[3]
    pred=(np.tanh(Z@W+b)@v+c)*ys+ym
    rmse=lambda mask: float(np.sqrt(np.mean((pred[mask]-y[mask])**2)))
    val=rmse(va); summaries.append(dict(width=width,validation_rmse=val))
    if best is None or val<best[0]: best=(val,width,pred.copy())
val,width,pred=best
# Linear autoregression on the same lag window: fit on training only.
D=np.column_stack([Z,np.ones(len(Z))]); beta=np.linalg.lstsq(D[tr],q[tr],rcond=None)[0]
linear_pred=(D@beta)*ys+ym
metrics={}
for name,mask in [('validation',va),('test',te)]:
    metrics[name]=dict(mlp_rmse=float(np.sqrt(np.mean((pred[mask]-y[mask])**2))),naive_rmse=float(np.sqrt(np.mean((X[mask,-1,None]-y[mask])**2))),linear_lag_regression_rmse=float(np.sqrt(np.mean((linear_pred[mask]-y[mask])**2))))
assert k[tr].max()<k[va].min() and k[va].max()<k[te].min()
assert np.isfinite(pred).all() and (sd>0).all()
print(json.dumps(dict(seed=SEED,input=dict(source='synthetic periodic series',formula='10+sin(2*pi*t/12)+0.2*cos(2*pi*t/6)',t_range=[0,89],first_window=X[0].tolist(),first_target=float(y[0,0])),parameters=dict(window=3,horizon=1,train_target_indices=[3,53],validation_target_indices=[54,71],test_target_indices=[72,89],epochs=2500,learning_rate=0.03,candidate_widths=[2,4]),output=dict(scaler_mean=mu.tolist(),scaler_std=sd.tolist(),target_mean=float(ym),target_std=float(ys),candidates=summaries,selected_width=width,metrics=metrics,first_test=dict(index=72,truth=float(y[te][0,0]),naive=float(X[te][0,-1]),mlp=float(pred[te][0,0]))),checks=dict(chronological_split=True,finite_predictions=True,scalers_fit_training_only=True),warnings=['Fixed iteration budget; convergence to a global optimum is not established.','Rolling one-step forecasts use newly observed actual history, not a fixed-origin 18-step forecast.'])))
