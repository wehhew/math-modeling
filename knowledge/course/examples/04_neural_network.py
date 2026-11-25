#!/usr/bin/env python3
# Chapter: 04_neural_network; dependency: numpy; run: python3 examples/04_neural_network.py
"""Synthetic teaching example. Emits JSON; no files or network writes."""
import json
import numpy as np
SEED=2026
x,y=2.0,1.0
p=np.array([0.5,0.0,1.0,0.0]) # w1,b1,w2,b2
def forward(p):
    h=np.tanh(p[0]*x+p[1]); pred=p[2]*h+p[3]
    return h,pred,0.5*(pred-y)**2
h,pred,loss=forward(p); e=pred-y
g=np.array([e*p[2]*(1-h*h)*x,e*p[2]*(1-h*h),e*h,e])
eps=1e-6; numeric=[]
for j in range(4):
    delta=np.eye(4)[j]*eps
    numeric.append((forward(p+delta)[2]-forward(p-delta)[2])/(2*eps))
err=float(np.max(np.abs(g-numeric))); updated=p-0.1*g
assert err<1e-8 and forward(updated)[2]<loss
print(json.dumps(dict(seed=SEED,input=dict(x=x,y=y,parameters=p.tolist()),parameters=dict(learning_rate=0.1,epsilon=eps),output=dict(hidden=float(h),prediction=float(pred),loss=float(loss),gradient=g.tolist(),finite_difference=numeric,gradient_max_error=err,updated_parameters=updated.tolist(),updated_prediction=float(forward(updated)[1]),updated_loss=float(forward(updated)[2])),checks=dict(gradient_check=True,loss_decreased=True),warnings=[])))
