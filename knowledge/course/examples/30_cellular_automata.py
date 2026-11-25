#!/usr/bin/env python3
# Chapter: 30_cellular_automata; dependency: numpy; run: python3 examples/30_cellular_automata.py
"""Synthetic teaching example. Emits JSON; no files or network writes."""
import json
import numpy as np
SEED=2026
initial=np.array([0,0,0,1,0,0,0],dtype=int)
def step(a): return np.bitwise_xor(np.roll(a,1),np.roll(a,-1))
def scalar(a): return np.array([int(a[(i-1)%len(a)])^int(a[(i+1)%len(a)]) for i in range(len(a))])
a=initial.copy(); states=[a.tolist()]
for _ in range(4):
    nxt=step(a); assert np.array_equal(nxt,scalar(a)); assert set(nxt.tolist())<={0,1}
    a=nxt; states.append(a.tolist())
wrong=initial.copy()
for i in range(len(wrong)): wrong[i]=wrong[(i-1)%len(wrong)]^wrong[(i+1)%len(wrong)]
assert states[1]==[0,0,1,0,1,0,0] and wrong.tolist()!=states[1]
print(json.dumps(dict(seed=SEED,input=dict(initial=initial.tolist()),parameters=dict(rule=90,boundary='periodic',update='synchronous',steps=4,neighborhood='left, center, right'),output=dict(states=states,wrong_inplace_first_step=wrong.tolist(),rule_table={format(i,'03b'):((i>>2)&1)^(i&1) for i in range(7,-1,-1)}),checks=dict(vector_matches_scalar=True,binary_states=True,inplace_bug_demonstrated=True),warnings=['Rule 90 is a demonstration, not a calibrated physical law.'])))
