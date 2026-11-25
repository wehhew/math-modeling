#!/usr/bin/env python3
# Chapter: 31_monte_carlo; dependency: numpy; run: python3 examples/31_monte_carlo.py
"""Synthetic teaching example. Emits JSON; no files or network writes."""
import json, math
import numpy as np
SEED=2026
rng=np.random.default_rng(SEED); u=rng.random(10000); values=u*u; truth=1/3
rows=[]
for n in [100,1000,10000]:
    v=values[:n]; estimate=float(v.mean()); se=float(v.std(ddof=1)/math.sqrt(n)); ci=[estimate-1.96*se,estimate+1.96*se]
    rows.append(dict(N=n,estimate=estimate,standard_error=se,theoretical_se=math.sqrt(4/45/n),ci95_normal=ci,absolute_error=abs(estimate-truth),contains_truth=ci[0]<=truth<=ci[1]))
assert np.all((u>=0)&(u<1)) and all(0<=r['estimate']<=1 for r in rows)
assert abs(rows[0]['theoretical_se']/rows[2]['theoretical_se']-10)<1e-12
print(json.dumps(dict(seed=SEED,input=dict(source='synthetic independent Uniform(0,1) pseudo-random draws',integrand='u**2',analytic_integral=truth),parameters=dict(N=[100,1000,10000],generator='numpy.default_rng / PCG64',interval='asymptotic normal, z=1.96',sample_std_ddof=1,nested_prefixes=True),output=dict(first_five_u=u[:5].tolist(),first_five_squares=values[:5].tolist(),estimates=rows),checks=dict(samples_in_range=True,estimates_bounded=True,theoretical_se_ratio=True),warnings=['Normal interval is approximate; coverage of any one interval is not guaranteed.','Nested N estimates share draws and are not independent repetitions.'])))
