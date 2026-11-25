#!/usr/bin/env python3
# Chapter: 29_ode; dependency: standard library; scipy optional; run: python3 examples/29_ode.py
"""Synthetic teaching example. Emits JSON; no files or network writes."""
import json, math, importlib.util
SEED=2026
k=0.2; ambient=20.; initial=80.; end=5.
def f(t,T): return -k*(T-ambient)
def integrate(h,method):
    T=initial; states=[T]
    for i in range(round(end/h)):
        t=i*h
        if method=='Euler': T+=h*f(t,T)
        else:
            a=f(t,T); b=f(t+h/2,T+h*a/2); c=f(t+h/2,T+h*b/2); d=f(t+h,T+h*c)
            T+=h*(a+2*b+2*c+d)/6
        states.append(T)
    return states
exact=ambient+(initial-ambient)*math.exp(-k*end)
rows=[]
for h in [1.,0.5,0.25]:
    v=integrate(h,'Euler'); rows.append(dict(h=h,final=v[-1],absolute_error=abs(v[-1]-exact)))
rk=integrate(1.,'RK4')[-1]
scipy_result=dict(status='not_run',reason='scipy not installed')
if importlib.util.find_spec('scipy') is not None:
    from scipy.integrate import solve_ivp
    sol=solve_ivp(lambda t,y:[f(t,y[0])],(0.,end),[initial],t_eval=[end],rtol=1e-9,atol=1e-11)
    assert sol.success
    scipy_result=dict(status='executed',success=bool(sol.success),final=float(sol.y[0,-1]),absolute_error=abs(float(sol.y[0,-1])-exact),nfev=sol.nfev)
assert rows[0]['absolute_error']>rows[1]['absolute_error']>rows[2]['absolute_error']
assert abs(rk-exact)<0.001 and integrate(1.,'Euler')[1]==68.
print(json.dumps(dict(seed=SEED,input=dict(T0_C=initial,ambient_C=ambient,k_per_minute=k,end_minutes=end),parameters=dict(euler_steps=[1.,0.5,0.25],rk4_step=1.,solve_ivp_method='RK45',rtol=1e-9,atol=1e-11),output=dict(exact_final=exact,euler=rows,euler_h1_path=integrate(1.,'Euler'),rk4_final=rk,rk4_error=abs(rk-exact),solve_ivp=scipy_result),checks=dict(euler_error_reduced=True,rk4_matches_exact=True,first_euler_step=True),warnings=[] if scipy_result['status']=='executed' else ['SciPy unavailable: solve_ivp comparison not executed; RK4 fallback actually executed.'])))
