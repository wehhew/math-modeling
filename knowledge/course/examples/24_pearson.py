# 章节ID：24_pearson
# 第三方依赖：无，仅Python标准库
# 运行：python3 examples/24_pearson.py
"""合成Pearson例；含常量保护、删点和非线性反例。"""
import json
from math import sqrt

def details(x,y):
    if len(x)!=len(y) or len(x)<2:
        raise ValueError('need equal lengths >=2')
    n=len(x); mx=sum(x)/n; my=sum(y)/n
    dx=[v-mx for v in x]; dy=[v-my for v in y]
    sxx=sum(v*v for v in dx); syy=sum(v*v for v in dy)
    if sxx==0 or syy==0:
        raise ValueError('constant variable: r undefined')
    sxy=sum(a*b for a,b in zip(dx,dy))
    r=sxy/sqrt(sxx*syy)
    return dict(n=n,mean_x=mx,mean_y=my,dx=dx,dy=dy,Sxx=sxx,Syy=syy,Sxy=sxy,r=r)

def solve():
    x=[1,2,3,4,5]; y=[2,1,4,3,5]
    main=details(x,y)
    assert abs(main['r']-.8)<1e-12
    nonlinear=details([-2,-1,0,1,2],[4,1,0,1,4])
    assert nonlinear['r']==0
    try:
        details([1,1,1],[1,2,3])
    except ValueError:
        constant_guard=True
    else:
        raise AssertionError('constant guard failed')
    return dict(x=x,y=y,**main,t_illustration=main['r']*sqrt((len(x)-2)/(1-main['r']**2)),df=3,remove_last=details(x[:-1],y[:-1]),add_outlier=details(x+[20],y+[-20]),nonlinear=nonlinear,constant_guard_passed=constant_guard)

if __name__=='__main__':
    print(json.dumps(solve(),ensure_ascii=False,indent=2))
