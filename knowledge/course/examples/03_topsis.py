# 章节ID：03_topsis
# 第三方依赖：无，仅Python标准库
# 运行：python3 examples/03_topsis.py
"""合成TOPSIS，向量归一化后加权，理想解处理成本方向。"""
import json
from math import sqrt

def solve():
    x=[[80.,10.],[70.,6.],[90.,14.]]
    w=[.6,.4]
    benefit=[True,False]
    norms=[sqrt(sum(row[j]**2 for row in x)) for j in range(2)]
    if any(v==0 for v in norms):
        raise ValueError('zero-norm column')
    r=[[row[j]/norms[j] for j in range(2)] for row in x]
    v=[[row[j]*w[j] for j in range(2)] for row in r]
    plus=[(max if benefit[j] else min)(row[j] for row in v) for j in range(2)]
    minus=[(min if benefit[j] else max)(row[j] for row in v) for j in range(2)]
    dp=[sqrt(sum((row[j]-plus[j])**2 for j in range(2))) for row in v]
    dm=[sqrt(sum((row[j]-minus[j])**2 for j in range(2))) for row in v]
    if any(a+b==0 for a,b in zip(dp,dm)):
        raise ValueError('all effective alternatives coincide')
    c=[b/(a+b) for a,b in zip(dp,dm)]
    rank=sorted(range(3),key=lambda i:c[i],reverse=True)
    assert rank==[1,0,2]
    assert abs(c[0]-.5)<1e-12
    return dict(X=x,weights=w,benefit=benefit,column_norms=norms,R=r,V=v,ideal_plus=plus,ideal_minus=minus,D_plus=dp,D_minus=dm,C=c,rank=[['A','B','C'][i] for i in rank])

if __name__=='__main__':
    print(json.dumps(solve(),ensure_ascii=False,indent=2))
