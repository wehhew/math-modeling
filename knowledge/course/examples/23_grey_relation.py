# 章节ID：23_grey_relation
# 第三方依赖：无，仅Python标准库
# 运行：python3 examples/23_grey_relation.py
"""合成灰关联决策，极差同向化，全局差极值，rho敏感性。"""
import json

def solve():
    x=[[80.,10.],[70.,6.],[90.,14.]]
    w=[.6,.4]
    benefit=[True,False]
    lo=[min(row[j] for row in x) for j in range(2)]
    hi=[max(row[j] for row in x) for j in range(2)]
    if any(a==b for a,b in zip(lo,hi)):
        raise ValueError('constant criterion: remove or specify policy')
    z=[[(row[j]-lo[j])/(hi[j]-lo[j]) if benefit[j] else (hi[j]-row[j])/(hi[j]-lo[j]) for j in range(2)] for row in x]
    reference=[1.,1.]
    delta=[[abs(reference[j]-row[j]) for j in range(2)] for row in z]
    dmin=min(map(min,delta)); dmax=max(map(max,delta))
    def grade(rho):
        if not 0<rho<=1:
            raise ValueError('rho must be in (0,1]')
        coeff=[[1. for _ in row] for row in delta] if dmax==0 else [[(dmin+rho*dmax)/(v+rho*dmax) for v in row] for row in delta]
        grades=[sum(w[j]*row[j] for j in range(2)) for row in coeff]
        return dict(coefficients=coeff,grades=grades)
    main=grade(.5)
    assert all(abs(a-b)<1e-12 for a,b in zip(main['grades'],[.5,.6,11/15]))
    return dict(X=x,weights=w,benefit=benefit,Z=z,reference=reference,delta=delta,delta_min=dmin,delta_max=dmax,rho=.5,**main,sensitivity={str(rho):grade(rho)['grades'] for rho in [.25,.5,1.]})

if __name__=='__main__':
    print(json.dumps(solve(),ensure_ascii=False,indent=2))
