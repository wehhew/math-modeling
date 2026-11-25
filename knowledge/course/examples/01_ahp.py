# 章节ID：01_ahp
# 第三方依赖：无，仅Python标准库
# 运行：python3 examples/01_ahp.py
"""合成AHP示例；仅Python标准库；幂迭代求主特征向量。"""
import json

def solve():
    a=[[1.,3.,5.],[1/3,1.,2.],[1/5,1/2,1.]]
    n=len(a)
    assert all(abs(a[i][j]*a[j][i]-1)<1e-12 for i in range(n) for j in range(n))
    w=[1/n]*n
    for iteration in range(10000):
        aw=[sum(row[j]*w[j] for j in range(n)) for row in a]
        new=[v/sum(aw) for v in aw]
        if max(abs(new[i]-w[i]) for i in range(n))<1e-14:
            w=new
            break
        w=new
    else:
        raise RuntimeError('power iteration did not converge')
    aw=[sum(row[j]*w[j] for j in range(n)) for row in a]
    ratios=[aw[i]/w[i] for i in range(n)]
    lam=sum(ratios)/n
    ci=(lam-n)/(n-1)
    ri=0.58
    local=[[2/3,1/3],[1/3,2/3],[1/2,1/2]]
    scores=[sum(w[j]*local[j][i] for j in range(n)) for i in range(2)]
    residual=max(abs(aw[i]-lam*w[i]) for i in range(n))
    assert residual<1e-11 and abs(sum(w)-1)<1e-12
    assert abs(lam-3.00369459806364)<1e-10
    return dict(matrix=a, weights=w, Aw=aw, lambda_ratios=ratios, lambda_max=lam, CI=ci, RI=ri, CR=ci/ri, local_priorities=local, scores=scores, residual=residual)

if __name__=='__main__':
    print(json.dumps(solve(),ensure_ascii=False,indent=2))
