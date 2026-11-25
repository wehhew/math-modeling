# 章节ID：02_fuzzy
# 第三方依赖：无，仅Python标准库
# 运行：python3 examples/02_fuzzy.py
"""合成模糊综合评价：肩型/三角形划分，加权平均与max-min。"""
import json
from math import isclose

def membership(x):
    if not 0<=x<=100:
        raise ValueError('score must be in [0,100]')
    if x<=60:
        return [0.,0.,1.]
    if x<=80:
        return [0.,(x-60)/20,(80-x)/20]
    return [(x-80)/20,(100-x)/20,0.]

def solve():
    x=[85,75,60]
    w=[0.5,0.3,0.2]
    r=[membership(v) for v in x]
    b=[sum(w[i]*r[i][j] for i in range(3)) for j in range(3)]
    bmm=[max(min(w[i],r[i][j]) for i in range(3)) for j in range(3)]
    levels=[100,80,60]
    score=sum(b[j]*levels[j] for j in range(3))
    assert all(isclose(sum(row),1) for row in r)
    assert all(isclose(v,e) for v,e in zip(b,[.125,.6,.275]))
    assert isclose(score,77.)
    return dict(raw_scores=x,weights=w,R=r,weighted_average=b,grade_scores=levels,score=score,max_min=bmm,max_min_sum=sum(bmm))

if __name__=='__main__':
    print(json.dumps(solve(),ensure_ascii=False,indent=2))
