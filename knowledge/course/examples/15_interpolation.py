# 章节ID: 15_interpolation
# 依赖: Python 3标准库；不需要第三方库
# 运行: python3 examples/15_interpolation.py
"""合成插值例；标准库精确分数，拒绝区间外查询。"""
from fractions import Fraction as F
import json
X = [F(0), F(1), F(2)]
Y = [F(1), F(2), F(5)]

def lagrange(x):
    total = F(0)
    for i in range(len(X)):
        term = Y[i]
        for j in range(len(X)):
            if j != i:
                term *= (x-X[j])/(X[i]-X[j])
        total += term
    return total

def interval(x):
    if not X[0] <= x <= X[-1]:
        raise ValueError("outside interpolation interval")
    return 0 if x <= X[1] else 1

def linear(x):
    i = interval(x)
    t = (x-X[i])/(X[i+1]-X[i])
    return (1-t)*Y[i]+t*Y[i+1]

# 仅实现正文三节点自然样条，不冒充通用求解器。
M = [F(0), F(3), F(0)]
def natural_spline(x):
    i = interval(x)
    h = X[i+1]-X[i]
    a, b = X[i+1]-x, x-X[i]
    return M[i]*a**3/(6*h)+M[i+1]*b**3/(6*h)+(Y[i]-M[i]*h*h/6)*a/h+(Y[i+1]-M[i+1]*h*h/6)*b/h

assert len(set(X)) == len(X)
assert all(lagrange(x)==y and linear(x)==y and natural_spline(x)==y for x,y in zip(X,Y))
q = F(3,2)
assert lagrange(q)==F(13,4)
assert linear(q)==F(7,2)
assert natural_spline(q)==F(53,16)
# 端点二阶导数0；内点二阶导数3，左右一阶导数均为2。
left_derivative = (Y[1]-Y[0]) + (M[0]+2*M[1])/6
right_derivative = (Y[2]-Y[1]) - (2*M[1]+M[2])/6
assert left_derivative == right_derivative == 2
rejected = False
try:
    linear(F(3))
except ValueError:
    rejected = True
assert rejected
print(json.dumps({"nodes":[[int(x),int(y)] for x,y in zip(X,Y)],"query":1.5,"lagrange":float(lagrange(q)),"piecewise_linear":float(linear(q)),"natural_cubic":float(natural_spline(q)),"second_derivatives":[int(m) for m in M],"node_checks":True,"spline_derivative_continuity":True,"out_of_range_rejected":rejected},ensure_ascii=False,sort_keys=True))
