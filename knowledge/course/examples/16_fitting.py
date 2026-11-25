# 章节ID: 16_fitting；第三方依赖: numpy；运行: python3 examples/16_fitting.py
"""合成含偏离点的数据；比较最小二乘拟合与严格插值，不声称测试性能。"""
import json
import numpy as np
from numpy.polynomial.polynomial import polyfit, polyval

def main():
    x=np.array([-2.,-1.,0.,1.,2.]); y=np.array([4.,1.,1.,1.,4.])
    c2=polyfit(x,y,2); c4=polyfit(x,y,4)
    f2=polyval(x,c2); f4=polyval(x,c4)
    query=np.array([.5,3.])
    sse2=float(np.sum((y-f2)**2)); sse4=float(np.sum((y-f4)**2))
    assert np.allclose(c2,[17/35,0,6/7]) and np.isclose(sse2,18/35)
    assert np.allclose(c4,[1,0,-.25,0,.25]) and np.allclose(polyval(query,c4),[.953125,19])
    print(json.dumps(dict(synthetic=True,x=x.tolist(),y=y.tolist(),quadratic_coefficients_low_to_high=c2.tolist(),quartic_coefficients_low_to_high=c4.tolist(),quadratic_fitted=f2.tolist(),quartic_fitted=f4.tolist(),quadratic_sse=sse2,quartic_sse=sse4,query=query.tolist(),quadratic_query=polyval(query,c2).tolist(),quartic_query=polyval(query,c4).tolist()),ensure_ascii=False))
if __name__ == '__main__':
    main()
