# 章节ID: 08_markov；第三方依赖: numpy；运行: python3 examples/08_markov.py
"""合成二状态齐次马尔科夫链，行概率向量约定。"""
import json
import numpy as np

def main():
    counts=np.array([[8.,2.],[3.,7.]])
    P=counts/counts.sum(axis=1,keepdims=True)
    p0=np.array([1.,0.])
    p1=p0@P; p2=p0@np.linalg.matrix_power(P,2)
    A=np.vstack([P.T-np.eye(2),np.ones(2)])
    pi=np.linalg.lstsq(A,np.array([0.,0.,1.]),rcond=None)[0]
    p20=p0@np.linalg.matrix_power(P,20)
    flip=np.array([[0.,1.],[1.,0.]])
    flip_steps=[(p0@np.linalg.matrix_power(flip,n)).tolist() for n in range(1,5)]
    assert np.allclose(P.sum(axis=1),1) and np.allclose(p2,[.7,.3])
    assert np.allclose(pi,[.6,.4]) and np.allclose(pi@P,pi)
    assert np.allclose(np.array([.5,.5])@flip,[.5,.5])
    print(json.dumps(dict(synthetic=True, counts=counts.tolist(), P=P.tolist(), p0=p0.tolist(), p1=p1.tolist(), p2=p2.tolist(), stationary=pi.tolist(), p20=p20.tolist(), periodic_counterexample_steps=flip_steps),ensure_ascii=False))
if __name__ == '__main__':
    main()
