# 章节ID: 18_pca；第三方依赖: numpy；运行: python3 examples/18_pca.py
"""同量纲合成数据，不标准化；只在训练集求均值和主轴。"""
import json
import numpy as np

def main():
    X=np.array([[2.,0.],[0.,2.],[3.,1.],[1.,3.]])
    mean=X.mean(axis=0); C=X-mean
    covariance=C.T@C/(len(X)-1)
    eig,V=np.linalg.eigh(covariance)
    order=np.argsort(eig)[::-1]; eig=eig[order]; V=V[:,order]
    # 固定展示符号：每个方向中绝对值最大分量为正。等绝对值时可能受舍入影响，明确固定首分量为正。
    for j in range(V.shape[1]):
        if V[0,j]<0: V[:,j]*=-1
    scores=C@V[:,0]; reconstructed=scores[:,None]@V[:,0][None,:]+mean
    sse=float(np.sum((X-reconstructed)**2))
    test=np.array([[2.,2.]])
    test_score=(test-mean)@V[:,0]
    assert np.allclose(eig,[8/3,2/3]) and np.allclose(eig/eig.sum(),[.8,.2])
    assert np.allclose(V[:,0],[1/np.sqrt(2),-1/np.sqrt(2)]) and np.isclose(sse,2.)
    assert np.allclose(test_score,[0.])
    print(json.dumps(dict(synthetic=True,train=X.tolist(),train_mean=mean.tolist(),covariance_ddof1=covariance.tolist(),eigenvalues=eig.tolist(),first_axis=V[:,0].tolist(),explained_variance_ratio=(eig/eig.sum()).tolist(),first_scores=scores.tolist(),rank1_reconstruction=reconstructed.tolist(),reconstruction_sse=sse,reconstruction_mse_per_entry=sse/X.size,test=test.tolist(),test_first_score=test_score.tolist()),ensure_ascii=False))
if __name__ == '__main__':
    main()
