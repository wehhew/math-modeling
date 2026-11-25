# 章节ID: 19_kmeans；第三方依赖: numpy；运行: python3 examples/19_kmeans.py
"""同量纲合成点；NumPy实现Lloyd，多起点，固定种子，不保证全局最优。"""
import json
import numpy as np

def lloyd(X,k,seed,max_iter=100):
    rng=np.random.default_rng(seed)
    centers=X[rng.choice(len(X),k,replace=False)].copy()
    for iteration in range(1,max_iter+1):
        d2=((X[:,None,:]-centers[None,:,:])**2).sum(axis=2)
        labels=d2.argmin(axis=1)
        if any(np.sum(labels==j)==0 for j in range(k)):
            return None  # 本教学实现丢弃产生空簇的起点，非通用库的空簇修复。
        new=np.array([X[labels==j].mean(axis=0) for j in range(k)])
        if np.allclose(new,centers,rtol=0,atol=1e-12):
            centers=new
            break
        centers=new
    labels=(((X[:,None,:]-centers[None,:,:])**2).sum(axis=2)).argmin(axis=1)
    inertia=float(np.sum((X-centers[labels])**2))
    return inertia,centers,labels,iteration

def best_run(X,k):
    runs=[lloyd(X,k,s) for s in range(20)]
    good=[r for r in runs if r is not None]
    if not good: raise RuntimeError('所有起点均出现空簇')
    return min(good,key=lambda r:r[0]),len(good)

def main():
    X=np.array([[0.,0.],[0.,2.],[2.,0.],[8.,8.],[8.,10.],[10.,8.]])
    result,valid=best_run(X,2)
    inertia,centers,labels,iterations=result
    # 为展示排序中心并同步重编标签；标签整数本无顺序意义。
    order=np.argsort(centers[:,0]); inv=np.argsort(order)
    centers=centers[order]; labels=inv[labels]
    curve={str(k):best_run(X,k)[0][0] for k in [1,2,3]}
    test=np.array([[1.,1.],[9.,9.]])
    pred=(((test[:,None,:]-centers[None,:,:])**2).sum(axis=2)).argmin(axis=1)
    assert np.allclose(centers,[[2/3,2/3],[26/3,26/3]]) and np.isclose(inertia,32/3)
    assert labels.tolist()==[0,0,0,1,1,1] and pred.tolist()==[0,1]
    print(json.dumps(dict(synthetic=True,train=X.tolist(),k=2,seeds=list(range(20)),valid_initializations=valid,centers_sorted=centers.tolist(),labels_display=labels.tolist(),inertia=inertia,iterations_best=iterations,inertia_by_k=curve,test=test.tolist(),test_labels_display=pred.tolist()),ensure_ascii=False))
if __name__ == '__main__':
    main()
