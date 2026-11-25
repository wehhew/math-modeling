# 章节ID: 05_regression；第三方依赖: numpy；运行: python3 examples/05_regression.py
"""合成回归数据；只在训练集估计参数。运行: python3 05_regression.py"""
import json
import numpy as np

def main():
    x = np.arange(5., dtype=float)
    y = np.array([1., 2., 2., 4., 4.])
    A = np.column_stack([np.ones(len(x)), x])
    beta = np.linalg.lstsq(A, y, rcond=None)[0]
    xt, yt = np.array([5., 6.]), np.array([5., 7.])
    pred = beta[0] + beta[1]*xt
    train_sse = float(np.sum((y-A@beta)**2))
    rmse = float(np.sqrt(np.mean((yt-pred)**2)))
    baseline = float(np.sqrt(np.mean((yt-y.mean())**2)))
    r2 = float(1-np.sum((yt-pred)**2)/np.sum((yt-yt.mean())**2))
    assert np.allclose(beta, [1, .8]) and np.isclose(train_sse, .8)
    assert np.allclose(pred, [5, 5.8]) and np.isclose(rmse, np.sqrt(.72))
    print(json.dumps(dict(synthetic=True, train_x=x.tolist(), train_y=y.tolist(), test_x=xt.tolist(), test_y=yt.tolist(), intercept=float(beta[0]), slope=float(beta[1]), train_sse=train_sse, train_rmse=float(np.sqrt(train_sse/len(y))), test_predictions=pred.tolist(), test_rmse=rmse, baseline_rmse=baseline, test_r2=r2), ensure_ascii=False))
if __name__ == '__main__':
    main()
