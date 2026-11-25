# 章节ID: 06_time_series；第三方依赖: numpy；运行: python3 examples/06_time_series.py
"""合成时序；ARIMA(0,1,0)+漂移的闭式高斯极大似然估计，不调用通用ARIMA库。"""
import json
import numpy as np

def fit_arima010_drift(history):
    # 差分独立同分布正态时，漂移MLE为差分均值；只使用历史。
    d = np.diff(history)
    drift = float(d.mean())
    sigma2 = float(np.mean((d-drift)**2))
    return drift, sigma2

def main():
    y = np.array([10.,12.,13.,15.,16.,18.,19.,21.,22.,24.])
    rows=[]
    for t in range(5, len(y)):
        hist=y[:t]
        drift, sigma2=fit_arima010_drift(hist)
        rows.append(dict(train_n=t, last=float(hist[-1]), drift=drift, sigma2_mle=sigma2, naive=float(hist[-1]), arima010_drift=float(hist[-1]+drift), actual=float(y[t])))
    mae_naive=float(np.mean([abs(r['actual']-r['naive']) for r in rows]))
    mae_drift=float(np.mean([abs(r['actual']-r['arima010_drift']) for r in rows]))
    drift, sigma2=fit_arima010_drift(y)
    forecast=[float(y[-1]+h*drift) for h in range(1,4)]
    assert np.isclose(mae_naive, 1.6) and np.isclose(mae_drift, .5342857142857143)
    assert np.allclose(forecast, [25.5555555556,27.1111111111,28.6666666667])
    print(json.dumps(dict(synthetic=True, series=y.tolist(), differences=np.diff(y).tolist(), rolling=rows, naive_mae=mae_naive, arima010_drift_mae=mae_drift, final_drift=drift, final_sigma2_mle=sigma2, future_h123=forecast), ensure_ascii=False))
if __name__ == '__main__':
    main()
