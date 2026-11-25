# 章节ID: 17_normalization；第三方依赖: numpy；运行: python3 examples/17_normalization.py
"""合成数据；训练拟合变换参数，常数列分母设1，测试不裁剪。"""
import json
import numpy as np

def main():
    train=np.array([[1.,10.,7.],[3.,20.,7.],[5.,30.,7.]])
    test=np.array([[7.,40.,9.]])
    lo=train.min(axis=0); hi=train.max(axis=0)
    span=hi-lo; safe_span=np.where(span==0,1.,span)
    mean=train.mean(axis=0); std=train.std(axis=0,ddof=0)
    safe_std=np.where(std==0,1.,std)
    mm_train=(train-lo)/safe_span; mm_test=(test-lo)/safe_span
    z_train=(train-mean)/safe_std; z_test=(test-mean)/safe_std
    assert np.allclose(mm_test,[[1.5,1.5,2.]])
    assert np.allclose(z_test,[[np.sqrt(6),np.sqrt(6),2.]])
    assert np.allclose(mm_train[:,2],0) and np.allclose(z_train[:,2],0)
    assert np.allclose(mm_test*safe_span+lo,test)
    print(json.dumps(dict(synthetic=True,train=train.tolist(),test=test.tolist(),train_min=lo.tolist(),train_max=hi.tolist(),train_mean=mean.tolist(),train_std_ddof0=std.tolist(),safe_minmax_denominator=safe_span.tolist(),safe_standard_denominator=safe_std.tolist(),minmax_train=mm_train.tolist(),minmax_test=mm_test.tolist(),standard_train=z_train.tolist(),standard_test=z_test.tolist(),test_constant_column_shift=True),ensure_ascii=False))
if __name__ == '__main__':
    main()
