from delayed import fit
import pandas as pd
import numpy as np

def test():
    dt=pd.Timestamp('2025-06-01')
    def row(days):return dt-pd.Timedelta(days=days),np.eye(2),np.ones(2)
    past=[row(i) for i in range(164,112,-1)]
    assert fit(dt,past[1:]+[row(112)],260,.25)==(None,None)
    w,last=fit(dt,past+[row(112),row(0),row(-1)],260,.25)
    assert last==row(113)[0] and np.allclose(w,.8)
    try:fit(dt,past[::-1],260,.25)
    except ValueError:pass
    else:raise AssertionError('日期顺序未校验')
    print('历史边界、未来数据隔离和乱序检查通过')
if __name__=='__main__':test()
