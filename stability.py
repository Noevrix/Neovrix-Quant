"""留段复核。逐一拿掉 26 周，检查候选改进能否保持。"""
import numpy as np
import pandas as pd
from gate import choose

def stable(day,weekly):
    if not choose(day,weekly):return False
    mature=weekly.loc[pd.to_datetime(weekly.date)<pd.Timestamp(day)-pd.Timedelta(days=112)].tail(104)
    x=mature.candidate.to_numpy()-mature.reference.to_numpy()
    b=x.reshape(4,26).sum(1)
    return bool(np.all(b.sum()-b>0))

if __name__=='__main__':
    t=pd.DataFrame(dict(date=pd.date_range('2021-01-01',periods=121,freq='7D'),reference=0.,candidate=1.))
    day=t.date.iloc[104]+pd.Timedelta(days=112)
    assert stable(day,t)
    t.loc[104:,'candidate']=-500
    assert stable(day,t)
    t.loc[:25,'candidate']=12
    t.loc[26:51,'candidate']=-5
    assert choose(day,t) and not stable(day,t)
    assert not stable(day,t.iloc[:103])
    print('留段复核与未来隔离测试通过')
