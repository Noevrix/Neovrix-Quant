"""延迟反馈的候选开关。输入为等频的每周配对分数，越大越好。"""
import numpy as np
import pandas as pd

def choose(day,weekly):
    d=pd.to_datetime(weekly.date,errors='raise')
    if d.isna().any() or not d.is_unique or not d.is_monotonic_increasing:
        raise ValueError('日期必须按周有序且唯一')
    settled=weekly.loc[d < pd.Timestamp(day)-pd.Timedelta(days=112)].tail(104)
    if len(settled)<104:return False
    x=settled.candidate.to_numpy(float)-settled.reference.to_numpy(float)
    if not np.isfinite(x).all():raise ValueError('已成熟分数缺失')
    gains=x.reshape(4,26).mean(1)
    return bool((gains>0).sum()>=3 and x.mean()>0)

if __name__=='__main__':
    t=pd.DataFrame(dict(date=pd.date_range('2020-01-03',periods=120,freq='7D'),reference=0.,candidate=1.))
    day=t.date.iloc[104]+pd.Timedelta(days=112)
    assert choose(day,t)
    t.loc[104:,'candidate']=-1000
    assert choose(day,t)
    t.loc[:51,'candidate']=-1
    assert not choose(day,t)
    assert not choose(day,t.iloc[:103])
    print('已通过延迟、未来扰动、分段和冷启动检查')
