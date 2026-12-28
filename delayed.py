"""滚动学习各预测器的组合。只允许超过 112 个自然日的历史周进入拟合。"""
import numpy as np
import pandas as pd
from scipy.special import ndtri
from scipy.stats import rankdata

def normal(a):
    return ndtri((rankdata(a)-.5)/len(a))

def design(z,e,small,a,b,risk):
    # 所有列只使用当期横截面。
    return np.column_stack([normal(z),e,*[normal(v) for v in small.T],
                            *[normal(v) for v in a.T],*[normal(v) for v in b.T],normal(risk)])

def moment(day,x,y):
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('出现无效值')
    y=y-y.mean()
    y=np.sign(y)*np.abs(y)**1.5
    if not y.std()>0:raise ValueError('目标没有变化')
    return (pd.Timestamp(day),x.T@x/len(x),x.T@(y/y.std())/len(y))

def fit(day,history,window,reg):
    day=pd.Timestamp(day)
    usable=[r for r in history if (day-r[0]).days>112][-window:]
    if len(usable)<52:return None,None
    if any(a[0]>=b[0] for a,b in zip(usable,usable[1:])):
        raise ValueError('日期重复或乱序')
    gram=np.mean([v[1] for v in usable],0)
    rhs=np.mean([v[2] for v in usable],0)
    beta=np.linalg.solve(gram+np.eye(len(rhs))*reg,rhs)
    return beta,usable[-1][0]

def candidates(day,x,history):
    base=x[:,:2].mean(1)
    values={'equal':base}
    cuts=[]
    for window,reg in [(78,.5),(156,1.),(260,.25)]:
        beta,cut=fit(day,history,window,reg)
        if cut is not None:cuts.append(cut)
        fitted=base if beta is None else normal(x@beta)
        values['ridge'+str(window)]=.55*base+.45*fitted
    values['pooled']=np.mean(list(values.values())[1:],0)
    return values,max(cuts).date().isoformat() if cuts else ''
