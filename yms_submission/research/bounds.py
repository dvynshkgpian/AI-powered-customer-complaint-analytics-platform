import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *
import datetime as dt
P=panel[panel.y.notna() & ~panel.date.isin(masked)].copy()
P['ls']=P.log_sig_eff.fillna(-9)
d=lambda x: dt.date(x//10000,x//100%100,x%100)
def last_tue(y,m):
    import calendar; c=calendar.monthcalendar(y,m); return max(w[1] for w in c if w[1])
P['expiry']=[d(x).weekday()==1 and d(x).day==last_tue(d(x).year,d(x).month) for x in P.date]
P['wk_tue']=[d(x).weekday()==1 for x in P.date]
print('expiry day rate',P.groupby('expiry').y.mean().round(3).to_dict(),' tuesday',P.groupby('wk_tue').y.mean().round(3).to_dict())
# residual check: does expiry add beyond struct?
import numpy as np
from model import logistic
def sc(y,f):
    tp=(y&f).sum();fp=(~y&f).sum();fn=(y&~f).sum();Pp=tp/(tp+fp);R=tp/(tp+fn);return Pp,R,(1/(0.75/Pp+0.25/R))**.5
def best(score):
    y=P.y.values.astype(bool);b=0
    for t in np.quantile(score,np.linspace(.4,.995,300)):
        Pp,R,s=sc(y,score>t)
        if Pp>=.7: b=max(b,s)
    return b
print('struct alone (in-sample, P>=.70):',round(best(P.ls.values),3))
# ORACLE: if the day's market shock were known pre-open (e.g. from GIFT Nifty / overnight markets)
day_shock=P.groupby('date').max_move_pct.transform('median')
for frac in (1.0,0.5,0.3):
    # partial knowledge: noisy version of the shock with corr ~frac
    rng=np.random.default_rng(0); ds=np.log(P.groupby('date').max_move_pct.median())
    noisy=frac*(ds-ds.mean())/ds.std()+np.sqrt(1-frac**2)*rng.standard_normal(len(ds))
    m=P.date.map(noisy)
    X=np.c_[P.ls.values,m.values]; X=(X-X.mean(0))/X.std(0)
    b=logistic(X,P.y.values,np.ones(len(P)),1.0); z=b[0]+X@b[1:]
    print('knowing day shock with corr %.1f -> best score @P>=.70: %.3f'%(frac,best(z)))
print('--- expiry/tuesday multiplier on sigma ---')
for c in (0,-0.05,-0.1,-0.15,-0.2):
    for e in (0,-0.1):
        s=P.ls.values+c*P.wk_tue.values+e*P.expiry.values
        print('tue %.2f expiry %.2f -> %.3f'%(c,e,best(s)))
