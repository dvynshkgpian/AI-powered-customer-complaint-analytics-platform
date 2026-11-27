import sys,os,json,itertools; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *
from scipy.stats import norm
from sklearn.metrics import roc_auc_score
import datetime as dt
pn=panel.copy()
dd=lambda d: dt.date(d//10000,d//100%100,d%100)
prevc={b:a for a,b in zip(cal,cal[1:])}
pn['gapdays']=pn.date.map(lambda d:(dd(d)-dd(prevc[d])).days if d in prevc else 1)
P=pn[pn.y.notna() & ~pn.date.isin(masked)].copy()
print('by gapdays', P.groupby('gapdays').y.agg(['mean','size']).round(3).to_dict())
# realised ratio r = mm/ivd per (date,name) from hist (train labels), for EWMAs with different halflives
h=hist.merge(pn[['date','name','ivd']],on=['date','name']); h['lr']=np.log(h.mm/100/h.ivd)
day=h.groupby("date").lr.median().dropna()
alld=sorted(pn.date.unique())
def mkt_ewm(hl):
    out={}
    for d in alld:
        past=day[day.index<d]
        if len(past)==0: out[d]=0; continue
        w=0.5**((len(past)-1-np.arange(len(past)))/hl); out[d]=np.sum(w*past.values)/w.sum()
    return pn.date.map(out)
def stk_ewm(hl):
    x=pn[['date','name']].merge(h[['date','name','lr']],how='left',on=['date','name'])
    x=x.sort_values(['name','date']); v=x.groupby('name').lr.transform(lambda s:s.shift(1).ewm(halflife=hl,min_periods=1,ignore_na=True).mean())
    x['v']=v; return pn[['date','name']].merge(x[['date','name','v']],on=['date','name'],how='left').v.values
def sc(y,f):
    tp=(y&f).sum();fp=(~y&f).sum();fn=(y&~f).sum();Pp=tp/(tp+fp) if tp+fp else 0;R=tp/(tp+fn)
    return Pp,R,((1/(0.75/Pp+0.25/R))**.5 if Pp>0 and R>0 else 0)
def evalp(p,y,dates,target=0.70):
    best=(0,0,0,0)
    for t in np.quantile(p,np.linspace(0.5,0.995,200)):
        Pp,R,s=sc(y,p>t)
        if Pp>=target and s>best[2]: best=(Pp,R,s,t)
    return best
MK={hl:mkt_ewm(hl) for hl in (2,3,5,8)}
SK={hl:stk_ewm(hl) for hl in (5,10,20,40)}
res=[]
mask=(pn.y.notna() & ~pn.date.isin(masked)).values
y=pn.y.values[mask].astype(bool)
for mh,a,sh,b,k in itertools.product((2,3,5,8),(0.5,0.75,1.0),(5,10,20,40),(0,0.25,0.5,0.75),(0,0.05,0.1,0.2)):
    ls=np.log(pn.ivd.values)+a*MK[mh].values+b*np.nan_to_num(SK[sh]-np.nanmedian(SK[sh]))+0.5*np.log(1+k*(pn.gapdays.values-1))
    s=ls[mask]
    ok=np.isfinite(s)
    Pp,R,S,t=evalp(np.where(ok,s,-9),y,None)
    res.append((S,Pp,R,mh,a,sh,b,k,roc_auc_score(y,np.where(ok,s,-9))))
r=pd.DataFrame(res,columns=['S','P','R','mh','a','sh','b','k','auc']).sort_values('S',ascending=False)
print(r.head(15).round(3).to_string(index=False))
print(r.groupby('k').S.max().round(3).to_dict(), r.groupby('b').S.max().round(3).to_dict(), r.groupby('mh').S.max().round(3).to_dict(), r.groupby('a').S.max().round(3).to_dict())
