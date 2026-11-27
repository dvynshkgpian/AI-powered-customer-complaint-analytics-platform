import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *
P=panel[panel.y.notna() & ~panel.date.isin(masked)].copy(); P['ls']=P.log_sig_eff.fillna(-9)
dates=sorted(P.date.unique())
def sc(y,f):
    tp=(y&f).sum();fp=(~y&f).sum();fn=(y&~f).sum();Pp=tp/(tp+fp) if tp+fp else 0;R=tp/(tp+fn) if tp+fn else 0
    return Pp,R,((1/(0.75/Pp+0.25/R))**.5 if Pp>0 and R>0 else 0)
def pick(df,tau,w):
    y=df.y.values.astype(bool); best=(-1,None); ls=df.ls.values
    for t in np.quantile(ls,np.linspace(.5,.99,150)):
        f=ls>t; tp=np.sum(w*(y&f)); fp=np.sum(w*(~y&f)); fn=np.sum(w*(y&~f))
        if tp+fp==0: continue
        Pp=tp/(tp+fp); R=tp/(tp+fn); s=(1/(0.75/Pp+0.25/R))**.5
        if Pp>=tau and s>best[0]: best=(s,t)
    return best[1]
static_t=pick(P,0.70,np.ones(len(P)))
for H in (None,60,30,15):
  for tau in (0.70,0.72):
    fl=[]
    for i,d in enumerate(dates):
        if i<20: continue
        past=P[P.date<d]; ages=pd.Series(range(i)[::-1],index=dates[:i]); age=past.date.map(ages).values
        w=np.ones(len(past)) if H is None else 0.5**(age/H)
        t=pick(past,tau,w); te=P[P.date==d]; fl.append(te.assign(f=te.ls.values>t))
    o=pd.concat(fl); print('H=%s tau=%.2f  P=%.3f R=%.3f S=%.3f'%(H,tau,*sc(o.y.values.astype(bool),o.f.values)))
o=P[P.date.isin(dates[20:])]; print('static in-sample t (reference, optimistic): P=%.3f R=%.3f S=%.3f'%sc(o.y.values.astype(bool),o.ls.values>static_t))
