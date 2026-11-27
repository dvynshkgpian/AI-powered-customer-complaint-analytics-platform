import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *
P=panel.copy(); P['lpr']=np.log(P.prange/P.ivd); P['mlpr']=P.groupby('date').lpr.transform('median')
P=P[P.y.notna() & ~P.date.isin(masked)].copy(); P['ls']=P.log_sig_eff.fillna(-9)
P['mlpr']=P.mlpr.fillna(P.mlpr.median())-P.mlpr.median()
def sc(y,f):
    tp=(y&f).sum();fp=(~y&f).sum();fn=(y&~f).sum();Pp=tp/(tp+fp);R=tp/(tp+fn);return Pp,R,(1/(0.75/Pp+0.25/R))**.5
def best(s,tau=.7):
    y=P.y.values.astype(bool);b=0
    for t in np.quantile(s,np.linspace(.4,.995,300)):
        Pp,R,v=sc(y,s>t)
        if Pp>=tau: b=max(b,v)
    return b
for c in (0,0.1,0.2,0.3,0.4):
    s=P.ls.values+c*P.mlpr.values; print(c, round(best(s),3), round(best(s,.72),3))
