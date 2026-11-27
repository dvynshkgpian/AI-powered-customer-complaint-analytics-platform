import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *
P=panel[panel.ivd.notna()].copy()
P['r']=np.log(P.max_move_pct/100/P.ivd)
P['lpr']=np.log(P.prange/P.ivd)
d=P.groupby('date').agg(re=('r','median'),mk=('mkt_lr','first'),dv=('mkt_dvix','first'),pr=('lpr','median'),ab=('abs_pret_rel','median'),by=('breadth_y','first'),be=('breadth_ewm','first'),gd=('gapdays','first'),tue=('is_tue','first'),mi=('log_mkt_ivd','first'),t1=('term_1m','median'))
d=d[d.re.notna()]
print('days',len(d)); print(d.corr()['re'].round(3).to_dict())
def loo(cols):
    x=d[cols].copy(); x=x.fillna(x.median()); X=np.c_[np.ones(len(x)),x.values]; y=d.re.values; e=[]
    for i in range(len(y)):
        m=np.ones(len(y),bool); m[i]=False
        b=np.linalg.solve(X[m].T@X[m]+np.diag([0]+[1.0]*len(cols)),X[m].T@y[m]); e.append(y[i]-X[i]@b)
    return 1-np.var(e)/np.var(y)
for cols in (['mk'],['mk','pr'],['mk','dv'],['mk','pr','dv'],['mk','pr','dv','tue','gd'],['mk','pr','dv','mi'],['mk','pr','dv','t1'],['pr'],['mk','pr','dv','ab','by']):
    print(cols,'LOO R2=%.3f'%loo(cols))
