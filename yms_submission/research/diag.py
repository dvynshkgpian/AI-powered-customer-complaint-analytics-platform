import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *
from sklearn.metrics import roc_auc_score
p=panel[panel.y.notna() & ~panel.date.isin(masked)]
print('rows unmasked',len(p))
for f in F.FEATURES:
    q=p[[f,'y']].dropna()
    print('%-20s n=%4d AUC=%.3f'%(f,len(q),roc_auc_score(q.y,q[f])))
def wd(f):
    a=[]
    for d,g in p.groupby('date'):
        g=g[[f,'y']].dropna()
        if g.y.nunique()==2 and len(g)>20: a.append(roc_auc_score(g.y,g[f]))
    return np.mean(a)
print('within-day AUC:',{f:round(wd(f),3) for f in ['log_ivd','logit_struct','stk_moved_ewm','stk_ratio_ewm','log_prange_rel','dvix','term_1m','turn','mm_y','abs_pret_rel','vix_zscore_smooth']})
d=p.groupby('date').agg(b=('y','mean'),ivd=('log_mkt_ivd','first'),by=('breadth_y','first'),be=('breadth_ewm','first'),be10=('breadth_ewm10','first'),mr=('mkt_ratio_ewm','first'),dv=('mkt_dvix','first'),pr=('mkt_prange','first'),ar=('mkt_absret','first'))
print(d.corr()['b'].round(3).to_dict())
