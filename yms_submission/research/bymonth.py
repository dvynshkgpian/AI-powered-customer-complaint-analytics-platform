import sys,os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *
P=panel[panel.y.notna() & ~panel.date.isin(masked)].copy(); P['ls']=P.log_sig_eff.fillna(-9); P['m']=P.date//100%100
t=np.quantile(P.ls,0.80)
P['f']=P.ls>t
g=P.groupby('m').apply(lambda x: pd.Series(dict(rate=x.y.mean(),flag=x.f.mean(),prec=x.y[x.f].mean() if x.f.any() else np.nan,mkt_lr=x.mkt_lr.mean(),realized_lr=np.log(x.max_move_pct/100/x.ivd).median(),n=len(x))))
print(g.round(3))
# is mkt_lr predictive of realized day log-ratio? slope
d=P.groupby('date').agg(mk=('mkt_lr','first'),re=('max_move_pct',lambda s: 0),).drop(columns='re')
d['re']=P.assign(r=np.log(P.max_move_pct/100/P.ivd)).groupby('date').r.median()
d=d.dropna(); print('corr',d.corr().iloc[0,1].round(3),' slope',np.polyfit(d.mk,d.re,1).round(3), 'resid sd',np.std(d.re-np.polyval(np.polyfit(d.mk,d.re,1),d.mk)).round(3))
