"""Fit the single decision threshold on ALL training dates (unmasked rows) and write model_params.json."""
import sys,os,json; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *
TAU=0.72
P=panel[panel.y.notna() & ~panel.date.isin(masked)].copy(); ls=P.log_sig_eff.fillna(-9).values; y=P.y.values.astype(bool)
def sc(f):
    tp=(y&f).sum();fp=(~y&f).sum();fn=(y&~f).sum();Pp=tp/(tp+fp);R=tp/(tp+fn);return Pp,R,(1/(0.75/Pp+0.25/R))**.5
best=None
for t in np.quantile(ls,np.linspace(.5,.995,400)):
    Pp,R,s=sc(ls>t)
    if Pp>=TAU and (best is None or s>best[3]): best=(t,Pp,R,s)
t,Pp,R,s=best
print('threshold log_sig_eff=%.5f  (sigma_eff=%.4f, p_struct=%.3f)  train P=%.3f R=%.3f S=%.3f'%(t,np.exp(t),min(1,4*__import__('scipy.stats',fromlist=['norm']).norm.cdf(-0.02/np.exp(t))),Pp,R,s))
params['threshold_log_sig']=float(t); params['target_train_precision']=TAU
params['struct']=F.STRUCT
params['train_outcomes']=[[int(a),b,round(float(c),4),round(float(d),4)] for a,b,c,d in emb.values]
params.pop('spec',None); params.pop('threshold',None)
json.dump(params,open(os.path.join(SUB,'model_params.json'),'w'),separators=(',',':'))
print('model_params.json bytes',os.path.getsize(os.path.join(SUB,'model_params.json')))
