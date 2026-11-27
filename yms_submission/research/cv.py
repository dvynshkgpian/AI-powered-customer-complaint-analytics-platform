import sys,os,json; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *
from model import _prep, logistic, decay_weights
from sklearn.metrics import roc_auc_score
P=panel[panel.y.notna() & ~panel.date.isin(masked)].copy()
P['lmm']=np.log(np.maximum(P.max_move_pct,0.05))
dates=sorted(P.date.unique()); K=5
blk={d:min(K-1,i*K//len(dates)) for i,d in enumerate(dates)}
P['blk']=P.date.map(blk)
MODE=os.environ.get('CVMODE','block'); SEEDS=int(os.environ.get('SEEDS','1'))
from scipy.stats import norm
def ols(X,y,w,lam):
    Xb=np.hstack([np.ones((len(X),1)),X]); pen=np.full(Xb.shape[1],lam); pen[0]=0
    return np.linalg.solve((Xb*w[:,None]).T@Xb+np.diag(pen),(Xb*w[:,None]).T@y)
def cv(spec):
  outs=[]
  for seed in range(SEEDS if MODE=='random' else 1):
    if MODE=='random':
        rng=np.random.default_rng(seed); perm=rng.permutation(dates); rb={d:i%K for i,d in enumerate(perm)}; P['blk']=P.date.map(rb)
    out=[]
    for b in range(K):
        tr,te=P[P.blk!=b],P[P.blk==b]
        Xtr,Xte=_prep(tr,te,spec['features']); w=np.ones(len(tr))
        if spec['model']=='logit':
            beta=logistic(Xtr,tr.y.values,w,spec.get('lam',5)); p=1/(1+np.exp(-(beta[0]+Xte@beta[1:])))
        elif spec['model']=='reg':
            beta=ols(Xtr,tr.lmm.values,w,spec.get('lam',5)); mu_tr=beta[0]+Xtr@beta[1:]; s=np.std(tr.lmm.values-mu_tr)
            p=norm.cdf((beta[0]+Xte@beta[1:]-np.log(2))/s)
        elif spec['model']=='lgbm':
            import lightgbm as lgb
            m=lgb.LGBMClassifier(n_estimators=spec.get('n',300),learning_rate=0.02,num_leaves=5,min_child_samples=80,subsample=0.8,subsample_freq=1,colsample_bytree=0.7,reg_lambda=10,verbose=-1).fit(Xtr,tr.y.values)
            p=m.predict_proba(Xte)[:,1]
        out.append(te[['date','name','y']].assign(p=p))
    outs.append(pd.concat(out).assign(seed=seed))
  return pd.concat(outs)
def sc(y,f):
    tp=(y&f).sum();fp=(~y&f).sum();fn=(y&~f).sum();Pp=tp/(tp+fp) if tp+fp else 0;R=tp/(tp+fn)
    return Pp,R,((1/(0.75/Pp+0.25/R))**.5 if Pp>0 and R>0 else 0)
def passprob(o,t,cap=None,nb=300):
    rng=np.random.default_rng(1); res=[]
    for seed,os_ in o.groupby('seed'):
        g=[x for _,x in os_.groupby('date')]
        for _ in range(nb//max(1,o.seed.nunique())):
            idx=rng.integers(0,len(g),41)  # a test-sized sample of 41 days
            x=pd.concat([g[i] for i in idx]); res.append(sc(x.y.values.astype(bool),x.p.values>t)[0])
    return np.mean(np.array(res)>0.6), np.quantile(res,0.1)
def best_at(o,target):
    # max score with pooled precision >= target
    y=o.y.values.astype(bool); best=(0,0,0,0)
    for t in np.arange(0.3,0.9,0.01):
        Pp,R,s=sc(y,o.p.values>t)
        if Pp>=target and s>best[2]: best=(Pp,R,s,t)
    return best+passprob(o,best[3])
specs=json.loads(sys.argv[1])
for spec in specs:
    o=cv(spec); y=o.y.values
    a=best_at(o,.65); b=best_at(o,.70)
    print('%-18s AUC %.4f | P>=.65: P=%.3f R=%.3f S=%.3f t=%.2f pass=%.2f p10=%.3f | P>=.70: P=%.3f R=%.3f S=%.3f t=%.2f pass=%.2f p10=%.3f'%((spec.get('name') or spec['model'])[:18],roc_auc_score(y,o.p),*a,*b))
