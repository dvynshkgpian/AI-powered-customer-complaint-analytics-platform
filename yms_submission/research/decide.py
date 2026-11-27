"""Honest evaluation of model + decision rule: threshold is chosen INSIDE each training fold
(to hit a target training precision), then applied to the held-out days."""
import sys,os,json; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from common import *
from model import _prep, logistic
P=panel[panel.y.notna() & ~panel.date.isin(masked)].copy()
dates=np.array(sorted(P.date.unique()))
def sc(y,f):
    tp=(y&f).sum();fp=(~y&f).sum();fn=(y&~f).sum();Pp=tp/(tp+fp) if tp+fp else 0;R=tp/(tp+fn) if tp+fn else 0
    return Pp,R,((1/(0.75/Pp+0.25/R))**.5 if Pp>0 and R>0 else 0)
def flags(df,p,t,cap):
    f=p>t
    if cap:
        r=pd.Series(p,index=df.index).groupby(df.date.values).rank(ascending=False,method='first').values
        f&=r<=cap
    return f
def pick_t(df,p,tau,cap):
    y=df.y.values.astype(bool); best=(-1,None)
    for t in np.quantile(p,np.linspace(0.4,0.995,240)):
        Pp,R,s=sc(y,flags(df,p,t,cap))
        if Pp>=tau and s>best[0]: best=(s,t)
    return best[1] if best[1] is not None else np.quantile(p,0.995)
def fitpred(tr,te,spec):
    f=spec['features']
    if f==['log_sig_eff']: return np.nan_to_num(tr.log_sig_eff.values,nan=-9), np.nan_to_num(te.log_sig_eff.values,nan=-9)
    Xtr,Xte=_prep(tr,te,f); b=logistic(Xtr,tr.y.values,np.ones(len(tr)),spec.get('lam',5))
    return b[0]+Xtr@b[1:], b[0]+Xte@b[1:]
def run(spec,tau,cap,mode,seeds):
    outs=[]
    for seed in range(seeds):
        if mode=='random':
            perm=np.random.default_rng(seed).permutation(dates); fold={d:i%5 for i,d in enumerate(perm)}
        else: fold={d:min(4,i*5//len(dates)) for i,d in enumerate(dates)}
        fo=P.date.map(fold).values
        for k in range(5):
            tr,te=P[fo!=k],P[fo==k]
            ptr,pte=fitpred(tr,te,spec); t=pick_t(tr,ptr,tau,cap)
            outs.append(te[['date','y']].assign(f=flags(te,pte,t,cap),seed=seed))
    o=pd.concat(outs); Pp,R,s=sc(o.y.values.astype(bool),o.f.values)
    rng=np.random.default_rng(7); g=[x for _,x in o.groupby(['seed','date'])]; bs=[]
    for _ in range(400):
        x=pd.concat([g[i] for i in rng.integers(0,len(g),41)]); bs.append(sc(x.y.values.astype(bool),x.f.values))
    bs=np.array(bs)
    return dict(P=Pp,R=R,S=s,pass_=np.mean(bs[:,0]>0.6),Sexp=np.mean(np.where(bs[:,0]>0.6,bs[:,2],0)),p10=np.quantile(bs[:,0],.1))
specs=json.loads(sys.argv[1]); mode=os.environ.get('CVMODE','random'); seeds=int(os.environ.get('SEEDS','3'))
taus=json.loads(os.environ.get('TAUS','[0.66,0.68,0.70,0.72]')); caps=json.loads(os.environ.get('CAPS','[0]'))
for spec in specs:
    for tau in taus:
        for cap in caps:
            r=run(spec,tau,cap,mode,seeds)
            print('%-14s %-6s tau=%.2f cap=%2d | P=%.3f R=%.3f S=%.3f | pass(41d)=%.2f  E[score|pass-or-0]=%.3f p10=%.3f'%(spec['name'],mode,tau,cap,r['P'],r['R'],r['S'],r['pass_'],r['Sexp'],r['p10']),flush=True)
