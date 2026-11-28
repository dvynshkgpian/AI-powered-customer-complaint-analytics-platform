"""Walk-forward research on the TRAINING dates only (never reads evaluator/data test labels).

For each training date D (after a warm-up), fit on training rows dated < D, predict D.
Pooled out-of-fold predictions are then used to choose the model and the decision threshold.
"""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings('ignore')
HERE = os.path.dirname(os.path.abspath(__file__))
SUB = os.path.dirname(HERE)
KIT = SUB if os.path.isdir(os.path.join(SUB, 'data')) else os.path.dirname(SUB)
sys.path.insert(0, SUB)
import features as F  # noqa: E402
from model import fit_predict  # noqa: E402

params = json.load(open(os.path.join(SUB, 'model_params.json')))
cal = params['calendar']
lab = pd.read_csv(os.path.join(KIT, 'data', 'train_labels.csv'))
emb = lab.rename(columns={'up_move_pct': 'up', 'down_move_pct': 'dn'})[['date', 'name', 'up', 'dn']]
info = F.load_info(os.path.join(KIT, 'data', 'historical_info'), 99999999)
hist = F.label_history(info, cal, emb.values.tolist(), 99999999)
panel = F.build_panel(info, hist, cal)
panel = panel.merge(lab[['date', 'name', 'moved']], on=['date', 'name'], how='left')
panel['y'] = panel.moved.astype(float)


def run(spec, warm=30):
    dates = sorted(panel.date.unique())
    oof = []
    for d in dates[warm:]:
        tr = panel[(panel.date < d)]
        te = panel[panel.date == d]
        p = fit_predict(tr, te, spec)
        oof.append(te[['date', 'name', 'y']].assign(p=p))
    return pd.concat(oof, ignore_index=True)


def score(y, f):
    tp = (y & f).sum(); fp = (~y & f).sum(); fn = (y & ~f).sum()
    P = tp / (tp + fp) if tp + fp else 0.0
    R = tp / (tp + fn) if tp + fn else 0.0
    s = (1 / (0.75 / P + 0.25 / R)) ** 0.5 if P > 0 and R > 0 else 0.0
    return P, R, s


def threshold_table(o, ts=np.arange(0.40, 0.81, 0.025), nboot=500, seed=0):
    rng = np.random.default_rng(seed)
    days = o.date.unique()
    g = {d: x for d, x in o.groupby('date')}
    rows = []
    for t in ts:
        y = o.y.values.astype(bool); f = o.p.values > t
        P, R, s = score(y, f)
        # day-block bootstrap: rows of one day share the market shock, so resample DAYS
        bs = []
        for _ in range(nboot):
            pick = rng.choice(days, len(days))
            x = pd.concat([g[d] for d in pick])
            bs.append(score(x.y.values.astype(bool), x.p.values > t)[0])
        rows.append(dict(t=round(t, 3), prec=P, rec=R, score=s, flag=f.mean(),
                         p_lo10=np.quantile(bs, 0.10), pr_pass=np.mean(np.array(bs) > 0.6)))
    return pd.DataFrame(rows)


if __name__ == '__main__':
    specs = json.loads(sys.argv[1]) if len(sys.argv) > 1 else [{'model': 'logit', 'features': F.FEATURES, 'halflife': 40, 'lam': 10.0}]
    for spec in specs:
        o = run(spec)
        from sklearn.metrics import roc_auc_score, log_loss
        print('== spec', spec, ' AUC %.4f  logloss %.4f  n=%d' % (roc_auc_score(o.y, o.p), log_loss(o.y, np.clip(o.p, 1e-4, 1 - 1e-4)), len(o)))
        print(threshold_table(o, nboot=200).round(3).to_string(index=False))
