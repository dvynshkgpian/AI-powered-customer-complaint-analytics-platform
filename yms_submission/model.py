"""Model fitting: a time-decayed, L2-regularised logistic regression written in numpy
(no sklearn needed at grading time). Re-fitted from scratch for every date it predicts."""
import numpy as np


def _prep(tr, te, feats):
    Xtr = tr[feats].astype(float).values
    Xte = te[feats].astype(float).values
    med = np.nanmedian(Xtr, axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    Xtr = np.where(np.isfinite(Xtr), Xtr, med)
    Xte = np.where(np.isfinite(Xte), Xte, med)
    # winsorise at train 1/99% so one odd print cannot dominate
    lo, hi = np.percentile(Xtr, 1, axis=0), np.percentile(Xtr, 99, axis=0)
    Xtr, Xte = np.clip(Xtr, lo, hi), np.clip(Xte, lo, hi)
    mu, sd = Xtr.mean(0), Xtr.std(0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    return (Xtr - mu) / sd, (Xte - mu) / sd


def logistic(X, y, w, lam, iters=50):
    n, k = X.shape
    Xb = np.hstack([np.ones((n, 1)), X])
    beta = np.zeros(k + 1)
    pen = np.full(k + 1, lam); pen[0] = 0.0
    for _ in range(iters):
        z = np.clip(Xb @ beta, -30, 30)
        p = 1 / (1 + np.exp(-z))
        g = Xb.T @ (w * (p - y)) + pen * beta
        H = (Xb * (w * p * (1 - p))[:, None]).T @ Xb + np.diag(pen + 1e-9)
        step = np.linalg.solve(H, g)
        beta -= step
        if np.max(np.abs(step)) < 1e-7:
            break
    return beta


def decay_weights(dates, halflife):
    if not halflife:
        return np.ones(len(dates))
    u = np.unique(dates)
    rank = {d: i for i, d in enumerate(u)}
    age = np.array([len(u) - 1 - rank[d] for d in dates], dtype=float)
    return 0.5 ** (age / halflife)


def fit_predict(train, test, spec):
    tr = train[train.y.notna()]
    feats = spec['features']
    Xtr, Xte = _prep(tr, test, feats)
    w = decay_weights(tr.date.values, spec.get('halflife'))
    w = w * len(w) / w.sum()
    y = tr.y.values.astype(float)
    if spec.get('model', 'logit') == 'lgbm':
        import lightgbm as lgb
        m = lgb.LGBMClassifier(n_estimators=spec.get('n', 200), learning_rate=0.03, num_leaves=7,
                               min_child_samples=60, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, reg_lambda=5.0, verbose=-1)
        m.fit(Xtr, y, sample_weight=w)
        return m.predict_proba(Xte)[:, 1]
    beta = logistic(Xtr, y, w, spec.get('lam', 10.0))
    z = np.hstack([np.ones((len(Xte), 1)), Xte]) @ beta
    return 1 / (1 + np.exp(-z))
