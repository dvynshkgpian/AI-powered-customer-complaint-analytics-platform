"""Feature engineering shared by predict.py and the offline research scripts.

Everything here is causal: a row dated D only uses info files dated <= D and realised
outcomes (labels) of days strictly before D.

Two sources of realised outcomes ("label history"):
  1. the training labels shipped with the kit (embedded in model_params.json), and
  2. outcomes RECONSTRUCTED from the info files themselves: the file of day Z (next trading day
     after Y) holds Y's high/low (phi/plo) and Y's close (pclose); Y's own file holds Y's previous
     close. So max_move(Y) is known at Z's open. During grading every earlier date (train AND
     earlier test dates) is visible, so the model keeps learning as the test period unfolds.
"""
import csv
import math
import os

import numpy as np
import pandas as pd

SQ252 = math.sqrt(252.0)
NUM_COLS = ['pclose', 'phi', 'plo', 'pvolume', 'mddv_20', 'vix', 'vix_1m', 'vix_3m', 'vix_6m',
            'vix_1y', 'vix_zscore_smooth', 'vix_zscore_raw']


def load_info(hist_dir, upto):
    frames = []
    for fn in sorted(os.listdir(hist_dir)):
        if not fn.endswith('_n50.info.csv'):
            continue
        d = int(fn[:8])
        if d > int(upto):
            continue
        frames.append(pd.read_csv(os.path.join(hist_dir, fn)))
    df = pd.concat(frames, ignore_index=True)
    df['date'] = df['date'].astype(int)
    for c in NUM_COLS:
        df[c] = pd.to_numeric(df[c], errors='coerce')
    return df


def reconstruct_labels(info, calendar):
    """max_move / up / down (in %) for every date Y whose next calendar day Z has a complete file."""
    nxt = {a: b for a, b in zip(calendar, calendar[1:])}
    by = {d: g.set_index('name') for d, g in info.groupby('date')}
    out = []
    for y, a in by.items():
        z = nxt.get(y)
        if z is None or z not in by:
            continue
        b = by[z]
        j = a[['pclose']].join(b[['phi', 'plo']], how='inner').dropna()
        if j.empty:
            continue
        up = (j.phi - j.pclose) / j.pclose * 100
        dn = (j.pclose - j.plo) / j.pclose * 100
        out.append(pd.DataFrame({'date': y, 'name': j.index, 'up': up.values, 'dn': dn.values}))
    if not out:
        return pd.DataFrame(columns=['date', 'name', 'up', 'dn', 'mm'])
    r = pd.concat(out, ignore_index=True)
    r['mm'] = np.maximum(r.up, r.dn)
    return r


def label_history(info, calendar, embedded, before):
    """Realised outcomes for dates < before: embedded training labels win, reconstruction fills gaps."""
    rec = reconstruct_labels(info, calendar)
    emb = pd.DataFrame(embedded, columns=['date', 'name', 'up', 'dn']) if embedded else rec.iloc[:0][['date', 'name', 'up', 'dn']]
    emb = emb.astype({'date': int})
    emb['mm'] = np.maximum(emb.up, emb.dn)
    key = set(zip(emb.date, emb.name))
    rec = rec[[k not in key for k in zip(rec.date, rec.name)]]
    h = pd.concat([emb, rec], ignore_index=True)
    return h[h.date < int(before)].sort_values(['date', 'name']).reset_index(drop=True)


def _ewm_by_stock(panel, col, halflife):
    """For each row, EWMA over the SAME stock's strictly-earlier values of `col` (NaN-skipping)."""
    return panel.groupby('name')[col].transform(
        lambda s: s.shift(1).ewm(halflife=halflife, min_periods=1, ignore_na=True).mean())


def build_panel(info, hist, calendar):
    """One row per (date, name) in `info`, with features. `hist` = realised outcomes known so far."""
    p = info.copy().sort_values(['date', 'name']).reset_index(drop=True)
    cal_idx = {d: i for i, d in enumerate(calendar)}
    prev_cal = {d: calendar[i - 1] for d, i in cal_idx.items() if i > 0}

    # --- option-implied quantities -------------------------------------------------------
    p['ivd'] = p.vix / 100 / SQ252                         # implied 1-day sd
    p['log_ivd'] = np.log(p.ivd)
    p['term_1m'] = np.log(p.vix / p.vix_1m)                # vol rising vs its month
    p['term_3m'] = np.log(p.vix / p.vix_3m)
    p['zspike'] = p.vix_zscore_raw - p.vix_zscore_smooth   # intraday spike not yet smoothed
    # day-over-day change in implied vol = event detector (earnings, news): previous file's vix
    prevfile = p[['date', 'name', 'vix', 'pclose']].rename(columns={'vix': 'vix_prev', 'pclose': 'pclose_prev', 'date': 'pd'})
    p['pd'] = p.date.map(prev_cal)
    p = p.merge(prevfile, on=['pd', 'name'], how='left')
    p['dvix'] = np.log(p.vix / p.vix_prev)
    # --- yesterday's price action (all in today's file, or yesterday's file) -------------
    p['prange'] = (p.phi - p.plo) / p.pclose
    p['log_prange_rel'] = np.log(p.prange / p.ivd)          # realised range vs implied sd
    p['pret'] = np.log(p.pclose / p.pclose_prev)            # yesterday close-to-close
    p['abs_pret_rel'] = p.pret.abs() / p.ivd
    p['close_loc'] = (p.pclose - p.plo) / (p.phi - p.plo)   # where yesterday closed in its range
    p['turn'] = np.log(p.pvolume / p.mddv_20)               # abnormal turnover yesterday
    # --- realised outcome history (strictly earlier days) ---------------------------------
    h = hist[['date', 'name', 'mm']].copy()
    p = p.merge(h.rename(columns={'mm': 'mm_hist'}), on=['date', 'name'], how='left')
    # NB: mm_hist on row D is D's OWN outcome only if D < `before`; it is shifted before use below.
    p['ratio_hist'] = (p.mm_hist / 100) / p.ivd             # realised max move / implied sd
    p['moved_hist'] = (p.mm_hist > 2).astype(float).where(p.mm_hist.notna())
    p['stk_ratio_ewm'] = np.log(_ewm_by_stock(p, 'ratio_hist', 10))
    p['stk_moved_ewm'] = _ewm_by_stock(p, 'moved_hist', 15)
    p['stk_mm_ewm'] = _ewm_by_stock(p, 'mm_hist', 5)
    # yesterday's own outcome for this stock (known at today's open from today's file)
    y = h.rename(columns={'date': 'pd', 'mm': 'mm_y'})
    p = p.merge(y, on=['pd', 'name'], how='left')
    # --- market regime (cross-section of the day) -----------------------------------------
    day = p.groupby('date').agg(mkt_ivd=('ivd', 'median'), mkt_dvix=('dvix', 'median'),
                                mkt_prange=('prange', 'median'), mkt_absret=('abs_pret_rel', 'median'))
    dh = h.assign(ok=h.mm > 2).merge(p[['date', 'name', 'ivd']], on=['date', 'name'], how='left')
    dh['r'] = dh.mm / 100 / dh.ivd
    dd = dh.groupby('date').agg(breadth=('ok', 'mean'), mkt_ratio=('r', 'median')).sort_index()
    # regime state at each calendar day = EWMA over outcome days strictly before it
    dates = sorted(p.date.unique())
    rows = []
    for d in dates:
        past = dd[dd.index < d]
        if len(past):
            w = 0.5 ** ((len(past) - 1 - np.arange(len(past))) / 3.0)  # half-life 3 outcome-days
            w2 = 0.5 ** ((len(past) - 1 - np.arange(len(past))) / 10.0)
            b = past.breadth.values
            r = np.log(past.mkt_ratio.values)
            rr = np.where(np.isfinite(r), r, np.nan)
            m = np.isfinite(rr)
            rows.append(dict(date=d,
                             breadth_y=b[-1] if past.index[-1] == prev_cal.get(d) else np.nan,
                             breadth_ewm=np.sum(w * b) / np.sum(w),
                             breadth_ewm10=np.sum(w2 * b) / np.sum(w2),
                             mkt_ratio_ewm=np.sum(w[m] * rr[m]) / np.sum(w[m]) if m.any() else np.nan,
                             mkt_ratio_ewm10=np.sum(w2[m] * rr[m]) / np.sum(w2[m]) if m.any() else np.nan))
        else:
            rows.append(dict(date=d))
    p = p.merge(day, left_on='date', right_index=True, how='left').merge(pd.DataFrame(rows), on='date', how='left')
    p['ivd_rank'] = p.groupby('date').ivd.rank(pct=True)
    p['log_mkt_ivd'] = np.log(p.mkt_ivd)
    # --- structural probability (reflection principle) ------------------------------------
    # Daily price ~ driftless Brownian path. P(path leaves +-a band) ~= 4*Phi(-a/sigma) (reflection
    # principle, both sides). sigma = option-implied 1-day sd, adjusted by
    #   * the market-wide realised/implied ratio over recent days (variance-risk-premium regime),
    #   * this stock's own habitual realised/implied ratio (shrunk), and
    #   * calendar days since the previous session (weekend/holiday news accumulates), and
    #   * a Tuesday (weekly-expiry) damping term.
    S = STRUCT
    lr = h.merge(p[['date', 'name', 'ivd']], on=['date', 'name'], how='left')
    lr['lr'] = np.log(lr.mm / 100 / lr.ivd)
    lr = lr.replace([np.inf, -np.inf], np.nan)
    dlr = lr.groupby('date').lr.median().dropna()
    mk = {}
    for d in dates:
        past = dlr[dlr.index < d]
        if len(past):
            w = 0.5 ** ((len(past) - 1 - np.arange(len(past))) / S['mkt_hl'])
            mk[d] = float(np.sum(w * past.values) / np.sum(w))
        else:
            mk[d] = S['mkt_prior']
    p['mkt_lr'] = p.date.map(mk)
    x = p[['date', 'name']].merge(lr[['date', 'name', 'lr']], on=['date', 'name'], how='left').sort_values(['name', 'date'])
    x['v'] = x.groupby('name').lr.transform(lambda s: s.shift(1).ewm(halflife=S['stk_hl'], min_periods=1, ignore_na=True).mean())
    p = p.merge(x[['date', 'name', 'v']].rename(columns={'v': 'stk_lr'}), on=['date', 'name'], how='left')
    p['stk_lr_dev'] = (p.stk_lr - p.groupby('date').stk_lr.transform('median')).fillna(0.0)
    import datetime as _dt
    _d = lambda d: _dt.date(d // 10000, d // 100 % 100, d % 100)
    p['gapdays'] = [(_d(d) - _d(prev_cal[d])).days if d in prev_cal else 1 for d in p.date]
    # Nifty weekly options expire on Tuesdays (since Sep-2025): dealer gamma hedging pins prices
    p['is_tue'] = [float(_d(d).weekday() == 1) for d in p.date]
    p['log_sig_eff'] = (np.log(p.ivd) + S['a'] * p.mkt_lr + S['b'] * p.stk_lr_dev
                        + 0.5 * np.log(1 + S['k'] * (p.gapdays - 1))
                        + S['tue'] * p.is_tue)
    from math import erf
    sig = np.exp(p.log_sig_eff)
    phi = 0.5 * (1 + np.vectorize(erf)((-0.02 / sig) / math.sqrt(2)))
    p['p_struct'] = np.clip(4 * phi, 1e-4, 1 - 1e-4)
    p['logit_struct'] = np.log(p.p_struct / (1 - p.p_struct))
    return p.drop(columns=['mm_hist', 'ratio_hist', 'moved_hist'])


STRUCT = dict(mkt_hl=5.0, a=0.75, stk_hl=20.0, b=0.5, k=0.2, tue=-0.10, mkt_prior=0.0)

FEATURES = ['log_ivd', 'term_1m', 'term_3m', 'vix_zscore_smooth', 'zspike', 'dvix',
            'log_prange_rel', 'abs_pret_rel', 'close_loc', 'turn',
            'stk_ratio_ewm', 'stk_moved_ewm', 'stk_mm_ewm', 'mm_y',
            'log_mkt_ivd', 'mkt_dvix', 'mkt_prange', 'mkt_absret',
            'breadth_y', 'breadth_ewm', 'breadth_ewm10', 'mkt_ratio_ewm', 'mkt_ratio_ewm10',
            'ivd_rank', 'logit_struct', 'log_sig_eff', 'gapdays', 'mkt_lr', 'stk_lr_dev']
