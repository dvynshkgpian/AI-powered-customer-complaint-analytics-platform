#!/usr/bin/env python3
"""Predict, for one trading day, which Nifty-50 stocks will trade > 2% away from the previous close.

  python predict.py --date YYYYMMDD --historical-info DIR --user-historical-info FILE --out-dir DIR

Model (see NOTES.md): a structural volatility model, not a black-box classifier.
  sigma_eff = implied 1-day sd (stock option VIX / sqrt 252)
              x exp(a * market realised/implied log-ratio, EWMA over recent sessions)   <- regime
              x exp(b * this stock's habitual realised/implied log-ratio, vs the day's median)
              x sqrt(1 + k * (calendar days since last session - 1))                     <- weekends
              x exp(tue * is_tuesday)                                                    <- expiry pinning
  P(leave the +-2% band) ~= 4 * Phi(-2% / sigma_eff)   (reflection principle, both sides)
Flag the stock when sigma_eff exceeds one threshold chosen on the training dates for 72% precision.

The realised outcomes that drive the regime/stock terms are rebuilt from the info files on every run
(day Z's file holds day Z-1's high/low/close), so during grading the model keeps learning from every
day before the one it predicts, including earlier test days, and adapts to calmer or wilder regimes.
"""
import argparse
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--date', required=True)
    ap.add_argument('--historical-info', required=True)
    ap.add_argument('--user-historical-info', default=None)
    ap.add_argument('--out-dir', required=True)
    a = ap.parse_args()
    D = int(a.date)
    os.makedirs(a.out_dir, exist_ok=True)
    out = os.path.join(a.out_dir, a.date + '.predictions.csv')

    import csv
    with open(os.path.join(a.historical_info, a.date + '_n50.info.csv'), newline='') as f:
        names = [r['name'] for r in csv.DictReader(f)]

    preds = {n: False for n in names}
    try:
        import numpy as np
        import features as F
        P = json.load(open(os.path.join(HERE, 'model_params.json')))
        F.STRUCT.update(P['struct'])
        cal = sorted(set(P['calendar']) | {D})
        info = F.load_info(a.historical_info, D)
        hist = F.label_history(info, cal, P['train_outcomes'], before=D)   # outcomes strictly before D
        panel = F.build_panel(info, hist, cal)
        today = panel[panel.date == D]
        for n, ls in zip(today.name, today.log_sig_eff):
            preds[n] = bool(np.isfinite(ls) and ls > P['threshold_log_sig'])
    except Exception as e:  # never leave a date without a file: fall back to the plain implied-vol rule
        print('model failed (%s); using implied-vol fallback' % e, file=sys.stderr)
        with open(os.path.join(a.historical_info, a.date + '_n50.info.csv'), newline='') as f:
            for r in csv.DictReader(f):
                try:
                    preds[r['name']] = float(r['vix']) / 100 / math.sqrt(252) > 0.0215
                except (TypeError, ValueError):
                    pass

    with open(out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['name', 'prediction'])
        for n in names:
            w.writerow([n, preds[n]])


if __name__ == '__main__':
    main()
