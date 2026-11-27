#!/usr/bin/env python3
"""Build user_historical_info.csv: calendar features known well before the open of each date.

  python prepare_user_historical_info.py --dates data/all_dates.txt --names data/n50_names.txt \
                                         --calendar model_params.json --out user_historical_info.csv

Columns
  gapdays     calendar days since the previous NSE session (weekend/holiday news accumulates)
  is_tuesday  Nifty weekly options expire on Tuesdays (since Sep 2025): expiry-day gamma pinning
  is_monthly_expiry  last Tuesday of the month: stock F&O expiry
All three are known from the exchange calendar long before 09:15 on the date (no look-ahead).

Extension hook (not used by the current model, because it could not be validated offline here):
pass --overnight CSV with columns date,<feature...> holding information published BEFORE 09:15 IST
on `date` (e.g. GIFT Nifty change at 09:00 vs Nifty's previous close, S&P 500 / Nasdaq previous-session
return, Nikkei/Kospi first-hour return). NOTES.md explains why this is the largest remaining lever.
"""
import argparse
import calendar as pycal
import csv
import datetime as dt
import json


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dates', default='data/all_dates.txt')
    ap.add_argument('--names', default='data/n50_names.txt')
    ap.add_argument('--calendar', default='model_params.json', help='json with "calendar": NSE session dates')
    ap.add_argument('--overnight', default=None, help='optional CSV date,<pre-open market features>')
    ap.add_argument('--out', default='user_historical_info.csv')
    a = ap.parse_args()
    dates = open(a.dates).read().split()
    names = open(a.names).read().split()
    cal = sorted(set(json.load(open(a.calendar))['calendar']) | {int(d) for d in dates})
    prev = {b: x for x, b in zip(cal, cal[1:])}
    d_ = lambda d: dt.date(d // 10000, d // 100 % 100, d % 100)

    extra, extra_cols = {}, []
    if a.overnight:
        with open(a.overnight, newline='') as f:
            r = csv.DictReader(f)
            extra_cols = [c for c in r.fieldnames if c != 'date']
            extra = {row['date']: [row[c] for c in extra_cols] for row in r}

    with open(a.out, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['date', 'name', 'gapdays', 'is_tuesday', 'is_monthly_expiry'] + extra_cols)
        for ds in dates:
            d = int(ds)
            day = d_(d)
            gap = (day - d_(prev[d])).days if d in prev else 1
            tue = int(day.weekday() == 1)
            last_tue = max(wk[1] for wk in pycal.monthcalendar(day.year, day.month) if wk[1])
            monthly = int(tue and day.day == last_tue)
            for n in names:
                w.writerow([ds, n, gap, tue, monthly] + extra.get(ds, [''] * len(extra_cols)))
    print('wrote %s: %d dates x %d names' % (a.out, len(dates), len(names)))


if __name__ == '__main__':
    main()
