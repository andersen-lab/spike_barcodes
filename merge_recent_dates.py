"""
Merge more-recent lineage observation dates from lineages_countByCollectionDate.json
into lineage_dates.csv (produced by fetch_lineage_dates.py).

The JSON is { "YYYY-MM": [{"lineage": ..., "count": ..., ...}, ...], ... } --
monthly PANGO lineage counts, apparently from a source that isn't capped by
the GISAID/outbreak.info cutoff that limited the original fetch (which
stopped at 2024-12-10). Any month bucket after the current month is treated
as a data artifact and ignored (a single stray "2027-07" entry was present
when this was written).

For each lineage:
  - if the JSON shows it in some month, that's real (non-approximate)
    evidence -- first_detected = first day of its earliest month there,
    last_detected = last day of its latest month there.
  - if the existing row was only an approximate/imputed placeholder, the
    JSON-derived dates replace it outright (the placeholder wasn't real to
    begin with).
  - if the existing row already had real data, we widen the interval:
    min() of the two first_detecteds, max() of the two last_detecteds.
  - lineages absent from the JSON are left exactly as they were.

Run after fetch_lineage_dates.py (and before build_viewer.py):
    python3 merge_recent_dates.py
"""
import calendar
import json
from datetime import datetime

import pandas as pd

DATES_CSV = 'lineage_dates.csv'
RECENT_JSON = 'lineages_countByCollectionDate.json'


def month_bounds(month_key):
    """'YYYY-MM' -> (first day iso, last day iso)."""
    year, month = map(int, month_key.split('-'))
    last_day = calendar.monthrange(year, month)[1]
    return f'{year:04d}-{month:02d}-01', f'{year:04d}-{month:02d}-{last_day:02d}'


def load_recent_lineage_intervals():
    with open(RECENT_JSON) as f:
        data = json.load(f)
    current_month = datetime.now().strftime('%Y-%m')

    intervals = {}  # lineage -> [first_month_key, last_month_key]
    for month_key in sorted(data.keys()):
        if month_key > current_month:
            print(f'  skipping future/anomalous month bucket: {month_key}')
            continue
        for row in data[month_key]:
            lin = row['lineage']
            if lin not in intervals:
                intervals[lin] = [month_key, month_key]
            else:
                if month_key < intervals[lin][0]:
                    intervals[lin][0] = month_key
                if month_key > intervals[lin][1]:
                    intervals[lin][1] = month_key

    out = {}
    for lin, (first_month, last_month) in intervals.items():
        d0, _ = month_bounds(first_month)
        _, d1 = month_bounds(last_month)
        out[lin] = (d0, d1)
    return out


def main():
    df = pd.read_csv(DATES_CSV)
    recent = load_recent_lineage_intervals()
    print(f'{len(recent)} lineages with data in {RECENT_JSON}')

    n_replaced = 0   # approximate placeholder -> real data
    n_widened = 0    # real data extended further in either direction
    n_unmatched = 0  # in JSON but not in our lineage universe at all

    lineage_set = set(df['lineage'])
    for lin in recent:
        if lin not in lineage_set:
            n_unmatched += 1

    for i, row in df.iterrows():
        lin = row['lineage']
        if lin not in recent:
            continue
        new_first, new_last = recent[lin]
        if bool(row['approximate']):
            df.at[i, 'first_detected'] = new_first
            df.at[i, 'last_detected'] = new_last
            df.at[i, 'approximate'] = False
            n_replaced += 1
        else:
            old_first, old_last = row['first_detected'], row['last_detected']
            widened = False
            if new_first < old_first:
                df.at[i, 'first_detected'] = new_first
                widened = True
            if new_last > old_last:
                df.at[i, 'last_detected'] = new_last
                widened = True
            if widened:
                n_widened += 1

    print(f'{n_replaced} approximate placeholders replaced with real dates')
    print(f'{n_widened} existing real date ranges widened')
    print(f'{n_unmatched} lineages in the JSON were not in our barcode universe (ignored)')

    still_approx = int(df['approximate'].sum())
    print(f'{still_approx} lineages remain approximate (no data in either source)')

    df.to_csv(DATES_CSV, index=False)
    print(f'Updated {DATES_CSV} in place')


if __name__ == '__main__':
    main()
