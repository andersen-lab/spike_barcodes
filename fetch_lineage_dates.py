"""
Fetch first/last USA collection dates (and total sequence counts) for every
real PANGO lineage referenced by the spike barcode sets, using the
outbreak.info Python package (GISAID-backed genomic data).

Unlike a per-lineage lookup (~5,900 requests), this uses
outbreak_data.all_lineage_prevalences(), which returns per-(date, lineage)
sequence counts for *all* circulating lineages in one location in a handful
of requests -- we scope to location='USA' to keep each response small, and
set other_threshold=0 (with nday_threshold at its server-enforced minimum
of 1) so no lineage gets bucketed into "Other" regardless of how rare it is.

Caveat: USA-only means a lineage that only ever circulated elsewhere will
show up with no dates here, even though it's a real lineage in the barcode
set. That's an accepted tradeoff for a much cheaper fetch, not a bug -- if
you need global coverage later, rerun with LOCATION = None handled as
'Global' (slower / bigger responses, not implemented here).

One-time setup (you do this, not this script -- requires a GISAID account):
    pip install python-outbreak-info
    python3 -c "from outbreak_data.authenticate_user import authenticate_new_user; authenticate_new_user()"
    # opens a browser, log in with your GISAID credentials, wait for
    # "Authenticated successfully!" -- this caches a token used by every
    # outbreak_data call below.

Then run (from the freyja_spike_barcodes directory):
    python3 fetch_lineage_dates.py

Output:
    lineage_dates.csv -- lineage, first_detected, last_detected, total_sequences
    (only for lineages actually observed in USA sequencing data)

This produces per-*real*-lineage dates. A separate follow-up step rolls these
up to the MRCA-collapsed group names used in spike_barcode_viewer.html (a
group's first/last-detected = min/max over its constituent real lineages).
"""
import sys
import yaml
import pandas as pd
from datetime import datetime, timedelta

from outbreak_data import outbreak_data as od

NT_GROUPS_YML = 'spike_nt_collapsed_groups.yml'
NT_BARCODE_CSV = 'spike_barcodes_nt.csv'
OUT_CSV = 'lineage_dates.csv'

# LOCATION = 'USA'
MAX_NDAYS = 2400          # ~6.6 years back from today -- covers pandemic start
CHUNK_NDAYS = 400         # fallback window size if the single big call truncates
DATE_COL_CANDIDATES = ['date', 'level_0', 'index']
LINEAGE_COL_CANDIDATES = ['lineage', 'pangolin_lineage', 'level_1']
COUNT_COL_CANDIDATES = ['lineage_count', 'total_count', 'count']


def master_lineage_list():
    """Recover the full set of real PANGO lineage names covered by the
    barcode pipeline: row labels of spike_barcodes_nt.csv that are singletons
    (already a real lineage name) plus every constituent member listed in
    spike_nt_collapsed_groups.yml for the rows that got merged."""
    groups = yaml.safe_load(open(NT_GROUPS_YML)) or {}
    row_labels = pd.read_csv(NT_BARCODE_CSV, index_col=0, usecols=[0]).index
    lineages = set()
    for label in row_labels:
        if label in groups:
            lineages.update(groups[label])
        else:
            lineages.add(label)
    return sorted(lineages)


def find_col(df, candidates, what):
    for c in candidates:
        if c in df.columns:
            return c
    raise ValueError(f'Could not find a {what} column among {df.columns.tolist()}')


def fetch_window(ndays):
    # nday_threshold has a server-side minimum of 1. other_threshold=0
    # doesn't actually stop bucketing -- a lineage with exactly 0 prevalence
    # on any single day (the common case at daily granularity for anything
    # rare) still counts as "at or below" 0 and gets swept into "Other".
    # -1 can never be met by a real (non-negative) prevalence, so nothing
    # ever qualifies for "Other".
    df = od.all_lineage_prevalences(ndays=ndays,
                                    nday_threshold=1, other_threshold=-1,
                                    cumulative=None)
    df = pd.DataFrame(df) if not isinstance(df, pd.DataFrame) else df
    # date/lineage sometimes come back as the (Multi)Index rather than
    # columns, depending on how the API structured 'results' -- bring them
    # back out as columns if so.
    if not isinstance(df.index, pd.RangeIndex):
        print(f'  [diag] index name(s): {df.index.names}, '
             f'sample: {df.index[:5].tolist()}')
        df = df.reset_index()
        print(f'  [diag] columns after reset_index: {df.columns.tolist()}')
    return df


def fetch_all_history():
    """Try one big call first; if the response looks truncated (doesn't
    actually reach back ndays days), fall back to merging successive
    larger windows, each contributing only the older slice a smaller
    window hadn't already covered."""
    print(f'Requesting global lineage prevalence, last {MAX_NDAYS} days...')
    df = fetch_window(MAX_NDAYS)
    print(f'  got {len(df)} rows, columns: {df.columns.tolist()}')
    if len(df) == 0:
        raise RuntimeError('Empty response -- check authentication.')

    date_col = find_col(df, DATE_COL_CANDIDATES, 'date')
    dates = pd.to_datetime(df[date_col])
    expected_earliest = datetime.now() - timedelta(days=MAX_NDAYS)
    actual_earliest = dates.min()
    span_days = (datetime.now() - actual_earliest).days
    print(f'  earliest date in response: {actual_earliest.date()} '
         f'({span_days} days back; requested {MAX_NDAYS})')

    if span_days >= MAX_NDAYS * 0.9:
        print('  looks complete, no chunking needed.')
        return df

    print('  looks truncated -- falling back to chunked windows...')
    frames = [df]
    covered_from = actual_earliest
    ndays = MAX_NDAYS
    while covered_from > expected_earliest:
        ndays += CHUNK_NDAYS
        print(f'  fetching larger window: ndays={ndays}...')
        df_big = fetch_window(ndays)
        date_col_big = find_col(df_big, DATE_COL_CANDIDATES, 'date')
        older = df_big[pd.to_datetime(df_big[date_col_big]) < covered_from]
        print(f'    +{len(older)} older rows '
             f'(earliest now {pd.to_datetime(df_big[date_col_big]).min().date()})')
        if len(older) == 0:
            print('    no new older data, stopping.')
            break
        frames.append(older)
        covered_from = pd.to_datetime(df_big[date_col_big]).min()
        if ndays > MAX_NDAYS * 4:
            print('    giving up on going further back.')
            break

    return pd.concat(frames, ignore_index=True)


if __name__ == '__main__':
    lineages = master_lineage_list()
    print(f'{len(lineages)} real PANGO lineages in the barcode set')
    lin_upper_to_orig = {lin.upper(): lin for lin in lineages}

    df = fetch_all_history()

    date_col = find_col(df, DATE_COL_CANDIDATES, 'date')
    lineage_col = find_col(df, LINEAGE_COL_CANDIDATES, 'lineage')
    count_col = next((c for c in COUNT_COL_CANDIDATES if c in df.columns), None)
    if count_col is None:
        print(f'  [warn] no recognized count column in {df.columns.tolist()}, '
             f'total_sequences will just be row counts')

    df = df.drop_duplicates()
    df['_dt'] = pd.to_datetime(df[date_col])
    df['_lin_orig'] = df[lineage_col].str.upper().map(lin_upper_to_orig)
    matched = df.dropna(subset=['_lin_orig'])
    print(f'{matched["_lin_orig"].nunique()} / {len(lineages)} barcode lineages '
         f'found in sequencing data')

    rows = []
    for lin, sub in matched.groupby('_lin_orig'):
        total = int(sub[count_col].sum()) if count_col else len(sub)
        rows.append({'lineage': lin,
                     'first_detected': sub['_dt'].min().date().isoformat(),
                     'last_detected': sub['_dt'].max().date().isoformat(),
                     'total_sequences': total,
                     'approximate': False})

    # GISAID cut off outbreak.info's data feed at some point, so any
    # lineage designated/circulating only after that point has no real
    # data above. Rather than leave those blank, approximate them as having
    # last been seen at the empirical cutoff -- the latest date we actually
    # observed across everything real in this fetch.
    cutoff_date = max(r['last_detected'] for r in rows)
    print(f'Empirical data cutoff (max date seen across real data): {cutoff_date}')

    found = {r['lineage'] for r in rows}
    n_approx = 0
    for lin in lineages:
        if lin not in found:
            rows.append({'lineage': lin, 'first_detected': cutoff_date,
                        'last_detected': cutoff_date, 'total_sequences': 0,
                        'approximate': True})
            n_approx += 1
    print(f'{n_approx} lineages had no data (post-cutoff or USA-absent) -- '
         f'filled with approximate date {cutoff_date}')

    out = pd.DataFrame(rows).sort_values('lineage')
    out.to_csv(OUT_CSV, index=False)
    print(f'Wrote {OUT_CSV} ({len(out)} lineages, '
         f'{(~out["approximate"]).sum()} with real dates, '
         f'{out["approximate"].sum()} approximate)')

