import json
import os
import re
import numpy as np
import yaml
import pandas as pd
from scipy.cluster.hierarchy import linkage, optimal_leaf_ordering, leaves_list
from scipy.spatial.distance import pdist

NT_CSV = 'spike_barcodes_nt.csv'
AA_CSV = 'spike_barcodes_aa.csv'
NT_GROUPS_YML = 'spike_nt_collapsed_groups.yml'
AA_GROUPS_YML = 'spike_aa_collapsed_groups.yml'
LINEAGE_DATES_CSV = 'lineage_dates.csv'
OUT_HTML = 'spike_barcode_viewer.html'

SNP_RE = re.compile(r'^([A-Za-z])(\d+)([A-Za-z])$')
AA_RE = re.compile(r'^S:([A-Z*])(\d+)([A-Z*])$')


def load_dates():
    df = pd.read_csv(LINEAGE_DATES_CSV)
    dates = {}
    for _, row in df.iterrows():
        f, l, ax = row['first_detected'], row['last_detected'], bool(row['approximate'])
        if pd.isna(f) or pd.isna(l):
            continue
        dates[row['lineage']] = (f, l, ax)
    return dates


def rollup_dates(members, dates):
    have = [dates[m] for m in members if m in dates]
    if not have:
        return None, None, False
    d0 = min(h[0] for h in have)
    d1 = max(h[1] for h in have)
    ax = any(h[2] for h in have if h[0] == d0 or h[1] == d1)
    return d0, d1, ax


def compute_cluster_order(arr_bool):
    """Hierarchical-clustering leaf order (Jaccard distance, average linkage,
    optimal leaf ordering) over an already row-ordered boolean matrix.
    Returns a permutation of range(n_rows) indexing into that same order."""
    n_rows = arr_bool.shape[0]
    if n_rows < 3:
        return list(range(n_rows))
    dist = pdist(arr_bool, metric='jaccard')
    dist = np.nan_to_num(dist, nan=0.0)  # two all-zero rows -> defined as identical
    Z = linkage(dist, method='average')
    Z = optimal_leaf_ordering(Z, dist)
    return [int(x) for x in leaves_list(Z)]


def build_dataset(csv_path, groups_yml_path, kind, dates):
    df = pd.read_csv(csv_path, index_col=0)
    groups = yaml.safe_load(open(groups_yml_path)) or {}
    cols = list(df.columns)
    arr = df.values
    n_rows, n_cols = arr.shape

    # per-row sparse indices of present mutations
    row_idx = [list(map(int, (arr[i] != 0).nonzero()[0])) for i in range(n_rows)]
    counts = [len(r) for r in row_idx]

    order = sorted(range(n_rows), key=lambda i: (counts[i], df.index[i]))

    print('  clustering rows (Jaccard distance, average linkage, optimal leaf order)...')
    cluster_order = compute_cluster_order(arr[order].astype(bool))

    lineages = []
    n_grouped = 0
    n_dated = 0
    for i in order:
        name = df.index[i]
        members = groups.get(name, [name])
        d0, d1, ax = rollup_dates(members, dates)
        entry = {'n': name, 'm': row_idx[i]}
        if len(members) > 1:
            entry['g'] = members
            n_grouped += 1
        if d0 is not None:
            entry['d0'] = d0
            entry['d1'] = d1
            if ax:
                entry['ax'] = True
            n_dated += 1
        lineages.append(entry)
    print(f'  {n_grouped} / {n_rows} rows are collapsed groups (>1 member)')
    print(f'  {n_dated} / {n_rows} rows have first/last-detected dates')

    col_meta = []
    for c in cols:
        if kind == 'nt':
            ref, pos, alt = SNP_RE.match(c).groups()
            col_meta.append({'l': c, 'p': int(pos)})
        else:
            ref, pos, alt = AA_RE.match(c).groups()
            col_meta.append({'l': c, 'p': int(pos)})

    col_present_count = [int((arr[:, j] != 0).sum()) for j in range(n_cols)]
    for j, cm in enumerate(col_meta):
        cm['c'] = col_present_count[j]

    return {
        'muts': col_meta,
        'lineages': lineages,
        'nRows': n_rows,
        'nCols': n_cols,
        'clusterOrder': cluster_order,
    }


print('Loading lineage dates...')
dates = load_dates()
print(f'  {len(dates)} real lineages with dates')

print('Building nt dataset...')
nt_data = build_dataset(NT_CSV, NT_GROUPS_YML, 'nt', dates)
print(f"  {nt_data['nRows']} x {nt_data['nCols']}")

print('Building aa dataset...')
aa_data = build_dataset(AA_CSV, AA_GROUPS_YML, 'aa', dates)
print(f"  {aa_data['nRows']} x {aa_data['nCols']}")

data_json = json.dumps({'nt': nt_data, 'aa': aa_data}, separators=(',', ':'))
print(f'Embedded JSON size: {len(data_json) / 1e6:.2f} MB')

TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Freyja Spike Barcode Viewer</title>
<style>
:root {
  color-scheme: light;
  --surface-1:      #fcfcfb;
  --page:           #f9f9f7;
  --text-primary:   #0b0b0b;
  --text-secondary: #52514e;
  --text-muted:     #898781;
  --gridline:       #e1e0d9;
  --baseline:       #c3c2b7;
  --border:         rgba(11,11,11,0.10);
  --accent-100:     #cde2fb;
  --accent-450:     #2a78d6;
  --accent-550:     #1c5cab;
  --accent-700:     #0d366b;
  --warn:           #eda100;
}
@media (prefers-color-scheme: dark) {
  :root:where(:not([data-theme="light"])) {
    color-scheme: dark;
    --surface-1:      #1a1a19;
    --page:           #0d0d0d;
    --text-primary:   #ffffff;
    --text-secondary: #c3c2b7;
    --text-muted:     #898781;
    --gridline:       #2c2c2a;
    --baseline:       #383835;
    --border:         rgba(255,255,255,0.10);
    --accent-100:     #17324f;
    --accent-450:     #3987e5;
    --accent-550:     #5aa0ec;
    --accent-700:     #b7d3f6;
    --warn:           #c98500;
  }
}
:root[data-theme="dark"] {
  color-scheme: dark;
  --surface-1:      #1a1a19;
  --page:           #0d0d0d;
  --text-primary:   #ffffff;
  --text-secondary: #c3c2b7;
  --text-muted:     #898781;
  --gridline:       #2c2c2a;
  --baseline:       #383835;
  --border:         rgba(255,255,255,0.10);
  --accent-100:     #17324f;
  --accent-450:     #3987e5;
  --accent-550:     #5aa0ec;
  --accent-700:     #b7d3f6;
  --warn:           #c98500;
}
* { box-sizing: border-box; }
html, body {
  margin: 0; padding: 0; height: 100%;
  background: var(--page);
  color: var(--text-primary);
  font: 13px/1.4 system-ui, -apple-system, "Segoe UI", sans-serif;
}
#app { display: flex; flex-direction: column; height: 100vh; }

header {
  padding: 14px 18px 10px;
  border-bottom: 1px solid var(--border);
  background: var(--surface-1);
}
h1 { font-size: 16px; margin: 0 0 2px; font-weight: 600; }
.subtitle { color: var(--text-secondary); font-size: 12px; }

.toolbar {
  display: flex; align-items: center; gap: 18px;
  padding: 10px 18px; background: var(--surface-1);
  border-bottom: 1px solid var(--border);
  flex-wrap: wrap;
}
.toolbar .group { display: flex; align-items: center; gap: 8px; }
.toolbar label { color: var(--text-secondary); font-size: 12px; }

.tabbtn {
  border: 1px solid var(--border); background: transparent;
  color: var(--text-secondary); padding: 6px 12px; border-radius: 6px;
  font-size: 13px; cursor: pointer;
}
.tabbtn.active { background: var(--accent-450); color: #fff; border-color: var(--accent-450); }

input[type=text], input[type=date] {
  border: 1px solid var(--baseline); border-radius: 6px; padding: 5px 8px;
  font-size: 12px; background: var(--surface-1); color: var(--text-primary);
}
input[type=text] { width: 190px; }
input[type=range] { width: 120px; }

.iconbtn, .presetbtn {
  border: 1px solid var(--baseline); background: var(--surface-1);
  color: var(--text-primary); border-radius: 6px; padding: 4px 9px; cursor: pointer;
  font-size: 12px;
}
.iconbtn:hover, .presetbtn:hover { background: var(--accent-100); }
.presetbtn.active { background: var(--accent-450); color: #fff; border-color: var(--accent-450); }

main { flex: 1; display: flex; min-height: 0; }

.gridwrap { flex: 1; display: grid; grid-template-columns: 220px 1fr; grid-template-rows: 90px 1fr; min-width: 0; min-height: 0; }
.corner { grid-column: 1; grid-row: 1; background: var(--surface-1); border-bottom: 1px solid var(--border); border-right: 1px solid var(--border);
  display: flex; align-items: flex-end; justify-content: flex-start; padding: 6px 8px; color: var(--text-muted); font-size: 11px; }
.colaxis { grid-column: 2; grid-row: 1; position: relative; overflow: hidden; background: var(--surface-1); border-bottom: 1px solid var(--border); }
.rowaxis { grid-column: 1; grid-row: 2; position: relative; overflow: hidden; background: var(--surface-1); border-right: 1px solid var(--border); }
.canvaswrap { grid-column: 2; grid-row: 2; position: relative; overflow: auto; background: var(--surface-1); }
.spacer { position: relative; }
#heatCanvas { position: sticky; top: 0; left: 0; display: block; image-rendering: pixelated; cursor: crosshair; }

.axislabel { position: absolute; white-space: nowrap; font-size: 10px; color: var(--text-secondary); pointer-events: none; }
.collabel { transform-origin: left center; }
.rowlabel { left: 6px; }

aside {
  width: 320px; flex-shrink: 0; border-left: 1px solid var(--border);
  background: var(--surface-1); padding: 14px; overflow-y: auto;
}
aside h2 { font-size: 13px; margin: 0 0 8px; }
aside h3 { font-size: 11px; margin: 0 0 6px; color: var(--text-secondary); text-transform: uppercase; letter-spacing: .03em; }
.selName { font-size: 14px; font-weight: 600; margin-bottom: 2px; }
.selMeta { color: var(--text-secondary); font-size: 11px; margin-bottom: 10px; }
.approxNote { color: var(--warn); font-size: 11px; margin-bottom: 8px; }
.badges { display: flex; flex-wrap: wrap; gap: 4px; }
.badge {
  background: var(--accent-100); color: var(--accent-700);
  border-radius: 4px; padding: 2px 6px; font-size: 11px;
  font-variant-numeric: tabular-nums;
}
.badge.member { background: var(--gridline); color: var(--text-secondary); }
.empty-hint { color: var(--text-muted); font-size: 12px; }
.section { margin-top: 12px; padding-top: 10px; border-top: 1px solid var(--border); }
.obLink {
  display: inline-block; margin-bottom: 10px;
  background: var(--accent-450); color: #fff; text-decoration: none;
  border-radius: 6px; padding: 5px 10px; font-size: 12px;
}
.obLink:hover { background: var(--accent-550); }

#tooltip {
  position: fixed; pointer-events: none; z-index: 50;
  background: var(--text-primary); color: var(--surface-1);
  padding: 6px 9px; border-radius: 6px; font-size: 12px;
  max-width: 300px; display: none; line-height: 1.5;
}
#tooltip b { font-variant-numeric: tabular-nums; }
#tooltip .dim { opacity: .7; }

footer {
  padding: 8px 18px; border-top: 1px solid var(--border);
  color: var(--text-muted); font-size: 11px; background: var(--surface-1);
  display: flex; justify-content: space-between; gap: 12px; flex-wrap: wrap;
}
footer a { color: var(--text-secondary); }

.legend { display: flex; align-items: center; gap: 6px; color: var(--text-secondary); font-size: 12px; }
.legend .sw { width: 12px; height: 12px; border-radius: 2px; background: var(--accent-450); display: inline-block; }
</style>
</head>
<body>
<div id="app">
  <header>
    <h1>Freyja Spike Barcode Viewer</h1>
    <div class="subtitle">Spike-only mutation barcodes, lineages collapsed to their most-recent-common-ancestor where spike sequences are identical (see andersen-lab/Freyja utils.py collapse_barcodes)</div>
  </header>
  <div class="toolbar">
    <div class="group">
      <button class="tabbtn" id="tabNt">Nucleotide (spike SNPs)</button>
      <button class="tabbtn" id="tabAa">Amino acid (nonsynonymous)</button>
    </div>
    <div class="group">
      <label for="lineageSearch">Lineage group</label>
      <input type="text" id="lineageSearch" list="lineageList" placeholder="e.g. BA.2.86-like">
      <datalist id="lineageList"></datalist>
    </div>
    <div class="group">
      <label for="mutSearch">Mutation</label>
      <input type="text" id="mutSearch" list="mutList" placeholder="e.g. S:N501Y">
      <datalist id="mutList"></datalist>
    </div>
    <div class="group">
      <label>Observed</label>
      <button class="presetbtn" id="presetAll">All time</button>
      <button class="presetbtn active" id="preset12mo">Last 12 months</button>
      <input type="date" id="filterStart">
      <span style="color:var(--text-muted)">–</span>
      <input type="date" id="filterEnd">
    </div>
    <div class="group">
      <label>Row order</label>
      <button class="presetbtn active" id="orderCount">Mutation count</button>
      <button class="presetbtn" id="orderCluster">Clustered</button>
    </div>
    <div class="group">
      <label for="zoom">Zoom</label>
      <button class="iconbtn" id="zoomOut">–</button>
      <input type="range" id="zoom" min="2" max="16" value="5">
      <button class="iconbtn" id="zoomIn">+</button>
    </div>
    <div class="legend"><span class="sw"></span> mutation present</div>
  </div>
  <main>
    <div class="gridwrap">
      <div class="corner" id="cornerLabel">rows × cols</div>
      <div class="colaxis" id="colAxis"></div>
      <div class="rowaxis" id="rowAxis"></div>
      <div class="canvaswrap" id="canvasWrap">
        <div class="spacer" id="spacer">
          <canvas id="heatCanvas"></canvas>
        </div>
      </div>
    </div>
    <aside>
      <h2>Selection</h2>
      <div id="selPanel"><div class="empty-hint">Click a cell, or search a lineage / mutation above, to see full detail here.</div></div>
    </aside>
  </main>
  <footer>
    <div>Rows sorted by ascending mutation count (rough temporal proxy), then name. Columns sorted by genome / codon position. Dates are most recent GISAID collection dates (USA); lineages with no post-cutoff data are shown with an approximate date.</div>
    <div>Full matrices also available as CSV alongside this file (spike_barcodes_nt.csv, spike_barcodes_aa.csv).</div>
  </footer>
</div>
<div id="tooltip"></div>
<script>
const DATA = __DATA_JSON__;

const state = {
  kind: 'nt',
  cell: 5,
  hoverRow: -1,
  hoverCol: -1,
  selRow: -1,
  selCol: -1,
  filterStart: isoDaysAgo(365),
  filterEnd: isoDaysAgo(0),
  rowOrder: 'count', // 'count' (ascending mutation count) or 'cluster' (Jaccard/avg-linkage leaf order)
};

let grid = null; // { lineages, muts, nRows, nCols, visible, posOf, clusterOrder }

function activeData() { return DATA[state.kind]; }

function computeVisible() {
  const s = state.filterStart || '0000-00-00';
  const e = state.filterEnd || '9999-99-99';
  const filtering = !!(state.filterStart || state.filterEnd);
  const baseOrder = state.rowOrder === 'cluster' ? grid.clusterOrder : null; // null = natural 0..n-1
  const n = grid.lineages.length;
  const vis = [];
  for (let k = 0; k < n; k++) {
    const i = baseOrder ? baseOrder[k] : k;
    const lin = grid.lineages[i];
    if (!filtering) { vis.push(i); continue; }
    const d0 = lin.d0, d1 = lin.d1;
    if (d0 === undefined) continue; // no date data at all -- hidden under any active filter
    if (d1 >= s && d0 <= e) vis.push(i);
  }
  grid.visible = vis;
  const posOf = new Map();
  vis.forEach((origIdx, pos) => posOf.set(origIdx, pos));
  grid.posOf = posOf;

  // column filtering: with no date filter, show every mutation column as
  // before (visibleCols = null is a fast-path meaning "identity mapping").
  // With a filter active, only show columns that at least one *currently
  // visible* row actually carries -- otherwise a narrow date window leaves
  // mostly-empty columns cluttering the view.
  if (!filtering) {
    grid.visibleCols = null;
    grid.colPosOf = null;
    return;
  }
  const colSet = new Set();
  for (const origIdx of vis) {
    for (const c of grid.lineages[origIdx].m) colSet.add(c);
  }
  const visibleCols = Array.from(colSet).sort((a, b) => a - b);
  grid.visibleCols = visibleCols;
  const colPosOf = new Map();
  visibleCols.forEach((origIdx, pos) => colPosOf.set(origIdx, pos));
  grid.colPosOf = colPosOf;
}

function nVisCols() { return grid.visibleCols ? grid.visibleCols.length : grid.nCols; }
function colIdxAt(pos) { return grid.visibleCols ? grid.visibleCols[pos] : pos; }
function colPosOfIdx(idx) { return grid.visibleCols ? grid.colPosOf.get(idx) : idx; }

function buildGrid() {
  grid = activeData();
  computeVisible();
}

function css(name) { return getComputedStyle(document.documentElement).getPropertyValue(name).trim(); }

const canvas = document.getElementById('heatCanvas');
const ctx = canvas.getContext('2d');
const canvasWrap = document.getElementById('canvasWrap');
const spacer = document.getElementById('spacer');
const colAxis = document.getElementById('colAxis');
const rowAxis = document.getElementById('rowAxis');
const tooltip = document.getElementById('tooltip');

function resizeCanvasToViewport() {
  const rect = canvasWrap.getBoundingClientRect();
  canvas.width = Math.max(200, Math.floor(rect.width));
  canvas.height = Math.max(200, Math.floor(rect.height));
}

function updateSpacerSize() {
  const w = nVisCols() * state.cell;
  const h = grid.visible.length * state.cell;
  spacer.style.width = w + 'px';
  spacer.style.height = h + 'px';
}

function updateCornerLabel() {
  const totalRows = grid.nRows, shownRows = grid.visible.length;
  const totalCols = grid.nCols, shownCols = nVisCols();
  const label = (shownRows === totalRows && shownCols === totalCols)
    ? (totalRows + ' groups × ' + totalCols + ' muts')
    : (shownRows + ' / ' + totalRows + ' groups × ' + shownCols + ' / ' + totalCols + ' muts');
  document.getElementById('cornerLabel').textContent = label;
}

function draw() {
  const w = canvas.width, h = canvas.height;
  ctx.clearRect(0, 0, w, h);
  const surface = css('--surface-1');
  ctx.fillStyle = surface;
  ctx.fillRect(0, 0, w, h);

  const scrollTop = canvasWrap.scrollTop;
  const scrollLeft = canvasWrap.scrollLeft;
  const cell = state.cell;
  const nVisible = grid.visible.length;

  const nVCols = nVisCols();
  const posStart = Math.max(0, Math.floor(scrollTop / cell) - 2);
  const posEnd = Math.min(nVisible, Math.ceil((scrollTop + h) / cell) + 2);
  const colPosStart = Math.max(0, Math.floor(scrollLeft / cell) - 2);
  const colPosEnd = Math.min(nVCols, Math.ceil((scrollLeft + w) / cell) + 2);

  ctx.fillStyle = css('--accent-450');
  for (let pos = posStart; pos < posEnd; pos++) {
    const lin = grid.lineages[grid.visible[pos]];
    const y = pos * cell - scrollTop;
    for (const c of lin.m) {
      const colPos = colPosOfIdx(c);
      if (colPos === undefined || colPos < colPosStart || colPos >= colPosEnd) continue;
      const x = colPos * cell - scrollLeft;
      ctx.fillRect(x, y, Math.max(1, cell - (cell > 3 ? 1 : 0)), Math.max(1, cell - (cell > 3 ? 1 : 0)));
    }
  }

  // selection highlight (only if the selected row/col is currently visible)
  if (state.selRow >= 0 && grid.posOf.has(state.selRow)) {
    const pos = grid.posOf.get(state.selRow);
    const y = pos * cell - scrollTop;
    if (y > -cell && y < h) {
      ctx.strokeStyle = css('--accent-700');
      ctx.lineWidth = 1;
      ctx.strokeRect(0.5, y + 0.5, w, cell - 1);
    }
  }
  if (state.selCol >= 0) {
    const colPos = colPosOfIdx(state.selCol);
    if (colPos !== undefined) {
      const x = colPos * cell - scrollLeft;
      if (x > -cell && x < w) {
        ctx.strokeStyle = css('--accent-700');
        ctx.lineWidth = 1;
        ctx.strokeRect(x + 0.5, 0.5, cell - 1, h);
      }
    }
  }
  // hover highlight
  if (state.hoverRow >= 0 && state.hoverCol >= 0) {
    const x = state.hoverCol * cell - scrollLeft;
    const y = state.hoverRow * cell - scrollTop;
    ctx.strokeStyle = css('--text-primary');
    ctx.lineWidth = 1;
    ctx.strokeRect(x + 0.5, y + 0.5, cell - 1, cell - 1);
  }

  drawAxes(scrollTop, scrollLeft, posStart, posEnd, colPosStart, colPosEnd);
}

function drawAxes(scrollTop, scrollLeft, posStart, posEnd, colPosStart, colPosEnd) {
  rowAxis.innerHTML = '';
  colAxis.innerHTML = '';
  const cell = state.cell;
  if (cell >= 9) {
    for (let pos = posStart; pos < posEnd; pos++) {
      const y = pos * cell - scrollTop;
      if (y < -cell || y > rowAxis.clientHeight) continue;
      const div = document.createElement('div');
      div.className = 'axislabel rowlabel';
      div.style.top = (y + cell / 2 - 5) + 'px';
      div.textContent = grid.lineages[grid.visible[pos]].n;
      rowAxis.appendChild(div);
    }
  }
  if (cell >= 9) {
    for (let colPos = colPosStart; colPos < colPosEnd; colPos++) {
      const x = colPos * cell - scrollLeft;
      if (x < -cell || x > colAxis.clientWidth) continue;
      const div = document.createElement('div');
      div.className = 'axislabel collabel';
      div.style.left = (x + cell / 2) + 'px';
      div.style.bottom = '4px';
      div.style.transform = 'rotate(-60deg)';
      div.textContent = grid.muts[colIdxAt(colPos)].l;
      colAxis.appendChild(div);
    }
  }
}

let rafPending = false;
function requestDraw() {
  if (rafPending) return;
  rafPending = true;
  requestAnimationFrame(() => { rafPending = false; draw(); });
}

canvasWrap.addEventListener('scroll', () => {
  colAxis.scrollLeft = canvasWrap.scrollLeft;
  requestDraw();
});

window.addEventListener('resize', () => { resizeCanvasToViewport(); requestDraw(); });

function posColRowFromEvent(ev) {
  const rect = canvas.getBoundingClientRect();
  const x = ev.clientX - rect.left + canvasWrap.scrollLeft;
  const y = ev.clientY - rect.top + canvasWrap.scrollTop;
  const colPos = Math.floor(x / state.cell); // visual column slot, not the original column index
  const pos = Math.floor(y / state.cell);
  return { colPos, pos };
}

function dateRangeText(lin) {
  if (lin.d0 === undefined) return 'no date data';
  const range = lin.d0 === lin.d1 ? lin.d0 : (lin.d0 + ' – ' + lin.d1);
  return range + (lin.ax ? ' (approx.)' : '');
}

canvas.addEventListener('mousemove', (ev) => {
  const { colPos, pos } = posColRowFromEvent(ev);
  if (pos < 0 || pos >= grid.visible.length || colPos < 0 || colPos >= nVisCols()) {
    tooltip.style.display = 'none';
    if (state.hoverRow !== -1) { state.hoverRow = -1; state.hoverCol = -1; requestDraw(); }
    return;
  }
  state.hoverRow = pos; state.hoverCol = colPos;
  const lin = grid.lineages[grid.visible[pos]];
  const col = colIdxAt(colPos);
  const present = lin.m.includes(col);
  const mut = grid.muts[col];
  tooltip.style.display = 'block';
  tooltip.style.left = (ev.clientX + 14) + 'px';
  tooltip.style.top = (ev.clientY + 14) + 'px';
  let html = '<b>' + escapeHtml(lin.n) + '</b><br>' + escapeHtml(mut.l) +
    (present ? ' — present' : ' — absent') +
    '<br><span class="dim">' + lin.m.length + ' spike muts · observed ' + escapeHtml(dateRangeText(lin)) + '</span>';
  if (lin.g) {
    const shown = lin.g.slice(0, 6).join(', ');
    const more = lin.g.length > 6 ? ' +' + (lin.g.length - 6) + ' more' : '';
    html += '<br><span class="dim">' + lin.g.length + ' lineages merged: ' + escapeHtml(shown + more) + '</span>';
  }
  tooltip.innerHTML = html;
  requestDraw();
});

canvas.addEventListener('mouseleave', () => {
  tooltip.style.display = 'none';
  state.hoverRow = -1; state.hoverCol = -1;
  requestDraw();
});

canvas.addEventListener('click', (ev) => {
  const { colPos, pos } = posColRowFromEvent(ev);
  if (pos < 0 || pos >= grid.visible.length || colPos < 0 || colPos >= nVisCols()) return;
  selectRow(grid.visible[pos]);
  state.selCol = colIdxAt(colPos);
  showMutDetailAppend(state.selCol);
  requestDraw();
});

function escapeHtml(s) {
  const d = document.createElement('div');
  d.textContent = s;
  return d.innerHTML;
}

function outbreakInfoUrl(lin) {
  // outbreak.info situation reports accept repeated muts= params in
  // "S:E484K" form (which is exactly our aa mutation label format) plus an
  // xmin/xmax date window and a bare "pango" flag. Reuse the viewer's own
  // active date filter for the window if one is set, otherwise default to
  // the last ~6 months ending today.
  const start = state.filterStart || isoDaysAgo(182);
  const end = state.filterEnd || isoDaysAgo(0);
  const params = ['xmin=' + start, 'xmax=' + end];
  for (const c of lin.m) {
    // encodeURIComponent then restore ':' -- it's a safe sub-delim in a
    // query value and outbreak.info's own links leave it unencoded.
    params.push('muts=' + encodeURIComponent(grid.muts[c].l).replace(/%3A/g, ':'));
  }
  params.push('pango');
  return 'https://outbreak.info/situation-reports?' + params.join('&');
}

function selectRow(origIdx) {
  state.selRow = origIdx;
  const lin = grid.lineages[origIdx];
  const panel = document.getElementById('selPanel');
  panel.innerHTML = '';

  const nameDiv = document.createElement('div');
  nameDiv.className = 'selName';
  nameDiv.textContent = lin.n;

  const metaDiv = document.createElement('div');
  metaDiv.className = 'selMeta';
  metaDiv.textContent = lin.m.length + ' spike mutations (' + state.kind.toUpperCase() + ') · observed ' + dateRangeText(lin);

  panel.appendChild(nameDiv);
  panel.appendChild(metaDiv);

  if (lin.ax) {
    const note = document.createElement('div');
    note.className = 'approxNote';
    note.textContent = 'Date is approximate: no GISAID-derived data past the fetch cutoff for this lineage.';
    panel.appendChild(note);
  }

  if (state.kind === 'aa' && lin.m.length > 0) {
    const link = document.createElement('a');
    link.className = 'obLink';
    link.href = outbreakInfoUrl(lin);
    link.target = '_blank';
    link.rel = 'noopener';
    link.textContent = 'View this mutation cluster on outbreak.info ↗';
    panel.appendChild(link);
  }

  if (lin.g) {
    const sec = document.createElement('div');
    sec.className = 'section';
    const h = document.createElement('h3');
    h.textContent = lin.g.length + ' lineages collapsed into this group';
    sec.appendChild(h);
    const badges = document.createElement('div');
    badges.className = 'badges';
    for (const m of lin.g) {
      const b = document.createElement('span');
      b.className = 'badge member';
      b.textContent = m;
      badges.appendChild(b);
    }
    sec.appendChild(badges);
    panel.appendChild(sec);
  }

  const mutSec = document.createElement('div');
  mutSec.className = 'section';
  const mutH = document.createElement('h3');
  mutH.textContent = lin.m.length + ' spike mutations';
  mutSec.appendChild(mutH);
  const badges = document.createElement('div');
  badges.className = 'badges';
  for (const c of lin.m) {
    const b = document.createElement('span');
    b.className = 'badge';
    b.textContent = grid.muts[c].l;
    badges.appendChild(b);
  }
  mutSec.appendChild(badges);
  panel.appendChild(mutSec);
}

function showMutDetailAppend(col) {
  const mut = grid.muts[col];
  const panel = document.getElementById('selPanel');
  const div = document.createElement('div');
  div.className = 'section';
  const pct = (100 * mut.c / grid.nRows).toFixed(1);
  div.innerHTML = '<div class="selName">' + escapeHtml(mut.l) + '</div>' +
    '<div class="selMeta">present in ' + mut.c + ' / ' + grid.nRows + ' groups (' + pct + '%)</div>';
  panel.appendChild(div);
}

function scrollToRow(origIdx) {
  if (!grid.posOf.has(origIdx)) {
    // outside the current date filter -- clear it so the result is reachable
    clearDateFilter();
  }
  const pos = grid.posOf.get(origIdx);
  canvasWrap.scrollTop = Math.max(0, pos * state.cell - canvasWrap.clientHeight / 2);
}
function scrollToCol(origColIdx) {
  if (grid.visibleCols && !grid.colPosOf.has(origColIdx)) {
    // not carried by any row in the current date filter -- clear it so the
    // searched-for mutation is actually reachable
    clearDateFilter();
  }
  const colPos = colPosOfIdx(origColIdx);
  canvasWrap.scrollLeft = Math.max(0, colPos * state.cell - canvasWrap.clientWidth / 2);
}

function populateDatalists() {
  const lineageList = document.getElementById('lineageList');
  const mutList = document.getElementById('mutList');
  lineageList.innerHTML = '';
  mutList.innerHTML = '';
  const lf = document.createDocumentFragment();
  grid.lineages.forEach((l) => {
    const opt = document.createElement('option');
    opt.value = l.n;
    lf.appendChild(opt);
  });
  lineageList.appendChild(lf);
  const mf = document.createDocumentFragment();
  grid.muts.forEach((m) => {
    const opt = document.createElement('option');
    opt.value = m.l;
    mf.appendChild(opt);
  });
  mutList.appendChild(mf);
}

let lineageNameToRow = null;
let mutLabelToCol = null;
function buildLookups() {
  lineageNameToRow = new Map();
  grid.lineages.forEach((l, i) => lineageNameToRow.set(l.n, i));
  mutLabelToCol = new Map();
  grid.muts.forEach((m, i) => mutLabelToCol.set(m.l, i));
}

document.getElementById('lineageSearch').addEventListener('change', (ev) => {
  const row = lineageNameToRow.get(ev.target.value);
  if (row === undefined) return;
  selectRow(row);
  scrollToRow(row);
  requestDraw();
});

document.getElementById('mutSearch').addEventListener('change', (ev) => {
  const col = mutLabelToCol.get(ev.target.value);
  if (col === undefined) return;
  state.selCol = col;
  scrollToCol(col);
  showMutDetailAppend(col);
  requestDraw();
});

const zoomSlider = document.getElementById('zoom');
zoomSlider.addEventListener('input', () => {
  state.cell = parseInt(zoomSlider.value, 10);
  updateSpacerSize();
  requestDraw();
});
document.getElementById('zoomIn').addEventListener('click', () => {
  zoomSlider.value = Math.min(16, parseInt(zoomSlider.value, 10) + 1);
  zoomSlider.dispatchEvent(new Event('input'));
});
document.getElementById('zoomOut').addEventListener('click', () => {
  zoomSlider.value = Math.max(2, parseInt(zoomSlider.value, 10) - 1);
  zoomSlider.dispatchEvent(new Event('input'));
});

function isoDaysAgo(n) {
  const d = new Date();
  d.setDate(d.getDate() - n);
  return d.toISOString().slice(0, 10);
}

function applyDateFilter() {
  computeVisible();
  updateSpacerSize();
  updateCornerLabel();
  canvasWrap.scrollTop = 0;
  requestDraw();
}

function setPresetActive(id) {
  document.getElementById('presetAll').classList.remove('active');
  document.getElementById('preset12mo').classList.remove('active');
  if (id) document.getElementById(id).classList.add('active');
}

function setRowOrder(mode) {
  state.rowOrder = mode;
  document.getElementById('orderCount').classList.toggle('active', mode === 'count');
  document.getElementById('orderCluster').classList.toggle('active', mode === 'cluster');
  computeVisible();
  updateSpacerSize();
  updateCornerLabel();
  canvasWrap.scrollTop = 0;
  requestDraw();
}
document.getElementById('orderCount').addEventListener('click', () => setRowOrder('count'));
document.getElementById('orderCluster').addEventListener('click', () => setRowOrder('cluster'));

function clearDateFilter() {
  state.filterStart = ''; state.filterEnd = '';
  document.getElementById('filterStart').value = '';
  document.getElementById('filterEnd').value = '';
  setPresetActive('presetAll');
  applyDateFilter();
}

document.getElementById('presetAll').addEventListener('click', clearDateFilter);
document.getElementById('preset12mo').addEventListener('click', () => {
  state.filterStart = isoDaysAgo(365);
  state.filterEnd = isoDaysAgo(0);
  document.getElementById('filterStart').value = state.filterStart;
  document.getElementById('filterEnd').value = state.filterEnd;
  setPresetActive('preset12mo');
  applyDateFilter();
});
document.getElementById('filterStart').addEventListener('change', (ev) => {
  state.filterStart = ev.target.value;
  setPresetActive(null);
  applyDateFilter();
});
document.getElementById('filterEnd').addEventListener('change', (ev) => {
  state.filterEnd = ev.target.value;
  setPresetActive(null);
  applyDateFilter();
});

function switchTab(kind) {
  state.kind = kind;
  state.selRow = -1; state.selCol = -1;
  document.getElementById('tabNt').classList.toggle('active', kind === 'nt');
  document.getElementById('tabAa').classList.toggle('active', kind === 'aa');
  buildGrid();
  updateCornerLabel();
  updateSpacerSize();
  buildLookups();
  populateDatalists();
  document.getElementById('selPanel').innerHTML = '<div class="empty-hint">Click a cell, or search a lineage / mutation above, to see full detail here.</div>';
  canvasWrap.scrollTop = 0; canvasWrap.scrollLeft = 0;
  requestDraw();
}

document.getElementById('tabNt').addEventListener('click', () => switchTab('nt'));
document.getElementById('tabAa').addEventListener('click', () => switchTab('aa'));

resizeCanvasToViewport();
// defaults: amino acid view, last 12 months (state.filterStart/filterEnd are
// already prefilled above) -- just sync the date inputs to match.
document.getElementById('filterStart').value = state.filterStart;
document.getElementById('filterEnd').value = state.filterEnd;
switchTab('aa');
window.addEventListener('resize', () => { resizeCanvasToViewport(); requestDraw(); });
</script>
</body>
</html>
"""

html = TEMPLATE.replace('__DATA_JSON__', data_json)
with open(OUT_HTML, 'w') as f:
    f.write(html)

print(f'Wrote {OUT_HTML} ({os.path.getsize(OUT_HTML) / 1e6:.2f} MB)')
