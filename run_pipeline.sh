#!/usr/bin/env bash
# End-to-end pipeline: raw Freyja data -> spike-only MRCA-collapsed nt/aa
# barcodes -> (manual GISAID auth step) -> optional recent-date merge (if
# lineages_countByCollectionDate.json is present) -> interactive HTML viewer.
#
# Safe to re-run any time: each step skips work whose output already exists,
# except build_viewer.py, which always regenerates the HTML from whatever
# CSVs/dates are currently on disk.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"

REPO_RAW=https://raw.githubusercontent.com/andersen-lab/Freyja/main/freyja/data

echo "== Step 1/4: Python dependencies =="
pip install -q pandas pyarrow pyyaml biopython

echo "== Step 2/4: raw Freyja reference data =="
for f in usher_barcodes.feather NC_045512_Hu-1.gff NC_045512_Hu-1.fasta lineages.yml; do
  if [ -f "$f" ]; then
    echo "  $f already present, skipping"
  else
    echo "  downloading $f..."
    curl -sL -o "$f" "$REPO_RAW/$f"
  fi
done

echo "== Step 3/4: spike-only nt/aa barcodes, MRCA-collapsed =="
python3 build_spike_barcodes.py

echo "== Step 4/4: lineage observation dates + viewer =="
if [ -f lineage_dates.csv ]; then
  echo "  lineage_dates.csv already present."
  if [ -f lineages_countByCollectionDate.json ]; then
    echo "  merging more-recent dates from lineages_countByCollectionDate.json..."
    python3 merge_recent_dates.py
  fi
  echo "  building viewer..."
  python3 build_viewer.py
  echo
  echo "Done. Open spike_barcode_viewer.html in a browser."
else
  cat <<'EOF'

  lineage_dates.csv not found. That step queries GISAID-backed data via
  outbreak.info and needs a one-time interactive login -- it can't run
  unattended, so this script stops here. Do this once:

    pip install python-outbreak-info
    python3 -c "from outbreak_data.authenticate_user import authenticate_new_user; authenticate_new_user()"
    python3 fetch_lineage_dates.py

  Then re-run this script (./run_pipeline.sh) to build the viewer.
EOF
  exit 1
fi
