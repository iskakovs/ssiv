#!/usr/bin/env bash
# Download the Goldsmith-Pinkham, Sorkin and Swift (2020) replication files for the
# Autor-Dorn-Hanson application (github.com/paulgp/bartik-weight, pinned commit) and
# convert the R data to CSV, for the Rotemberg validation tests.
# Requires curl and R (base R only).
# Usage: bash scripts/fetch_gpss.sh <output dir>
set -euo pipefail
out="${1:?usage: fetch_gpss.sh <output dir>}"
here="$(cd "$(dirname "$0")" && pwd)"
base="https://raw.githubusercontent.com/paulgp/bartik-weight/722ceb85484d6a2bf77985edf2403515eacd1770"
tmp="$(mktemp -d)"
mkdir -p "$out"
for f in ADHdata_AKM.csv Lshares.dta shocks.dta; do
  curl -fsSL -o "$out/$f" "$base/data/$f"
done
for f in ADH_master ADH_local_wide ADH_global; do
  curl -fsSL -o "$tmp/$f.rda" "$base/R-code/pkg/data/$f.rda"
done
Rscript --vanilla "$here/export_gpss.R" "$tmp" "$out"
rm -rf "$tmp"
