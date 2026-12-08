#!/usr/bin/env bash
# Download the Autor-Dorn-Hanson data used in the worked examples of ssaggregate
# (Borusyak, Hull and Jaravel's shock-level aggregation), from the R port of the
# package (github.com/kylebutts/ssaggregate, pinned commit), for the validation tests.
# Requires curl only.
# Usage: bash scripts/fetch_bhj.sh <output dir>
set -euo pipefail
out="${1:?usage: fetch_bhj.sh <output dir>}"
base="https://raw.githubusercontent.com/kylebutts/ssaggregate/22df93980250891a0cc247f6020136cd33c65ba2/data-raw"
mkdir -p "$out"
for f in location_level.dta Lshares.dta shocks.dta industries.dta; do
  curl -fsSL -o "$out/$f" "$base/$f"
done
echo "BHJ example data written to $out"
