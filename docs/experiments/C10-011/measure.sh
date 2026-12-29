#!/usr/bin/env bash
set -euo pipefail
B=$1
R=$2
E=docs/experiments/C10-011
python3 "$E/instrument.py" "$B/instrumented.c"
cc ${3:-} -O3 -mfma -mavx2 -DHYPERLU_TRY_AMO2 -DHYPERLU_SHORTLIST -I"$B" -I. -Iinclude -Ibenchmarks -Itests \
  "$E/compare.c" "$R/hyperlu_analyze.c" "$R/lib/libhyperlu.a" -lm -pthread -o "$B/measure"
taskset -c "${CPU:-0}" "$B/measure" "$B/mf.list" 8 64 >"$B/${4:-runs}.csv"
