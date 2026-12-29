#!/usr/bin/env bash
# From repository root, Linux x86-64 AVX2/FMA. Never patch the checkout.
set -euo pipefail
D=$(realpath "${1:?matrix directory}")
K=$(realpath "${2:?CKTSO shared library}")
B=$(realpath -m "${3:-build/c10-002}")
E=docs/experiments/C10-002
mkdir -p "$(dirname "$B")"
mkdir "$B"
python3 docs/experiments/C10-001/inputs.py "$D" "$B/panel.list"
lib="$B/lib/libhyperlu.a"
make -j4 BUILD="$B/lib" INC='-Iinclude -I. -DHYPERLU_TRY_AMO2' "$lib"
cc -O2 -Iinclude -Ibenchmarks "$E/test_ilu.c" "$lib" -lm -pthread -o "$B/test_ilu"
"$B/test_ilu"
python3 "$E/build.py" "$B" "$lib"
patch --fuzz=0 -o "$B/hyperlu_analyze.c" hyperlu_analyze.c < "$E/shortlist.patch"
cc -O3 -mfma -mavx2 -DHYPERLU_TRY_AMO2 -DHYPERLU_SHORTLIST -I. -Iinclude -Ibenchmarks \
    benchmarks/bench_solver_workflow.c "$B/hyperlu_analyze.c" "$lib" -o "$B/short" -ldl -lm -pthread
python3 "$E/profile.py" "$B" "$D/dev.list" "$lib"
args=(--reference-driver "$B/base" --compare-corrections --threads 1 --updates 10 --update-mode correct)
workflow() { python3 benchmarks/solver_workflow.py "${args[@]}" "$@"; }
workflow --driver "$B/short" --lists "$D/dev.list" --trials 3 --out "$B/batch"
python3 "$E/envelope.py" "$B" "$D/dev.list" "$lib"
workflow --driver "$B/candidate" --lists "$D/dev.list" --trials 3 --out "$B/ilu"
grep '^crystm02 ' "$D/dev.list" > "$B/target.list"
workflow --driver "$B/candidate" --lists "$B/target.list" --cktso-lib "$K" --trials 3 --out "$B/target"
workflow --driver "$B/short" --lists "$D/dev.list" --cktso-lib "$K" --trials 1 --out "$B/check"
python3 "$E/replay.py" "$B"
