#!/usr/bin/env bash
# Execute from the repository root at the experiment revision.
set -euo pipefail
D=$(realpath "${1:?matrix directory}")
K=$(realpath "${2:?CKTSO shared library}")
B=$(realpath -m "${3:-build/cktso-study}")
E=docs/experiments/C10-001
mkdir -p "$B"
test ! -e "$B/full/runs.csv" || { echo "Choose a new output folder" >&2; exit 1; }
python3 "$E/inputs.py" "$D" "$B/panel.list"
make -j4 BUILD="$B/lib" INC='-Iinclude -I. -DHYPERLU_TRY_AMO2' "$B/lib/libhyperlu.a"
sed -e '/#include <time.h>/a #include <sys/resource.h>' -e '/ss_free_mat(\&matrix);/a\    struct rusage u; if (!getrusage(RUSAGE_SELF, \&u)) fprintf(stderr,"RSS_KIB,%ld\\n",u.ru_maxrss);' benchmarks/bench_solver_workflow.c > "$B/worker.c"
cc -O3 -mfma -mavx2 -Iinclude -Ibenchmarks "$B/worker.c" "$B/lib/libhyperlu.a" -o "$B/driver" -ldl -lm -pthread
args=(--driver "$B/driver" --reference-driver "$B/driver" --cktso-lib "$K" --update-mode correct)
python3 benchmarks/solver_workflow.py "${args[@]}" --lists "$D"/{dev,heldout,blind}.list --threads 1 --updates 10 --trials 1 --out "$B/full"
python3 benchmarks/solver_workflow.py "${args[@]}" --lists "$B/panel.list" --threads 1 2 4 --updates 10 --trials 3 --out "$B/panel10"
python3 benchmarks/solver_workflow.py "${args[@]}" --lists "$B/panel.list" --threads 1 --updates 100 --trials 1 --out "$B/panel100"
bash "$E/ablate.sh" "$B" "$D" "$B/lib/libhyperlu.a"
bash "$E/cold.sh" "$B" "$D" "$B/lib/libhyperlu.a"
