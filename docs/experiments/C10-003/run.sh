#!/usr/bin/env bash
set -euo pipefail
driver=$(realpath "$1")
args=(--driver "$driver" --cktso-lib "$2" --lists "$3" --threads 1 --trials "${5:-1}")
mkdir "$4"
python3 benchmarks/solver_workflow.py "${args[@]}" --updates 0 --update-mode refactor --out "$4/cold"
python3 benchmarks/solver_workflow.py "${args[@]}" --reference-driver "$driver" --updates "${6:-10}" --update-mode correct --out "$4/reuse"
python3 "$(dirname "$0")/report.py" "$4"
