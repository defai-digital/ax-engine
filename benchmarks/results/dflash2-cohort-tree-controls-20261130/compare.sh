#!/usr/bin/env bash
# Compare one extracted host directory using the repository's native trace reader.
set -euo pipefail

script_dir=$(cd "$(dirname "$0")" && pwd)
cd "${1:?supply the extracted host directory}"
shift
arms=()
for pass in 1-c1 2-c4 3-c4 4-c1 solo-chain-{1,2} four-unpacked-{1,2}; do
    case "$pass" in
        *-c1) arm=solo-tree; log=server ;;
        *-c4) arm=four; log=server ;;
        *) arm=${pass%-*}; log=$arm ;;
    esac
    arms+=(--arm "$arm=$pass.json" --trace "$pass.json=$log.log")
done
python3 "$script_dir/../../../scripts/compare_ax_serving_runs.py" \
    --reference solo-tree "${arms[@]}" "$@"
