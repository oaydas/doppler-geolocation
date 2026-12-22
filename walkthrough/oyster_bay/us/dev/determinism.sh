#!/bin/bash
# Determinism check (PLAN_v3.2.md, PR-1): the same dev matrix twice, with PYTHONHASHSEED 1 and 2, into two DEV_OUTs
# that share one DEV_CACHE (terrain tiles, map tiles, MathJax) and one flyloc data folder (ADS-B day, region cache,
# type table), then dev/golden.py compare. Exit 0 when every output hashed the same, 1 when one differs.
#
#   DEV_OUT=/outside/det WALK_DATA=/path/with/adsb [DEV_TRUTH=...] dev/determinism.sh [regress.py options]
#
# The two runs go to $DEV_OUT/a and $DEV_OUT/b, the shared cache to ${DEV_CACHE:-$DEV_OUT/cache}. Options such as
# --clips TS02 --modes none pass through to both runs (--force is added, so each run really runs).
set -u
: "${DEV_OUT:?set DEV_OUT to a folder outside the repository}"
D=$(cd "$(dirname "$0")" && pwd)
PY=${PYTHON:-python3}
export DEV_CACHE=${DEV_CACHE:-$DEV_OUT/cache}
for seed in 1 2; do
    out=$DEV_OUT/$([ $seed = 1 ] && echo a || echo b)
    echo "===== determinism: PYTHONHASHSEED=$seed DEV_OUT=$out"
    PYTHONHASHSEED=$seed DEV_OUT=$out "$PY" "$D/regress.py" --force "$@" || exit 2
done
"$PY" "$D/golden.py" compare "$DEV_OUT/a/golden.json" "$DEV_OUT/b/golden.json"
