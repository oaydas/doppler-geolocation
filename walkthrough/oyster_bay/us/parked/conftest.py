"""v3.3 PR-A: mode K is parked (PARKED_MODE_K.md), and so are its tests (parked/mode_k/tests/). A default pytest run
never collects them, from the repository root or from here. PARKED_K_TESTS=1 collects them for whoever revives K; they
are not expected to pass until K's routing is restored (modes.py kbase, INPUTS_MODE=K, run.sh's K branch, common.py's
k_base branch: PARKED_MODE_K.md, "Un-parking"), and their helpers' paths (tests/kt_e2e.py, tests/kt_runsh.py) point at
us/tests/ as they did before the move."""
import os

collect_ignore_glob = [] if os.environ.get("PARKED_K_TESTS") == "1" else ["*"]
