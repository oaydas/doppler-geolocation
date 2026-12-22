# PARKED: mode K (v3.3 PR-A, 2026-12-12)

**Nothing here runs.** Mode K is parked by the user's decision ("documentation, not practice, until further
notice"). What was parked, why, the cost model, where each piece lives and what reviving it would take are in
[../../PARKED_MODE_K.md](../../PARKED_MODE_K.md).

| File | What it is |
|---|---|
| `kt_seed.py`, `kt_score.py`, `kt_measure.py` | K's steps, moved from `us/`. They import from `us/` (path set at their top); `kt_measure.py` imports the physical join from the active `us/pieces.py`. |
| `modes_k.py` | K's base config (`K_BASE`, `k_base`, `write_k_base`), moved from `us/modes.py`. |
| `kt_evidence_k.py.txt` | `kt_evidence.k_inputs`, verbatim. Not importable. |
| `run_k.sh.txt` | `run.sh`'s K parts, verbatim. Not executable. |
| `tests/` | K's tests and their helpers (`kt_e2e.py`, `kt_runsh.py`). Not collected unless `PARKED_K_TESTS=1`, and not expected to pass until K's routing is restored. |
