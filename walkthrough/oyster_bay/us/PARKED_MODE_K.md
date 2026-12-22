# Mode K is parked (v3.3 PR-A, 2026-12-12)

**Mode K never runs.** It stays in the repository as documentation and parked code, by the user's decision:
"documentation, not practice, until further notice" (PLAN_v3.3 §1, on `dev/v3.3-plan`). Mode A gives the same
results as before. Mode C gives the same results whenever the picker keeps two or more fly-overs.

## What changed for a run

| Case | Until v3.3 | From v3.3 (PR-A) |
|---|---|---|
| No start time given (mode A) | mode A | mode A, unchanged (a stopped picker ends with "not located" and exit 0 since the run limit was added) |
| A start up to an hour, the picker keeps two or more fly-overs | mode C | mode C, unchanged |
| A start up to 15 s, the picker keeps fewer than two | mode K ran (the "fallback") | **not located**: `run.sh` prints `mode K is parked (PARKED_MODE_K.md): not located, the picker kept N fly-over(s)`, writes that verdict to the C run's `result_k.json` (`modes.py parked`) and exits 0 |
| A start from 15 s to an hour, the picker keeps fewer than two | `run.sh` exit 1 (C needs two) | the same parked verdict as the row above, exit 0 |
| A start beyond an hour | mode A | mode A, unchanged |
| `INPUTS_MODE=K` | ran K | refused (`modes.select_run`: "mode K is parked") |

- The parked verdict goes into the C run's folder (`WALK_DATA/us/NAME/C-<hash>/result_k.json`), with `"parked": "K"`,
  `"kept": N`, `"located": null`, and `KC_VERSION` (still `v3.2.1`: see "Version" below).
- `settings.K_ENABLED` is `False`. `tests/test_modes.py` asserts that it stays `False` and that `modes.plan` never
  makes a K run. So reviving K takes a code change, not a setting or an environment variable.
- `dev/regress.py`: every K/C mode on a stopped pick (`k3`, `k15`, `c60`) is `"stopped"`, with the verdict "mode C
  needs the picker's two fly-overs (mode K is parked: PARKED_MODE_K.md)".
- The reports (`trace_report.py`, `slides.py`) still read a K folder made before v3.3. They show K's code from
  `parked/mode_k/`.

**Version.** (Parking K alone changed no version. The run limit later made both versions `v3.3`.) `KC_VERSION` stays
`v3.2.1`. Only the stop case changed, and that case wrote no C folder before, so no
existing C folder changes. Bumping it would make every C folder already on disk refused (`common.check_version`), so
each one would have to be run again. The plan proposed `v3.2.2`; the critique recommends keeping `v3.2.1`; that
choice is the user's.

## Why

- **Runtime.** A K run took hours on one recording. The search lays patches beside every propeller or unknown plane
  airborne in the US at the heard time, for every seed (cost model below).
- **The verdict is not validated.** One curve is reproduced by many wrong planes, so K's finalists are proposals,
  and its verdict on real recordings has never been checked against known answers.

## The cost model (the 2026-12-11 analysis)

```
work ≈ seeds × planes × spots per plane × (1 + refinement batches)
```

- **seeds:** every usable fit (the picker's kept fits and every other traced, falling detection that passes
  `kt_fits.py`'s checks), each one a search of its own;
- **planes:** every propeller or unknown plane airborne in the US at the heard time whose speed and height the fit
  allows (no cap);
- **spots per plane:** about 300 (two patches beside the track, across the fit's slant window, along ±v (τ + t_tol));
- **refinement batches:** the fine pass runs in batches of `K_TOP_PLANES` planes by coarse rank, per seed and window,
  and the next batch runs while the last one gave a finalist (`kt_score.fine_in_batches`), so a busy sky can run
  every plane.

## Where every piece is now

| Piece | Before v3.3 | Now |
|---|---|---|
| Seeds, patches | `us/kt_seed.py` | `us/parked/mode_k/kt_seed.py` |
| Scoring of seeds | `us/kt_score.py` | `us/parked/mode_k/kt_score.py` |
| The picker's boxes measured again for K (`measure_box`, `measure`, the K folder logic) | `us/kt_measure.py` | `us/parked/mode_k/kt_measure.py` |
| **The physical join of pieces** (`join_check`, `chains`, `own_window`, `trace_corr`, `trace_win_s`, `write_trace`, `read_points`) | `us/kt_measure.py` | **`us/pieces.py`, active**: the parked `kt_measure.py` imports it, and the v3.3 picker work (PR-B) will use it |
| K's base config (`K_BASE`, `k_base`, `write_k_base`) | `us/modes.py` | `us/parked/mode_k/modes_k.py` |
| `modes.plan`'s `fallback`, `select_run`'s `"K"`, the `kbase` command | `us/modes.py` | removed (`select_run` refuses K; `modes.py parked` writes the stop verdict) |
| `kt_evidence.k_inputs` | `us/kt_evidence.py` | `us/parked/mode_k/kt_evidence_k.py.txt` (verbatim, not importable); `kt_evidence.py` refuses a K run with `PARKED_K` |
| `run.sh`'s K parts (the `KC_FALLBACK` hand-off, the K branch of the K/C loop, the stopped-pick reports) | `us/run.sh` | `us/parked/mode_k/run_k.sh.txt` (verbatim, not executable) |
| `common.py`'s K base branch (no `config.json`: read `k_base.json`) | `us/common.py` | removed: INPUTS without a `config.json` is refused, naming this page |
| K-only settings `K_MAX_TOL`, `K_TOP_PLANES`, `K_TRACK_PAD` | `us/settings.py` | the `# ---- parked: mode K` block at the end of `settings.py`, with `K_ENABLED = False` (still importable from `settings` and `common`) |
| K's tests (`test_kt.py`, `test_kt_measure_sim.py`, `test_run_sh_k_world.py`, the K end-to-end runs, `kt_e2e.py`, `kt_runsh.py`) | `us/tests/` | `us/parked/mode_k/tests/` |

**Still active, because mode C uses them:** `kt_evidence.py` (all but `k_inputs`), `kt_verdict.py`, `kt_fits.py`,
`pass_test.py`, `quiet_heard.py`, `tests/kt_world.py` (mode C's synthetic world), and the settings shared with C's
evidence (`K_GROUP_GAP`, `K_SHIFT_*`, `K_MIN_NEFF`, `K_V_MAX_C`). The join settings (`K_MERGE_*`, `K_TRACE_STEADY`)
stay active with `pieces.py`; they keep their names for now (a rename would change nothing but the names, and is
left to the picker PR that uses them).

**The parked tests** are not collected by a default `pytest` run (`us/parked/conftest.py`). `PARKED_K_TESTS=1`
collects them, but they are not expected to pass until K's routing is restored: they call `INPUTS_MODE=K`,
`modes.py kbase` and `run.sh`'s K branch, and their helpers' paths still point at `us/tests/`. The join and chain
tests moved to `tests/test_pieces.py`, and the `kt_fits` tests to `tests/test_kt_fits_measured.py`; both stay active.
The scripts in `docs/history/handoff/harness/` that call `tests/kt_e2e.py` or `tests/kt_runsh.py` are records of past checks, run
against the commits they name.

## Un-parking

Reviving K is a decision for the user. It would need, at least:

1. **A seed cap:** a fixed number of seeds per recording, with the rule that picks them stated in advance (not tuned
   on test clips).
2. **A plane cap:** a fixed number of planes per seed and window, with the same kind of rule.
3. **A capped search is never "located":** when either cap cuts the search, the verdict says so and cannot be
   "located".
4. The routing back: `modes.select_run`'s `"K"`, `plan`'s `fallback`, `modes.py kbase` (`parked/mode_k/modes_k.py`),
   `common.py`'s `k_base.json` branch, `kt_evidence.k_inputs` (`parked/mode_k/kt_evidence_k.py.txt`), `run.sh`'s K
   parts (`parked/mode_k/run_k.sh.txt`), `K_ENABLED = True`, and the parked tests passing again (`PARKED_K_TESTS=1`).
5. A check of the verdict on recordings with known answers before any blind use.
