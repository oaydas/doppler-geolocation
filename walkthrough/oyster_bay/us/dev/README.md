# Tools for changing the pipeline

None of this is needed to locate a recording. It runs the development clips before and after a change and says what
moved. The development clips TS01-TS06 are volunteers' recordings and are only in the private copy of this repository;
in the public one, use `--clips oyster_bay,oyster_bay_auto`.

`dev/regress.py` runs the dev clips of [`dev/clips.json`](clips.json) (Oyster Bay hand-picked and automatic,
TS01-TS06) with no start time and with the start given to τ = 3, 15 and 60 s, then grades them:

```bash
DEV_OUT=/outside/the/repo/dev-out WALK_DATA=/path/with/the/adsb/days [DEV_TRUTH=/outside/the/repo/truth.json] \
    python dev/regress.py [--clips TS02,TS03] [--modes none,tau3] [--list] [--force] [--rebuild] [--grade-only]
```

- **Blind by construction.** Each run is `run.sh` on a copy of the recording in `DEV_OUT/runs/<clip>/<mode>/`,
  without `answer_key.json`, with `ANSWER_KEY` pointing at a file that does not exist and without `DEV_TRUTH`,
  `ANSWER_KEY_FILE` or any clock or spectrogram override in its environment. A clock mode adds
  `"clock": {rec_start_utc, tol_s}` to the copy's `config.json` and every `S<k>/config.json`: τ = 3 s gives the
  true start, τ = 15 s gives it 10 s late, τ = 60 s floors it to the minute (`run.json` records the offset in
  seconds). TS01 and TS04 have no committed v3.1 pick and are re-picked once into `DEV_OUT/picks/` (`REC_ROOT`,
  outside the tree; `--force` re-picks). A failed run is run again on the next invocation; a done or stopped one only
  with `--force`.
- **`DEV_TRUTH`** is a JSON file outside the repository, `{clip id: {"lat", "lon", "rec_start_utc", "pair": [hex1,
  hex2], "heard": [{"t", "type", "v", "d"}, ...]}}`, made by the grader. `regress.py` refuses it inside the
  repository or with a clip id outside the dev set, and `test-suite/tools/blind_check.sh` fails while it is set.
  Without it the harness runs mode A only and reports verdicts; clock modes need its start times (Oyster Bay's
  entries can be made from the public `recordings/oyster_bay/answer_key.json`).
- **Output** (all in `DEV_OUT`): `metrics.json` per run (verdict, finalist count, E[others], error km and clock
  error of the answer, picker recall = heard passes with a kept fit within 15 s and precision, and how far the true
  pair got: step 2, step 3, coarse rank, fine rank, finalist), `summary.txt` (that table without sites or aircraft;
  it stays in `DEV_OUT`, since a clock error next to a logged finalist start gives the true start back),
  `summary_pr.txt` (only verdict, finalist count, E[others] and error km per run: the one table that may go into a
  PR) and `golden.json`. A step 5 that finds no finalist is the verdict "not located", not a failure.
- **Golden hashes.** `dev/golden.py` hashes every output by content (npz per array: name, dtype, shape, bytes; JSON
  with sorted keys and run paths stripped) plus the verdict lines, and records the environment (versions, BLAS,
  `PYTHONHASHSEED`, SHA-256 of the type table, the region npz, the audio and the spectrograms). A change that should
  not move results must leave `python dev/golden.py compare before/golden.json after/golden.json` silent.
  `DEV_OUT=/x/det WALK_DATA=... dev/determinism.sh [--clips TS02 --modes none]` checks determinism: the matrix twice,
  with `PYTHONHASHSEED=1` and `=2`, into `/x/det/a` and `/x/det/b` sharing one `DEV_CACHE`, then `compare`. The
  aircraft type table is fetched before the first run if missing, and its SHA-256 printed and recorded.
- **The picker's metric (v3.3, `dev/pick_metric.py`).** Fixed before the v3.3 picker work is measured (PLAN_v3.3
  §2.4). From the picker's own files (no step 2-5 run): per clip, the kept fits matched one to one to DEV_TRUTH's
  heard passes within `HOLD_TOL` = 15 s (recall, false keeps, duplicates), pulls (fit − truth)/σ of the matched fits,
  and a funnel that says where a heard pass is lost (detected, falling box, tried, fitted, kept). `compare BASE NEW`
  applies a picker PR's pass/fail rule, stated in the script (no clip loses a kept pass; at most one more false keep
  per clip and two in all; no new duplicate; with regress's `metrics.json`, no clip loses its located verdict or its
  true pair's rank) and flags a gain carried by one or two clips. The graded file stays outside the repository; the
  printed tables hold counts and rates only.
  `python dev/pick_runs.py --out /outside/pick-main [--truth /outside/truth.json] [--jobs 2]` re-picks every dev clip
  with this checkout's picker into that folder (and says whether each pick keeps the committed recording's
  fly-overs), then grades it; run it once per side, each side from its own checkout, then
  `python dev/pick_metric.py compare /outside/pick-main/graded.json /outside/pick-branch/graded.json`.
- **v3.2 modes K and C (stage 5e).** Three more modes give the start in an `inputs.json` (`modes.py`'s schema,
  `{start_utc, tol_s, source}`), written to `DEV_OUT/runs/<clip>/<mode>/inputs.json` and passed to `run.sh` as
  `INPUTS`, never into `config.json` (the copy keeps no clock): `k3` (τ = 3 s, the true start) and `k15` (τ = 15 s,
  10 s late) take v3.2.1's exact route (mode C; on a stopped pick, "stopped", since the K fallback is parked in
  v3.3), and `c60` (τ = 60 s,
  floored to the minute) is mode C. The run's kind in `run.json` is the mode that ran. The v3.1 clock modes
  `tau3`/`tau15`/`tau60` stay as they were (`tau3` reproduces the committed known-start records).
  - **Mode A is reused, by copy.** With `INPUTS`, `run.sh` runs mode A's picker and step 1, and its steps 2-5 only
    with `WITH_A=1`, which regress strips. When the clip's `none` run is done in the same `DEV_OUT`, the K/C run's
    `walk/us/NAME/` (less `report/`) and its step logs are a copy of the none run's (`run.json`:
    `"mode_a_from": "none"`), so the K/C verdict reads mode A's result as having run (`a_ran`, the summary's "A"
    column); without that copy it says mode A was not run, as a user's run without `WITH_A` does. It is a real copy,
    not hard links: `run.sh` rewrites files there, and a write through a hard link would change the none run's files.
  - **One salt per `DEV_CACHE`.** The K/C folder tags are `modes.kc_salt`'s HMAC of the inputs. The salt is made once
    in `DEV_CACHE/.kc_salt` by `modes.kc_salt` itself and copied into each run's `walk/`, so two `DEV_OUT`s sharing a
    `DEV_CACHE` get the same tags. It never enters git, `metrics.json` or a summary.
  - **Outcome.** A K/C run is `done` when `walk/us/NAME/<K|C>-<tag>/result_k.json` exists. `run.json` records,
    per K/C folder: the verdict, its table row, `located`, the offset-scan flag, E[others], best p_luck, the run's
    own verdict, mode A's and whether mode A ran. Other statuses: `failed` (with the last step), `refused`
    (`modes.day_check`: the given start is off the recording's ADS-B day; the start's epoch is blanked in the
    reason), `skipped` (no `DEV_TRUTH`), and `stopped` (`c60` on a stopped pick: no K fallback above 15 s).
  - **Grading.** With `DEV_TRUTH`: the error of the located answer and of the best answer, `located_wrong`
    (more than 5 km off) and their clock errors (`metrics.json` and `summary.txt` only). Mode C's folder is graded
    for the true pair like mode A's; mode K's `ranked_k.json` is not (its seeds are single fly-overs).
  - **Summaries.** `summary.txt` and `summary_pr.txt` keep their mode A table unchanged and gain a K/C table.
    `summary_pr.txt` shows the K/C verdict with every number of seconds blanked, the answer count, E[others] and the
    error km. (v3.2.1: the wrong-time and wrong-date runs, `--wrong-time` and `--wrong-date`, are gone with the
    decoys, PLAN_v3.2-exact §5.5.)
  - **Golden.** `golden.json` hashes each K/C folder under the run's `"kc"`, keyed `K-<tag>`/`C-<tag>`: seeds,
    ranking, evidence, result, `measure/`, C's steps 2-5 and the `VERDICT (K)` line. It does
    not hash `inputs.json`, a low-entropy start. The salt's SHA-256 goes into the environment, so another salt shows
    up as an environment difference. A run without K/C folders hashes exactly as before.

  ```bash
  DEV_OUT=/x/dev DEV_TRUTH=/x/truth.json WALK_DATA=/data python dev/regress.py --clips TS02 \
      --modes none,k3,k15,c60
  ```
- **Proving a PR against its base when the base has no harness** (PR-1 itself: the base `run.sh` ignores `REC_ROOT`
  and calls `python`, not `${PYTHON:-python3}`). Hash a plain in-tree `run.sh` run on each side, with one copy of
  `golden.py` and two empty `WALK_DATA`s that link to one ADS-B folder:

  ```bash
  git worktree add /x/h dev/harness; G=/x/h/walkthrough/oyster_bay/us/dev/golden.py   # one golden.py for both
  python dev/prepare.py oyster_bay                       # from us/ on dev/harness: spectrograms in work/ (gitignored)
  for side in chore/v3.2-cleanup dev/harness; do         # base first, then the PR
      git checkout "$side"; w=/x/walk-${side//\//_}; mkdir -p "$w"; ln -s /path/with/adsb/adsb "$w/adsb"
      WALK_DATA=$w FLYLOC_DATA=/path/with/adsb ./run.sh oyster_bay ../../../audio/oyster_bay.webm 2026-09-08
      FLYLOC_DATA=/path/with/adsb python $G record --name oyster_bay --walk "$w" --rec recordings/oyster_bay \
          --out "/x/${side//\//_}.json"
  done
  python $G compare /x/chore_v3.2-cleanup.json /x/dev_harness.json   # attach the output to the PR
  ```

  Only the picker's files of `recordings/NAME/` are hashed (not `answer_key.json` or `results/`), and absolute
  paths are stripped, so the in-tree run and a dev copy hash alike. If an output differs, check first whether
  `python` and `python3` are different interpreters here (the base's `run.sh` calls `python`, the PR's
  `${PYTHON:-python3}`): `PYTHON=python ./run.sh ...` on the PR side settles it.
- **Tests:** `python -m pytest walkthrough/oyster_bay/us/tests` (synthetic data only; no ADS-B, no network).
  `python dev/sim_e2e.py` runs the picker on afg's `simulate` output and prints its recall and precision
  (report-only in CI).
- **Deviations from the plan:** CI checks only that flyloc's CLI imports and parses: `flyloc selftest` needs a
  cached ADS-B day and terrain tiles, which CI does not have.
