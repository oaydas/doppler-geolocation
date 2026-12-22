# v3.2 amendment: no decoys, no wrong-time self-test, and a fast route for exact start times

**PARKED (v3.3 PR-A, 2026-12-12): mode K never runs. See [PARKED_MODE_K.md](../../walkthrough/oyster_bay/us/PARKED_MODE_K.md); every mode K part of this
page is kept as the record of what K did, and nothing in it runs.**

Status: **plan, decided; to be built on `dev/v32-h` (from `dev/v32-g`, the stack tip), as one draft PR on top of
#34.** Asked for by the user on 2026-11-30, after a v3.2 run took about 10 h on one recording; amended 2026-12-01.
A first attempt (`dev/v32-fg`, local only, never pushed) was built on the older `dev/v32-d` and is superseded: it is a
reference for the code, not a branch to merge.

Amends [PLAN_v3.2.md](PLAN_v3.2.md) (on `dev/v3.2-plan`), [V3.2.md](V3.2.md) and the hand-off's "Still to do"
(handoff/HANDOFF.md). The v3.2 rules still hold: every number says where it comes from, a
judgement call is labelled "choice", nothing is set from TS01-TS06 or Oyster Bay, and **with no input, mode A stays
bit-identical** (hash-gated).

## 1. What changes, in one table

| | v3.2 as built (`dev/v32-g`) | After this amendment |
| --- | --- | --- |
| Decoys | 19 random + up to 7 whole-hour + 2 length starts; each reruns the whole K or C procedure (K's in parallel with `KC_DECOY_JOBS`) | **none** |
| Wrong-time self-test | `dev/selftest_shift.py` (reads the decoy runs); `regress.py --wrong-time`, `--wrong-date` | **none** (decision §5.5) |
| Exact time (τ ≤ 15 s), picker keeps ≥ 2 fly-overs | mode K (one-fly-over seeding, thousands of spots per seed) | **mode C's clock-filtered pair search at τ** |
| Exact time, picker stops with < 2 fly-overs | mode K | mode K (unchanged: the only route that can run) |
| Rough time (15 s < τ ≤ 1 h), alternatives | mode C | mode C (unchanged) |
| Mode A alongside a K/C run | always, steps 2-5 in full | **only when asked** (`WITH_A=1`), or when a start's tolerance exceeds 1 h; the picker and step 1 still run, they are shared |
| No input | mode A (v3.1.1) | mode A (v3.1.1), unchanged |
| Checks on the given time, per recording | decoys, offset scan, mode A conflict | offset scan; mode A conflict when A ran |
| Evidence in K/C | hold-outs, the pass test (`KC_PASS_TEST`, 5f) | unchanged |

Why, in short:
- **Decoys.** About 27 reruns per K or C run. With K at 10-25 min per run (PLAN_v3.2 PR-5, unverified; the compiled
  scorer of `dev/v32-fast` makes it faster, not yet measured) that is hours per recording. The user rejects that cost
  outright.
- **Wrong-time self-test.** It existed to measure how often a wrong given time is "located". The user feeds test
  clips with correct start times and does not want that verification now (it may come later, §5.5).
- **Pair search for exact times.** A known time lets step 2 drop almost every wrong pair: the clock filter keeps about
  2(τ + t_tol + 4 s) / 50,000 s of them (PLAN_v3.2 §1; t_tol ≈ 6 s, back-derived from the plan's "1/41 at 10 min").
  At τ = 3 s that is about 1/1,900. Each answer is two fly-overs' lines crossing, so it is pinned by two measurements;
  a K answer comes from one line, two sides of thousands of tracks. This is v3.1's own known-start path, already
  run on TS02-TS06.
- **Mode A optional.** With an input, A is only a cross-check, and the costliest part left (no clock filter).

## 2. Runtime after the change

| Run | Source | Time |
| --- | --- | --- |
| Exact time, ≥ 2 fly-overs (C at τ = 3 s) | **measured**: v3.1 known-start, TS02-TS06, 4 CPUs (`test-suite/runs/TS02-TS06_…_SUMMARY.md`), before the compiled scorer | 1.5-9.1 min, plus evidence and the pass test (~1-2 min, estimate) |
| Exact time, < 2 fly-overs (K fallback) | PLAN_v3.2 PR-5, unverified, before the compiled scorer | ≤ 15-30 min |
| C at τ = 60 s | estimate: about 5× the pairs of τ = 3 s (1/357 vs 1/1,900) | a few minutes more than the first row |
| Mode A, no input | measured: Oyster Bay steps 1-5 (`us/README.md`, 3,190 pairs), before the compiled scorer | ~11 min + picker |

**Per recording:** exact time ≈ 3-12 min; with `WITH_A=1` add mode A.

## 3. The change (one PR, `dev/v32-h` on `dev/v32-g`)

Hash-gated for mode A: `dev/golden.py` on the synthetic harnesses (and on every dev clip, on real data) shows no
difference without `INPUTS`; `run.sh` without `INPUTS` makes the same calls.

- **Decoys out, everywhere.**
  - Pipeline: `modes.py` (`decoys`, `decoy_run`, `decoy_folder`, `_decoy_ok`, `work_dir`'s decoy argument,
    `describe`'s `"decoy"`); `common.kc_run` (`run["decoys"]`, `KC_DECOY`); `run.sh` (the decoy loop and its parallel
    jobs, `KC_DECOY_JOBS`); `settings.py` (`KC_DECOYS`, `KC_DECOY_SPAN`, `KC_DECOY_GAP`, `KC_DECOY_SEED`, the jobs
    setting); `kt_verdict.py` (`decoy_check`, `margin_rank`, `--decoys`, `D<kk>/`); the "not in a decoy run" guards in
    `kt_evidence`, `kt_score`, `kt_seed`, `kt_measure`, `kt_fits`, `step5_holdout`, and the pass test's decoy wiring.
  - Reports: the K/C sections of `trace_report.py`, `slides.py` and `by_hand.py` lose the decoy p and decoy tables.
  - `./locate`: `KC_DECOY_JOBS` and the "mode A always" / "K up to 15 s" text.
  - Tests: the decoy cases, `test_run_sh_decoy_jobs.py`, `test_run_sh_decoy_jobs_world.py`.
- **Wrong-time self-test out (decision §5.5).** `dev/selftest_shift.py` and its test; `regress.py`'s `--wrong-time`
  and `--wrong-date` and their tests and report rows; `golden.py`'s `EXCH` taken from `KC_DECOYS`.
- **The verdict table without decoys (`kt_verdict.decide`), in order:**

  | Case | Reported |
  | --- | --- |
  | nothing to test (no answer confirms anything) | A's verdict if A ran, else "not located (nothing to test at the given time)"; K/C's noted |
  | offset scan flagged | A's verdict if A ran, else "not located"; "the given time is not supported; best offset X" |
  | K/C located, A ran and located elsewhere | "conflict: given time suspect", both listed, nothing located |
  | K/C located | **"located (given time)"**, A noted if it ran |
  | K/C not located or ambiguous | A's verdict if A ran, else K/C's |

  "Located" in K/C is then the same bar as mode A: one best answer, E[others] < 0.5 (v3.1's), no unheard airframe at
  it, plus the offset scan. No new number. The pass test (`KC_PASS_TEST`) feeds the evidence as on `dev/v32-f`.
  The verdict runs on every run (it is cheap, and mode A's result may have appeared since).
- **Exact times go to C.** `modes.mode_of`: C for any tolerance up to 1 h, A beyond. `modes.plan` lists the C run
  and, over the windows with τ ≤ 15 s, a fallback K run (`modes.py plan` prints `A needed|optional`, `RUN C ...`,
  `FALLBACK K ...`). `select_run` with no mode gives C; `INPUTS_MODE=K` gives the fallback; with no config.json
  (the picker stopped) `common.kc_run` and `modes.k_base` default to K. `K_MAX_TOL` (15 s) keeps its physical meaning
  (PLAN_v3.2 §1: one fly-over fixes the site along a track only while 2·v·τ < 3 km) but only gates the fallback.
- **`run.sh`.** The fallback K runs only when the picker stops with "the search needs two". With `INPUTS`, mode A's
  picker and step 1 run; its steps 2-5 and reports only with `WITH_A=1` or when a start is beyond 1 h. Without
  `INPUTS` the script is unchanged.
- **`regress.py`.** `k3` and `k15` become exact-route runs (C, K only on a stopped pick); `c60` stays.
- **Version.** K/C outputs become **v3.2.1**, so a v3.2 K/C folder (decoy verdicts) is refused, not reused.
- **Check.** Mode C with one window at τ gives the same `pairs.npz` as v3.1's config clock at 3, 15 and 60 s.
- **Docs.** `us/README.md`, `V3.2.md`, `./locate`'s help, the docstrings, `handoff/HANDOFF.md`, a PR description.

## 4. What is lost

- **Any check that a given time beats other times.** The decoys asked "does this time beat 19 random ones?", and the
  self-test measured how often a wrong time is "located". Both are gone. The only guard is the luck model (p_luck,
  E[others] < 0.5), the one mode A has always used, plus the offset scan (±(τ + 60 s)) and mode A when it runs.
- **What is known about the cost.** On `test_kt_evidence`'s luck-only generator (heterogeneous luck rates that the
  luck model's q often gets wrong; adversarial on purpose), a run's own verdict is "located" on 60 of 300 wrong starts
  (20 %); 19 decoys kept it under 1 in 20. Not a prediction for real clips. It matters only when the given time is
  wrong; the user feeds correct times (§5.5).
- **Whole-hour and end-as-start mistakes** are no longer named. With a wrong hour the clock filter keeps only pairs
  that fit the wrong time; the expected outcome is "not located", but a wrong "located" is possible.
- **K's wider evidence for exact times.** On the pair route, detections the picker dropped enter only as hold-outs
  (`kt_evidence` does this in C). Starting points remain the picker's kept fly-overs.

## 5. Decisions

2026-11-30 (the user took every recommendation):
1. **`WITH_A` is off by default.** With an input, mode A's steps 2-5 run only with `WITH_A=1` (or a start beyond 1 h).
2. **The exact route uses v3.1's picker.** K's re-trace and physical merge (5d) feeding the pair search may come later.
3. **No K fallback when C locates nothing**, for now. K runs only when the picker keeps fewer than two fly-overs.
4. **No decoys.** (The blind rule change planned with this is moot: PR-6 was dropped by the user.)

2026-12-01:
5. **No wrong-time self-test either.** `selftest_shift.py` and `regress.py --wrong-time` / `--wrong-date` are removed.
   Test clips are fed with correct start times; verifying wrong-time behaviour may be done later, as its own decision.
6. **Build on the stack tip.** One draft PR, `dev/v32-h` on `dev/v32-g` (#34), not the stale `dev/v32-fg`.

## 6. Owed on real data (the user's runs)

- Hash gate: mode A unchanged on every dev clip.
- `pairs.npz` identity: C single window vs v3.1 config clock at τ = 3, 15, 60 s.
- Runtime of the exact route and the K fallback on Oyster Bay (public start), with the compiled scorer.
- Graded dev clips at their correct start times: no "located" more than 5 km off.
