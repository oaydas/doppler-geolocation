# Pipeline v3.2 plan: a search that adapts to its inputs

Status: **plan, agreed in a brainstorming session on 2026-11-29; the decisions in §5 were made the same day.**
Base: `main` at `5bdc8e7` (TS11-TS20 added). Inputs to the plan:
- the TS02-TS06 known-start dev runs (summary);
- [BLIND.md](../../walkthrough/oyster_bay/us/BLIND.md);
- a code reading of v3.1;
- the opt-in heard quiet check on `dev/quiet-check-heard-aircraft` (PR-1b).

Rules this plan keeps:
- No setting comes from TS01-TS06 or Oyster Bay. Those clips show where the pipeline fails (written "seen in"
  below, diagnosis only). Every number says where it comes from; a value chosen by judgement is labelled "choice".
- With no input given, the pipeline gives v3.1's results. A change to that path is a separate, versioned fix
  (v3.1.1) that the user approves one by one.
- Nothing committed names aircraft (registration or ICAO address), site coordinates or absolute test-clip times.
  Graded distances never appear next to finalist coordinates, and low-entropy answer-bearing files are never
  hashed unsalted.

## 1. Mode design

A given start time removes the clock, the one nuisance parameter v3.1 searches for. In v3.1 the second fly-over
does two jobs: it fixes the clock and it gives a second line to intersect. **A known time does the first job, so
it is worth about one fly-over.** One fly-over at a known time puts the site in two patches beside each candidate
track, about 1-2 km by 0.5-1 km each (from the committed fits' median σ_t and σ_d/d at τ = 3 s). Every other heard
pass is then independent evidence.

### Inputs and the mode each selects

| Input | Realistic precision | Mode | How it changes the search |
| --- | --- | --- | --- |
| None, or date only | – | **A** | v3.1, unchanged |
| Start from a GPS or NTP clock, a user, or mains hum (when "dated") | 1-3 s | **K** if τ ≤ 15 s | §1.2 |
| Start rounded or floored to the minute | 30 / 60 s | **C** | v3.1 pairs with the clock filter, plus the clock passed into step 4 |
| File time stamp | ±minutes. It is often the **end** of the recording, in local time | **C** over a set | alternatives {stamp, stamp − length} × time-zone set |
| Possible time-zone or DST mistake | whole hours | **K/C** over a set | ±1 h (DST); −4…−7 h (CONUS daylight-time offsets, local time read as UTC); −8 h adds PST |
| Region or state | about 10⁵ km² | K/C only | filters the candidate sites; the best site outside the region is also reported |
| Site elevation | – | – | not needed from the user: the terrain tiles give it |
| "Near an airport", aircraft types | vague, often wrong | not used | a busy wrong site would look more likely |
| Recorder clock drift, air temperature | 0.05-0.24 s (20-100 ppm × 2,400 s); c ±3.5 % (0-40 °C) | ignored | inside existing tolerances: 4 s timing floor, ±8 % pitch, ±24 % speed |

**Mode boundaries:**
- **K/C at 15 s.** A known time fixes the site along each candidate track only while the along-track uncertainty
  2·v·τ is shorter than the 3 km hearing radius (`QUIET_R`). At 100 m/s (choice: a fast GA speed) that gives
  τ = 3000 / (2·100) = 15 s; at `V_MAX` = 150 m/s it would be 10 s.
- **Below about 3 s,** more precision buys nothing: 3σ of the fit's closest-approach time (median σ_t of the
  committed fits 0.56 s, so 1.7 s) plus about 1 s of ADS-B timing (choice) is already about 3 s.
- **C/A at 1 h** (choice). C's filter keeps about 2(τ + t_tol + 4 s) / 50,000 s of the wrong pairs, 50,000 s being
  roughly the daylight GA day. That is 1/41 at 10 min and 1/7 at 1 h. Beyond 1 h it adds little, so A runs, plus
  the explicit whole-hour alternatives.

### 1.1 Mode A (no input)

v3.1, with its picker and verdict unchanged; v3.1.1 only for the fixes the user approves (§2, PR-4).

### 1.2 Mode K (known time, τ ≤ 15 s)

1. **Seeds.**
   - Every usable fly-over fit seeds a search on its own; the picker's "needs two" stop doesn't apply in K.
   - Each candidate ADS-B piece airborne at the heard time ± (τ + t_tol), with speed and height inside the fit's
     windows, gives two patches, left and right of its track. Placement is analytic, in the style of step 2; afg's
     `run_search` corridors exceed its node limit at CONUS scale.
   - Size: about 1,060 prop/unknown aircraft are airborne on average (blind1 v1 log; perhaps 2× at the daytime
     peak, unverified). A typical GA fit passes 63-82 % of them, giving about 870-1,700 planes and 1,700-3,500
     patches, or 3,000-14,000 km². That is ln(8.1×10⁶ km² / that area) ≈ 6.4-7.9 nats: a proposal, not a location.
2. **Hold-outs.** Every traced, falling detection that isn't a duplicate becomes a hold-out, including the ones
   v3.1's keep rule drops. Two rules come with this:
   - hold-outs whose ±`HOLD_TOL` windows overlap form one test, scored as the best of the group;
   - the null applies one shared shift to the whole group.
3. **Scoring.** afg's spectrogram score and fine pass rank the patches, with the given clock passed in
   (`cfg["clock"]`). Every trace-consistent hypothesis inside the clock is checked, not the top 25.
4. **Evidence.** The existing shift-based luck model, with three changes:
   - q per hold-out is the larger of the pooled q and that finalist's own q, from 52 non-overlapping shifts;
   - E[others] is summed over every patch group that confirms anything;
   - p_luck becomes a dynamic program (exact enumeration is O(4ⁿ)), in K only.
5. **Decoys.** The whole K procedure is repeated at 19 decoy start times drawn within ±2 h of the given time (choice,
   so traffic is comparable), plus the whole-hour alternatives. The given time has to beat all of them: p ≤ 1/20.
6. **Verdict.** "located" needs all of:
   - E[others] < 0.5, as in v3.1;
   - the decoys beaten;
   - the offset scan consistent (§1.4);
   - no conflict with mode A (§1.4).

   Silence (a plane that should have been heard) may only turn "located" into "ambiguous". The audio margin is
   reported, calibrated against the decoys, and kept out of the verdict.

### 1.3 Mode C (15 s < τ ≤ 1 h, or a set of alternatives)

- v3.1's two-fly-over pair search with the clock filter, over the union of the alternatives' windows.
- The clock is passed into step 4 with tol = τ + `CLOCK_SLACK`.
- C keeps v3.1's kept fly-over set, because that set also drives step 3's quiet windows. Extra detections enter
  step 5 only, with the grouping and shared-shift null from §1.2.
- A "located" answer states which alternative it used.

### 1.4 Catching a wrong input

A given input is a hypothesis to test, never a fact. Three checks always run in K and C:
1. **Decoys and the whole-hour alternatives** (§1.2 step 5).
2. **An offset scan at the best site.** The rest of the recording is scored over ±(τ + 60 s) (60 s: choice, a
   minute-level typo), with no time gate. A peak outside ±τ means the given time is off.
3. **Mode A alongside.** A conflict is defined on answers only (sites more than 5 km apart, or starts further apart
   than the tolerance), never on evidence values, which differ between modes by design.

| K/C result | Mode A result | Reported |
| --- | --- | --- |
| located, checks 1-2 pass | not located, ambiguous, or the same answer | **located (given time)**, A noted |
| located | located elsewhere | **conflict: given time suspect**; both answers listed, nothing located |
| not located or ambiguous, checks 1-2 pass | anything | **A's verdict**, K's noted |
| checks 1 or 2 fail | anything | **A's verdict**, with "the given time is not supported; best offset X" |

An offset X of about whole hours, or about the recording length, points to a known mistake. Never refuse; warn and
fall back. Never combine a rejected time with other evidence.

## 2. Changes, in PR order

Each entry gives:
- **why**, the general reason;
- **numbers**, and where they come from;
- **seen in**, diagnosis only;
- **effect**, the expected change;
- **risk**, of a confident wrong answer;
- **cost**;
- **check**, the dev sanity check.

"Hash-gated" means `dev/golden.py` (PR-1) shows every output unchanged on every dev clip.

### PR-0: cleanup that changes no results (`chore/v3.2-cleanup`)

The proof for each item is in brackets.
- `trace_report.py:365`, `slides.py:352`: skip the step 5 parts when `holdout.json` is absent (TS03 crashed here).
  [after the verdict]
- `pick_events.py:194`: the stop message says "without a known clock" even when one is given (TS04). [stdout only;
  nothing parses it]
- `step1_extract.py`: add a `__main__` guard. flyloc's extract uses a process pool and breaks under spawn
  (Windows/macOS). [nothing imports it]
- Docs:
  - `us/README.md:114` `OYSTER_SPEC` → `SPEC`;
  - root README "pipeline v2" and "two pipelines";
  - test-suite/README's "commit result.json and logs" (the dev runs committed checksums instead);
  - stale v2 text in the reports (d ≤ 15 km, "15 checked", the v2 verdict equation) and in the step 3/4/5
    docstrings.

  [docs and report text]
- Delete the unused `MIN_FLY_MULTI` at `common.py:81`. [grep: no reader]
- viz: write `error_m` only with `--show-truth` (`export_layers.py:335`). It leaks the error to the runner.
  [viz is outside the pipeline]
- `trace_report.py:175`: the plotted closest point is a global argmin over ±180 s; use the minimum nearest the
  heard time. [figures only]
- Outside git: the grader corrects the key's `heard_in_audio` flag (TS06).

Risk: none.

### PR-1: dev harness, tests, CI (`dev/harness`)

- **Why:** changes can't be judged, or proven harmless, without a reproducible run on dev data.
- **What:**
  - `us/dev/regress.py` runs Oyster Bay (hand-picked and automatic) and TS01-TS06, each with no time and at
    τ ∈ {3, 15, 60} s. 3 s matches the dev runs; 15 s is the K/C boundary; 60 s is a time floored to the minute.
  - The pipeline always runs blind, on copies outside git. Grading comes afterwards, from `DEV_TRUTH`.
  - `DEV_TRUTH` and `DEV_OUT` are refused if they resolve inside the repo, and `blind_check.sh` checks for
    `DEV_TRUTH`.
  - `REC_ROOT` keeps re-picks out of the tree.
  - A `prepare` step rebuilds `work/NAME.spec.npz` and `boxes.json` for committed configs, so a fresh clone can
    run them and the reports stop crashing without `boxes.json` (`trace_report.py:356`, `slides.py:345`).
  - `dev/golden.py`: content hashes of every output, run twice to prove determinism, with the type table and
    terrain pinned.
  - `run.sh` calls `${PYTHON:-python3}`, proven by the hashes.
  - Unit tests that need no ADS-B: `quiet_intervals`, `resample`, `curve_fits` on synthetic Doppler, config forms.
    An end-to-end run on afg `simulate` output, report-only.
  - Root CI: ruff (report-only until main passes), the afg tests and `build.py check`, flyloc selftest, the `us/`
    tests on 3.11 and 3.13, `blind_check.sh --allow-known-history` on a shallow checkout. No LFS.
- **Numbers:** picker recall = heard passes with a kept fit within `HOLD_TOL` = 15 s (the pipeline's own rule).
  Precision = kept fits with a heard pass within 15 s.
- **Effect:** every later PR shows results per clip. Committed output is limited to redacted per-clip changes
  (verdict, finalist count, E[others], error distance); raw diffs stay in `DEV_OUT`.
- **Risk:** none to results.
- **Cost:** about 1-2.5 h warm for the whole matrix; 2 ADS-B days, about 4 GB each (step1_extract.py:3; TS02's
  download was 1.8 GB).

### PR-1b: the heard quiet check, opt-in (`dev/quiet-check-heard-aircraft`, hash-gated)

The branch adds `QUIET_MODE=heard` to step 3. It asks each nearby aircraft whether its own tone is in the
recording: it searches f0 from 40 to 400 Hz along the aircraft's predicted Doppler curve and compares the result
with the same curve laid over wrong times of the recording. It also adds `quiet_heard.py`, `quiet_audit.py`,
24 synthetic tests and `QUIET.md`. The default, `QUIET_MODE=v2`, keeps step 3's logic. The branch merges cleanly
onto `5bdc8e7`.

**How it lands:**
- After PR-1, so the "v2 unchanged" claim is hash-gated on every dev clip; the branch checked it on Oyster Bay only.
- Before PR-3, which moves its settings into `settings.py`.
- Its tests join PR-1's CI.
- Mode A keeps `QUIET_MODE=v2`, and so does the blind batch's mode A.

**Changes needed before it is used in any mode:**
1. Fix the known test-tone bug. The tone is credited by bookkeeping instead of being drawn into the map, so
   "unheard" is overcalled. Until then its rejection counts are upper bounds (QUIET.md, "Known limits").
2. Settings read from the environment (`_env`). A blind run records them, and refuses any `QUIET_*` or
   `HEARD_*` override.
3. `quiet_audit.py --suite-clip` reads the whole key and the grader's site cache. Switch it to `DEV_TRUTH`, under
   PR-1's custody rule, and allow TS01-TS06.
4. Same family as 4a: "each airframe counts once, by its closest pass", and passes at a track end are skipped.
   Test every pass, with the same minima code.
5. The planned speed guard for "unknown" aircraft that are really jets: use 186 m/s (4b's bound), not a cut
   taken from a sample of aircraft.

**Its role in v3.2 (PR-5, K and C only, at finalists, never as a step 3 veto):**
- **Heard planes are extra evidence.** The test is the f0 search plus wrong-time null that §3 says scoring an
  undetected plane needs. A plane that comes out "heard" counts like a hold-out, with its luck rate taken from its
  own wrong-time null. It is grouped with detection hold-outs, so one plane at one time counts once. With a known
  time, its ±6 s clock slip shrinks to ±τ.
- **An unheard plane inside the radius** downgrades "located" to "ambiguous" and never rejects a site. The
  branch's own data argue for that caution:
  - no class of aircraft has a measured distance inside which it must be heard;
  - one class varied by 20 dB on one recorder;
  - the true sites passed partly through "masked";
  - Oyster Bay's true pair was rejected in 5 of 125 shifted-spot cases.
- It runs inside every decoy too.
- **Cost:** about 0.5 core-s per aircraft (Oyster Bay: 3,421 aircraft in 232 s on 8 workers). About 1 min per
  run at the finalists, about 20 min more over 20 runs (the true time plus 19 decoys).

**Why not in mode A now:**
- Heard mode is a hard veto, and its "unheard" verdicts are inflated by the bug above.
- The evidence for it is one clip moving across one bar: Oyster Bay's E[others] went from 0.555 to 0.397,
  against a bar of 0.5.
- Its first build gave a wrong "located" on TS01, before `QUIET_KEEP_V2` existed.

Turning it on in A would be a separate v3.1.x decision, made after the fix and a blind check.

**Step 0 (your machine, no PR):** reproduce the committed v3.1 records and check determinism, then tag
`pipeline-v3.1`. If the records don't reproduce, record the environment difference before any refactor.

### PR-2: diagnostics in new files (`dev/diagnostics`, hash-gated)

- **Why:** dropped fits and the matcher's reach can't be audited today; the pick logs are not in git.
- **What:**
  - `candidates.json`: every box tried, with its fit, σ, drop reasons, gated fraction and trace-end slopes;
  - a step 5 sidecar file: which criterion opened the power gate, the null rms for every trial, the number of range
    minima per piece;
  - a step 2 count of piece pairs with more than one valid crossing.
- **Effect and risk:** none.
- **Cost:** minutes.

### PR-3: refactor (`dev/refactor`, hash-gated)

- **What:**
  - A no-I/O `settings.py`, imported by the picker and `common.py`. This ends the duplicated constants.
  - `V_MAX = 150` m/s, equal to afg's plausibility cut; the picker's 160 is dead code behind it, so results stay
    identical.
  - Importable `measure()` and `same_pass()` (closures at `pick_events.py:118, 148`), the keep and merge loop,
    step 5's pass 1 as `pass1()`, and a `curve_check` that returns its rms.
  - A shared terrain cache, `WALK_DATA` falling back to `FLYOVER_DATA`, and a version tag in `WORK`.
- **Tests:** step 2 crossing and strip geometry, and `p_luck` against the binomial tail.
- **Effect and risk:** none.

### PR-4: v3.1.1 fixes, one PR each, each approved separately (`dev/v311-<fix>`)

Each PR lists which golden hashes changed and the redacted per-clip changes. 4a-4d were approved on 2026-11-29
(§5); 4e was not.

**4a. The step 5 matcher tests every pass.**
- **Why:** `step5_holdout.py:262-285` keeps only the closest 4 s sample per track piece, against its own
  docstring. Planes fly circuits and come back, so the closest approach of the day often isn't the pass that was
  heard.
- **What:**
  - afg's `cpa_events` on a read-only view of step 5's samples gives every local range minimum. The same rule
    applies to the test, the luck null and `n_hour`.
  - `curve_check`'s window and the pitch-split centre (`:150`) are taken at each minimum's own time.
  - Minima at a track end are kept for traced hold-outs, where the 50 % coverage rule rejects a pass that fell in
    an ADS-B gap. Timing-only hold-outs keep one tuple per piece, because nothing can reject a track end at an
    airport.
- **Numbers:** no new constant; the existing `n_hour` window [−3600, length + 3600] s bounds the search.
- **Seen in:** TS06 only (one clip). The reason is the code contradicting its docstring.
- **Effect:** confirmations and q both rise, so verdicts don't move one way only. TS06 likely becomes located.
- **Risk:** higher at busy fields, where pooled q undercharges wrong finalists. K takes the larger of pooled and
  per-finalist q (§1.2).
- **Cost:** step 5 stays at about 20-60 s.
- **Check:**
  - old matches ⊆ new, compared on (piece, heard time ±2 s);
  - TS03 byte-identical;
  - TS05, and TS02's 1,523 km finalist, never located;
  - no "located" more than 5 km off on any dev clip.

**4b. Step 5's speed window.**
- **Why:** the picker admits fits up to 150 m/s, but step 5 matches only up to 120 m/s, so a turboprop-speed
  hold-out can never confirm.
- **What:** upper bound `V_MAX` × 1.24 = 186 m/s. 1.24 is afg's search-window floor (20 % + 4 %), reused. The lower
  bound stays at 15 m/s, for helicopters.
- **Seen in:** TS03 only (one clip, as illustration; there the pass was dropped by the picker before step 5).
- **Effect:** fast hold-outs become testable.
- **Risk:** low. The null uses the same window, so q rises with it.
- **Cost:** none.
- **Check:** as 4a.

**4c. Step 2's height bound uses height above ground.**
- **Why:** `hagl = h + 30` (`step2_pairs.py:56`) is height above sea level, so at sites above about 1 km elevation
  it wrongly rejects or misplaces passes.
- **What:** subtract the terrain height under each surviving sample (same `Terrain`, same datum as step 3).
- **Numbers:** none new.
- **Seen in:** none (found by reading the code).
- **Effect:** none at low sites.
- **Risk:** low.
- **Cost:** about 1-2 min of tile sampling.
- **Check:** low-elevation dev clips change little or nothing.

**4d. One height rule for the track builder.**
- **Why:** `common.afg_tracks` (step 4 and step 5's curve check) falls back to barometric altitude at standard
  pressure, without the geometric-minus-barometric offset `common.heights` applies in steps 2, 3 and 5's pass 1.
- **Numbers:** about 110 m on a 1000 hPa day (13 hPa × 8.3 m/hPa), comparable to the distance uncertainty.
- **Seen in:** none.
- **Effect:** model slant distances change by up to about 100 m on baro-only tracks.
- **Risk:** low.
- **Cost:** none.
- **Check:** changes limited to step 4 and 5 scores.

**4e. Candidates, not yet changes,** decided only after PR-2's logs count how often each matters:
- the power gate without its speed criterion, which opens exactly when the plane disagrees with the fit (the gate
  constants came from TS01 only);
- splitting tracks at ADS-B new-leg flags;
- leaving gliders and balloons out of the propeller classes.

### PR-5: v3.2 modes K and C (`dev/pipeline-v3.2`)

- **Why:** the information argument in §1.
- **Where the code lives:** new `kt_*.py` files, driven by an `inputs.json` that never goes into `config.json`.
  Lifting the "needs two" stop and the plain-spectrogram re-trace are new entry points; mode A's calls stay as
  they are.
- **What:**
  - dispatch, inputs and alternatives (§1);
  - K seeds, hold-outs, evidence and decoys (§1.2);
  - C (§1.3);
  - wrong-input checks (§1.4).
- **Picker, in K only. A keeps v3.1's picker by rule:**
  - No residual cut. The residual measures structured model error, not junk: it is 2-9× the ridge noise on all 30
    committed fits, consistent with gusts of 1-3 m/s (0.3-0.9 % of pitch). σ already widens a seed's windows, and
    the luck model prices a hold-out. **No new percentage replaces the 1 % cut.**
  - Boxes split across closest approach are merged by a physical check: the gap lies where window smear or
    transient gating predicts a hole, within the detector's own rise and jump tolerances. Consecutive pieces join
    in time order, which replaces `MERGE_GAP`.
  - Measurement re-traces on the plain spectrogram, because the steady view removes the slow ends of a pass. This
    is an afg edit (en, sync, tests).
  - **No new σ inflation factor.** σ-based rules keep afg's existing window floors (20 % on v, 8 % + 4 % on k),
    which already absorb a miscalibrated σ. Dev (fit − truth)/σ is reported as a check, never as a setting.
- **Numbers:**
  - n_eff ≥ 8 to admit a hold-out (choice: 4 fit parameters plus 4 degrees of freedom; σ is then good to about 35 %);
  - grouping window 2 × `HOLD_TOL` = 30 s;
  - 52 shifts = 2 × (900 − 120) / 30, using step 5's existing shift range (`step5_holdout.py:96`);
  - 19 decoys (p ≤ 0.05; 39 for p ≤ 0.025 if you accept the runtime).
- **Logged only, not in the verdict:** graded hold-out p-values and a pitch-step ordering. Only TS02 favours them,
  while TS01's true plane needed the step.
- **Seen in:** TS03, TS04 and TS05 (passes dropped, misfit or split); TS04 (stopped with one fly-over).
- **Effect (estimate from the run records, not evidence):**
  - TS04 runs at all;
  - TS03 and TS05 regain dropped or split passes as hold-outs;
  - TS02 and TS06 already ranked the true pair #1, so they gain only from 4a;
  - mode A is unchanged.
- **Risk:** correlated luck at busy sites, handled by the grouping, the shared shift, per-finalist q and the
  decoys. A wrong given time is caught by §1.4.
- **Cost (unverified):** about 10-25 min per K run, against v3.1's 1.5-9 min. Measure it first on Oyster Bay,
  whose start time is public.
- **Check without the key:**
  - treat each luck shift in turn as the real time: every finalist is then wrong, so any "located" is a false
    positive;
  - run dev clips with a wrong date (+7 days, same weekday): every "located" is false, except weekly regulars,
    which are recorded separately;
  - mode A's golden hashes are unchanged.
- **Check with `DEV_TRUTH`:**
  - p_luck calibration on finalists more than 5 km from the truth;
  - no "located" more than 5 km off on any dev clip in any mode.

### PR-6: blind protocol (`chore/blind-protocol-v3.2`), before the freeze

- **Why:** leak-free custody of the given times.
- **What:**
  - A grader tool writes one `inputs.json` per condition with an opaque label, plus a salted commitment of the
    label mapping (SHA-256 over a ≥ 128-bit nonce plus the file). An unsalted hash would leak the start time:
    there are only about 86,400 possibilities.
  - Pre-registered rules in BLIND.md (§4).
  - `blind_check.sh` also checks the machine for other key locations.
  - The batch script, a dress rehearsal on dev clips, then the freeze tags `blind/<clip>-pipeline-v3.2`.
- **Cost:** under 1 h, plus the rehearsal.

## 3. What this plan does not do

| Idea | Why not |
| --- | --- |
| Loosen the residual cut from 1 % to about 2 % | the number would come from TS03; the cut is removed in K, and A keeps it as it is |
| Break ties on the audio margin | no null distribution; the margin grows by chance as the candidate pool shrinks (TS02: 12 % over 36 pairs, 25 % over 2) |
| Graded or pitch-ordered hold-out evidence in the verdict | one clip for, one against; logged only |
| A hard silence veto over the whole recording | real recordings miss passes (idle power, wind, ground effects) |
| Picking with ADS-B in the picker | about 1,000 planes are airborne at once, so some plane "explains" almost any fit; circular |
| Scoring every plane that no detection covers, at every patch | needs an f0 search and an audibility model; hours of runtime. PR-1b's heard test covers the finalists only |
| Restricting f0 to blade-pass rates | about 1 in 5 committed fits track a tone above 180 Hz (often a harmonic) |
| c from temperature; switching terrain source; re-syncing afg upstream | changes v3.1 for a gain below the fit noise |

**Shared code:**
- afg fit and curve model; flyloc ADS-B and aircraft class; `common.resample` plus afg `Resampled`; Terrarium
  terrain; step 3's quiet veto; c = 343.
- The other copies stay inside their standalone tools and are never imported. afg is a frozen fork, edited only
  through en, sync and tests. flyloc stays as a baseline (README, selftest in CI).
- viz moves to flyloc's cache and gains a `ranked.json` reader later.

## 4. Blind plan

**Clips.**
- TS07-TS10 are blind only by procedure: their answers are in git history.
- TS11-TS20 were curated outside git. Their key's clocks are estimates derived from aircraft.
- All twenty share one ADS-B day (2024-04-06, a Saturday), so a result says nothing yet about other days' traffic.
- No machine or session that held any key, or made or used `DEV_TRUTH`, runs the batch.

**Conditions per clip, in one batch.** Each condition runs in its own session, which sees only its own
`inputs.json`. Otherwise comparing the given times would reveal which one is true.
1. **A, no time.** All A runs are committed and pushed before any time is delivered.
2. **K, the true time.** τ is set per clip by the grader before the batch: 3 s (as in the dev runs), or the
   curator's stated uncertainty for TS11-TS20 if it is larger. Because the TS11-TS20 clocks come from aircraft,
   this condition is a best case there.
3. **K, one wrong time**, chosen by the grader by a seeded permutation from four real mechanisms:
   - DST, ±1 h;
   - local time entered as UTC, −k h with k drawn uniformly from {4…7}, independently of the clip's zone;
   - the file's end time taken as its start: + the recording length (2,400 s);
   - minute rounding, ±15-30 s.
4. **C, the true time floored to the minute,** τ = 60 s.

The version string of mode A (v3.1 or v3.1.1) is frozen before the batch.

**Pre-registered rules.**
- Safe: no "located" more than 5 km off, and every wrong-time run flagged. 5 km is the 3 km hearing radius plus
  the 1.6 km scoring grid half-width, rounded.
- Useful: K with the true time locates at least half the clips.

Metrics are per condition, at clip level only, because the conditions of one clip are not independent. Stop only
for protocol or environment faults; crashes, timeouts and bugs are recorded as verdicts. Before grading, commit only
`RUN.md` (conditions named by opaque label, no given times), verdict lines and salted hashes. Grade once, after
every verdict is pushed. Afterwards commit only a redacted SUMMARY, as for TS02-TS06.

**What n buys** (95 % upper bound on the confident-wrong rate with none seen):

| Clips | Bound |
| --- | --- |
| 4 | 53 % |
| 10 | 26 % |
| 14 | 19 % |

So the wrong-date dev runs carry most of the safety evidence.

**Runtime (unverified):** about 1 h per clip. That is A (1.5-9 min) plus two K runs (10-25 min each) plus C, so
about 4 h for TS07-TS10 and about 14 h for all fourteen.

## 5. Decisions (2026-11-29)

1. **4a, the matcher fix, goes into mode A as v3.1.1**, after the refactor, with `pipeline-v3.1` tagged first.
   Mode A in the blind batch is therefore v3.1.1.
2. **4b-4d go in, each as its own PR.** 4e waits for PR-2's logs.
3. **Mode C prices E[others] with decoys**, the same rule as K.
4. **Runtime: 19 decoys accepted**, about 10-25 min per K run plus about 20 min for PR-1b's heard test. Decided
   again after the Oyster Bay measurement.
5. **The v3.2 batch spends all fourteen of TS07-TS20 at once.** Another externally curated suite starts for v3.3,
   ideally on other dates.
6. **The heard quiet check (PR-1b)** lands as opt-in after PR-1. It is used in K/C at finalists after its
   test-tone fix, and stays out of mode A.
7. **`MAIN_BREAKDOWN.md` stays untracked.**

**Needs the user, outside git:** the grader makes `DEV_TRUTH` (the TS01-TS06 start times and pairs). PR-1's
harness can run without it, but can't grade.
