> **Old notes.** This was the pipeline's README until version 3.3 (December 2026). It explains, change by change, why
> each rule is what it is up to version 3.2.1. For how the pipeline works today, read
> [its README](../../walkthrough/oyster_bay/us/README.md).

# Oyster Bay: searching every flight in the US, from the real audio

Given only the recording and its date (2026-09-08), find where it was made. The search covers every
aircraft adsb.lol saw over the continental US that day; the answer key is read only at the end, to grade.

**Result (pipeline v2, fly-overs traced by hand):** the pipeline's top answer is the true pair, N22NY (Pilatus PC-12) and N93CQ (King Air 350).
- The spot is **110 m** from the true microphone position.
- The recording start is **0.4 s** off.
- It wins out of 3,190 flight pairs that could geometrically have made the two fly-overs.

On the audio alone its lead is only 1 %. The held-out third fly-over is what separates it: of the top 15
candidates, only the true spot has a plane there at that moment.

## What is being measured, in plain words

1. **The sound.** A propeller plane hums at a steady pitch. Flying towards you it sounds higher, flying
   away lower, like a passing siren. On a spectrogram (a picture of sound: time left to right, pitch
   bottom to top, brightness = loudness) one pass draws a falling curve.
2. **What one curve tells us.**
   - *When* the plane was closest: the middle of the fall.
   - *How steep* the fall is: steepness = speed² ÷ distance, so close or fast planes fall sharply.
   - The plane's own *pitch*.
   - Its *speed*, in principle, from the gap between the high and low ends. Here those ends are too faint
     to read, so timing and steepness carry the search.
3. **Two curves fix a place.** Fly-over 1 is at 2155 s and fly-over 2 at 3074 s, 918.6 s apart. Somewhere,
   one real plane passed a spot making curve 1, and 918.6 s later another passed the same spot making
   curve 2. Almost nowhere in the country fits both.
4. **The flight data.** Every airliner and most small planes broadcast their GPS position (ADS-B).
   adsb.lol archives a whole day: 79,049 aircraft worldwide, 46,314 of them over the US on this day.

## The steps

The numbers in this table are the v2 Oyster Bay run above; what v3.1 changes in each step follows the table.

| Step | Question it answers | Oyster Bay numbers (v2) | Time (4 cores) |
|---|---|---|---|
| 1 `step1_extract.py` | Where was every aircraft over the US that day? | 46,314 aircraft | 5 min |
| 2 `step2_pairs.py` | Which two real planes could have made fly-overs 1 and 2, and where would the microphone be? A plane is closest when it is abeam you, so the microphone sits on the line through the plane at right angles to its heading. Two planes' lines cross at one spot; keep it if the timing (918.6 ± 12 s) and the steepness of both curves fit there. | 126,249 propeller flight pieces, 32 million sample pairs checked → **3,190 flight pairs** | 1 min |
| 3 `step3_quiet.py` | Quiet check: while the recording hears nothing, did a propeller plane pass within 3 km (helicopter 2.5 km)? It would have been heard, so that spot is wrong. Jets are not counted: an airliner roars but makes no propeller tone. | **1,204 pairs** pass | 1 min |
| 4 `step4_score.py` | The audio test: for 81 spots around each crossing, `afg` models the exact curves a microphone there would hear from the two planes' real paths, including turns, climbs and the sound's travel time. It measures how bright the spectrogram is along both curves on one shared clock, then refines the best 40 pairs to 25 m and checks the model follows the traced ridge. | 90,477 spots scored; true pair 4th after the coarse pass, **1st after the fine pass** | 3 min |
| 5 `step5_holdout.py` | Hold-out: the recording has a faint third fly-over at ~1,409 s that steps 2–4 never used. At each top spot, on its own clock, does a real non-jet plane pass within 10 km at that moment? | **only #1 passes**: N7681Y (PA-30) 8.2 km away, heard at 1,406 s | 1 min |

### What pipeline v3.1 changes (the current code)

v3 and v3.1 were written after test-suite clip TS01 (its history is in [BLIND.md](../../walkthrough/oyster_bay/us/BLIND.md)). The Oyster Bay
numbers above are from v2 and have not been re-run for this page.

- **0, picking fly-overs (`pick_events.py`).** Fly-overs fitted beyond 10 km are refused. Two kept candidates are
  the same pass only if they are heard closest within 8 s at speeds within 25 %. Two detection boxes that touch
  are also tried as one, and the merge replaces a part only if it fits better.
- **Multi-pair search (steps 2-4).** With 5 or more kept fly-overs, up to 6 pairs of fly-overs are searched, each
  holding out all the others. Each extra search gets its own config in `recordings/<name>/S<k>/` and its own work
  folder `$WALK_DATA/us/<name>/S<k>/`; `run.sh` runs steps 2-4 once per search. With fewer than 5 fly-overs only the
  primary pair (the two strongest, as in v2) is searched, because one hold-out per search is too little evidence.
- **4, audio score.** The fine pass refines the best 100 pairs (v2: 40), and step 5 checks the best 25 distinct
  pairs of each search (v2: 15).
- **5, hold-out check.** A pilot can change engine power during a pass (TS01's hold-out did), so the pitch drops
  more than Doppler allows. When the candidate plane's ADS-B shows a climb-rate change of 1.5 m/s or more, or the
  fly-over's fitted speed is at least 1.25 × the plane's real speed, the check allows one pitch step of up to 25 %
  at closest approach. The mean pitch still stays within ±8 %. The luck check uses the same rule, and skips any
  wrong time that would land the hold-out on another measured fly-over. A fly-over that the primary search's
  finalists confirm only with a pitch step is suspect, and searches built on it are dropped.
- **5, verdict.** Answers are ranked by **p_luck**, the chance that luck alone gives their evidence over their own
  hold-outs. E[others] is the expected number of other answers that luck would make as unlikely. "Located" needs one
  answer on top, alone, with E[others] < 0.5. Finalists of different searches that agree (within 2 km and 10 s) are
  one answer and pool their confirmed hold-outs.
- **Clock option.** When the recording's start time is known, pass it in: step 2 keeps only pairs whose planes are
  heard at those UTC moments, and step 5 keeps only finalists whose start is within the tolerance + 4 s. On TS01 this
  cut 9,503 flight pairs to 10.

### What v3.1.1 changes (PLAN_v3.2 PR-4a, 4b, 4c, 4d)

- **5, every pass is tested.** v3.1 matched each ADS-B piece only at its closest sample, so a plane that flew a
  circuit and came back was tested on the wrong pass. Step 5 now tests every local range minimum of each piece
  (afg's `cpa_events`), in the timing test and the luck check alike, so for a hold-out with a trace the extra chances
  also raise its luck rate. Minima at a track end count for hold-outs with a trace; a hold-out without one keeps
  v3.1's one test per piece, and its luck rate (`n_hour`) still counts only those tests, so it comes out as in v3.1.
  The curve check's pitch step sits at the closest approach of the pass being tested. Every v3.1 timing match is
  still tested (its curve check can differ: the pitch step's centre moved, and a plane's ADS-B window widens with its
  extra passes). `WORK/VERSION`
  says v3.1.1, so a v3.1 work folder is refused: use a new `WALK_DATA`.
- **5, fast hold-outs can confirm (4b).** Step 5 matched only planes flying 15-120 m/s, but the picker keeps fits up
  to 150 m/s, so a hold-out at turboprop speed could never confirm. The top is now 186 m/s: 150 m/s × 1.24, where
  1.24 is the narrowest speed window afg's own search gives a fit (20 % + 4 %). The luck check uses the same window,
  so the luck rates rise with it, both the traced ones and the timing-only chance (`holdout_chance_each`, from
  `n_hour`). `holdout_diag.json`'s minima (the speed column) and `tracks_holdout.npz` follow the same window. The
  bottom stays 15 m/s, for helicopters.
- **2, heights above the ground (4c).** Step 2 took a plane's height above sea level (h + 30) as its height above
  the microphone, so over high ground it put planes too high: a low pass over a site at 1.5 km was dropped as out
  of reach, or placed with the wrong slant distances. It now subtracts the terrain under each plane (the same tiles
  and datum as step 3: ground at elevation - 30 m ellipsoidal). Over sea-level ground the numbers are v3.1's
  exactly, but the search covers the whole country, so pairs over high ground anywhere change, and with them
  `pairs.npz` and every later step. The terrain is looked up only for samples that could be a fly-over (speed,
  slant and clock tests, and high enough to clear the 30 m floor); the tiles go into the shared terrain folder, downloaded with
  aria2c (missing tiles in one batch; aria2c retries, and a failed tile is tried twice more). A first run downloads up to about 4,000 zoom-9 tiles (estimate: the CONUS
  box holds 4,080, a day's traffic touches fewer) at about 68 kB each (measured on 63 tiles), so up to about
  280 MB, once for every recording.
- **4 and 5, one height rule (4d).** Steps 2, 3 and 5's timing test give a sample with only a barometric altitude
  its aircraft's median geometric - barometric offset, but the afg tracks of step 4 and step 5's curve check took
  such a sample at standard pressure without it: on a 1000 hPa day about 110 m too high (13 hPa × 8.3 m/hPa, afg's
  pressure-altitude rate). They now use the same rule, written above sea level as afg expects (the microphone at
  elevation + 2 m). A sample with a geometric height, and every sample of a plane that broadcasts no geometric
  height, keep v3.1's height exactly; a baro-only sample of a plane with fewer than 3 samples carrying both, which
  steps 2 and 3 already dropped, is dropped here too, and the gap it leaves splits the track at 45 s as in steps 2
  and 3 (so a track can lose samples or split into pieces, not only change height). Only `tracks_pairs.npz`,
  `tracks_holdout.npz` and every output downstream of them can change: the step 4 scores, step 5's curve check
  and so its confirmations, luck rates and verdicts in `holdout.json`, and the ranking built on them.
### Step 4 speed (PR #16; the same ranking)

Step 4 runs afg's scorer compiled with Numba (`fastscore.py`) on 4 threads in one process. Before, it ran in 4
worker processes, which failed on Windows (the workers started empty: `KeyError: 'model'`) and would each have
copied the 290 MB spectrogram. `check_fastscore.py` compares the two scorers on real spots.

Measured on Oyster Bay (2,801 pairs, 180,329 spots, the real-audio spectrogram), on a Core Ultra 7 155H laptop.
The old 4-process version could not run there, so its column is the 1-core time divided by 4, a best case:

| | afg's scorer, 1 core (`STEP4_MODE=reference`, measured) | old 4 processes (estimate) | compiled, 4 threads (default, measured) |
|---|---|---|---|
| coarse pass | 517 s | ~130 s | 20 s |
| fine pass (100 pairs) | 2,315 s | ~580 s | 46 s |
| whole step (including 35-45 s loading tracks) | 2,892 s | ~750 s | 128 s |

Against the 4-process estimate that is about 6x faster; on one core the compiled scorer alone is about 4x faster
per coarse spot and 9x per fine spot.

Both runs give the same ranking: identical pair order over all 2,801 pairs, the same 212 hypotheses (pairs,
positions, clock shifts, pitch, trace check) in the same order, and totals within 2e-6. `STEP4_PRUNE=500` (off by
default) scores the middle spots first and the full grid only for the best 500 pairs. It saves about 15 s more,
but 10 of the 100 pairs sent to the fine pass change, so it is not used.

In the v3.2 stack the same driver (`scorer.py`) serves step 4 in modes A and C and `kt_score.py` in mode K: the
per-window clock of modes C and K goes into the compiled coarse pass as one clock per spot, and
the fine pass keeps v3.1's four groups per window whatever `STEP4_WORKERS` is.
- `STEP4_MODE=reference` is afg's own scorer, serially: every output is v3.1.1's bit for bit, so `dev/golden.py`
  hash gates against records made before PR #16 run with it. The compiled default sums float32 samples in float64
  where afg sums them in float32, so its scores (and `coarse.npz`, `ranked.json`, `ranked_k.json`) differ in about
  the 7th digit; compare such runs with `dev/golden.py close REF_DEV_OUT FAST_DEV_OUT` (K/C folders included):
  scores within `--rtol` (1e-5), coordinates within 1e-7 deg, times within 1e-3 s, printed lines within one unit of
  their last place, integers, strings and order exact. `golden.py record` notes `STEP4_MODE`, `STEP4_WORKERS` and
  numba's version, so `compare` says when two records come from different scorers.
- `STEP4_PRUNE` changes results: a blind run (`FROZEN=1`) and `blind_check.sh` refuse it, and `dev/regress.py`
  strips it.
- Windows: the heard test's process pools (`step3_quiet.py` with `QUIET_MODE=heard`, `kt_evidence.py`) need fork,
  which Windows lacks; there they run in one process, with the same results.

## The top of the ranking (v2)

| # | Pair | Audio score | Held-out fly-over | Distance from the answer |
|---|---|---|---|---|
| 1 | N22NY PC-12 + N93CQ King Air 350 | 18.97 | N7681Y at 8.2 km, 1,406 s | **0.11 km** |
| 2 | N811KV P180 + N969TM SR22 (Florida) | 18.76 | nothing | 1,692 km |
| 3 | N526TW PC-12 + N69622 C310 (Long Island) | 18.33 | nothing | 102 km |
| 4 | N946RB PC-12 + N779C SR22 (Texas) | 18.28 | nothing | 2,291 km |
| 5 | N979CT BE20 + N970NA PC-12 (Colorado) | 18.25 | nothing | 2,674 km |

Each of the 15 checked had a 0–5 % chance of passing the hold-out by luck (how many slow planes pass that
spot in a day × 30 s ÷ 86,400 s). That adds up to about 0.25 lucky passes expected among them.

## What to be careful about (v2 run)

This is **not a blind test**. The settings were fixed before this nationwide run, but three of them were
chosen after seeing earlier results on this same recording:
- **Jets don't count in the quiet check.** A regional run with `afg`'s default (jets within 2.5 km count)
  threw out the true spot: it sits under the LaGuardia approach, with 22 jets inside 3.5 km during the hour.
  dopplertrack and doppler-locate both count only non-jets, but the change was made after seeing that.
- **Pitch sweep ±8 %.** The straight-line fit of fly-over 2 says 132 Hz; the real, descending King Air
  needs 125.6 Hz. `afg`'s default ±0.6 % could not reach that. doppler-locate uses ±8 % for the same reason.
- **Hold-out rule.** Timing only, any non-jet within 10 km and ±15 s. It was set in an earlier session
  after seeing the answer.

Other limits:
- The two fly-overs' boxes were traced by hand. The detector does rank them first and second, but it is
  not yet automatic end to end.
- The audio alone gives only a 1 % lead; without a third fly-over the honest verdict would be "ambiguous".
- 87 of the 1,204 pairs could not be scored because their ADS-B has gaps around one of the passes.

The real test is a new recording run with these settings frozen.

## Run it

Needs ~10 GB free in `WALK_DATA`, aria2 (`aria2c`: every download goes through it) and network access to github.com
(the day's flight archive), the AWS terrain tiles and the tar1090-db type table. The simplest way to run it is
`./locate AUDIO DATE` from the repository root (README); `run.sh` below is what it runs. Step 1 downloads the day's
adsb.lol archive (`adsblol/globe_history_YYYY`,
release `vYYYY.MM.DD-planes-readsb-prod-0`, about 2-4 GB) into `$WALK_DATA/adsb/` if it is not there yet, with
aria2c on 8 connections, resuming a part that was cut off; it lists the parts through GitHub's API and, where that is refused, by trying the
release's download links (`.tar.aa`, `.tar.ab`, ...). For the steps run one by one, the spectrogram comes from
`afg_cli.py spectrogram audio/oyster_bay.webm --out work/oyster_bay` (default settings); `run.sh` makes its own.
With `WALK_DATA` unset, the steps and `run.sh` use `$FLYOVER_DATA` (the project's data folder, outside the repo,
same `adsb/` layout; with neither set, the steps use `us/data` as before and `run.sh` stops). Terrain tiles are
cached once in `$WALK_DATA/terrain/` for every recording (up to about 280 MB from v3.1.1; a tile already in an
older run's `$WALK_DATA/us/NAME/terrain/` is read from there). `$WALK_DATA/us/NAME/VERSION` names the pipeline version that made
the folder (`settings.PIPELINE_VERSION`, with the git commit); a step stops on a folder made by another version, so
use a new `WALK_DATA` (or delete the folder) after a version change. A folder made before VERSION existed is
labelled v3.1. The picker's `recordings/NAME/` files carry no VERSION: `run.sh` reuses them whenever `config.json`
exists, so delete them after a PR that changes the picker. The frozen settings are in `settings.py`.

```bash
export WALK_DATA=/path/with/space SPEC=$PWD/work/oyster_bay.spec.npz
cd walkthrough/oyster_bay/us
python step1_extract.py && python step2_pairs.py && python step3_quiet.py && python step4_score.py && python step5_holdout.py
```

Or run everything for one recording, ending with the reports below (v3.1: the picker, then steps 1-5, with steps
2-4 once per search):

```bash
WALK_DATA=/path/with/space ./run.sh NAME path/to/audio YYYY-MM-DD [answer_key.json]
```

When the recording's start time is known (a trusted clock), pass it and a tolerance in seconds:

```bash
START_UTC=2024-01-01T12:00:00.0 CLOCK_TOL=3 WALK_DATA=/path/with/space ./run.sh NAME path/to/audio YYYY-MM-DD
```

The picker writes it to `recordings/NAME/config.json` as `clock`. A recording whose config already exists keeps
its settings, so delete `recordings/NAME/` (or use a new NAME) to change the clock. Extra searches, when there are
5 or more fly-overs, appear as `recordings/NAME/S2/`, `S3/`, ... and `$WALK_DATA/us/NAME/S2/`, ...; their logs are
`$WALK_DATA/NAME.S2.pairs.log` and so on. Delete a step's output in `$WALK_DATA/us/NAME/` (or a search's folder) to
run it again.

**Timing (v3.3 PR-E1).** `run.sh` appends every step's seconds to `$WALK_DATA/NAME.timing.tsv` (run id, step,
seconds, status `ok`, `failed` or `stopped`), beside the logs and outside `$WALK_DATA/us/NAME/`, so `dev/golden.py`
never hashes it, and prints this run's table at exit: the steps, their total, the total without the ADS-B download,
and run.sh's wall clock. Step 1 adds its own split (`extract.download`, `extract.extract`, status `part`, left out of
the totals): the download is network-bound and done once per date, so it is outside mode A's time budget (PLAN_v3.3
§3); the extract is inside. A step skipped because its output exists has no row.

### v3.2.1: what is known about the start (`INPUTS=inputs.json`, PLAN_v3.2 §1, PLAN_v3.2-exact)

All of v3.2 on one page (modes, every setting with its source, open judgement calls, the real-data checks owed): [V3.2.md](V3.2.md).
v3.2.1 ([PLAN_v3.2-exact.md](PLAN_v3.2-exact.md), the user's decisions of 2026-11-30 and 2026-12-01) has **no decoy
runs and no wrong-time self-test**, sends **exact times to mode C** (K only as the fallback when the picker stops) and
runs mode A alongside **only when asked** (`WITH_A=1`).

**v3.3 PR-A (2026-12-12): mode K is parked** ([PARKED_MODE_K.md](../../walkthrough/oyster_bay/us/PARKED_MODE_K.md)). It never runs: when the picker
keeps fewer than two fly-overs and a start up to an hour is given, `run.sh` prints `mode K is parked
(PARKED_MODE_K.md): not located, the picker kept N fly-over(s)`, writes that verdict to the C run's `result_k.json`
and exits 0. `modes.py plan` no longer prints a `FALLBACK K` line. Mode A, and mode C when the picker keeps two or
more fly-overs, are unchanged. The mode K text below is kept as the record of what K did.

v3.2 adds modes that use a given start time. They are reached only through an `inputs.json`, which is never written
into `config.json`; without one, `run.sh` runs mode A (v3.1.1) exactly as before.

```json
{"start_utc": "2024-01-01T12:00:00Z", "tol_s": 60,
 "alternatives": [{"offset_s": 3600, "why": "DST"}, {"offset_s": -2400, "why": "stamp is the end", "tol_s": 120}],
 "region": null, "source": "file time stamp, floored to the minute"}
```

`start_utc` (ISO UTC or epoch seconds) and `tol_s` are required; `alternatives` (other starts the true one may be:
given + `offset_s`, with their own optional `tol_s`), `region` (`[lat_min, lon_min, lat_max, lon_max]`) and `source`
are optional; any other key is refused. Each start's tolerance picks its mode: up to 3600 s (inclusive), exact times
too, **C**: v3.1's pair search with the clock filter over the union of the windows and the clock passed into step 4's
scorer (tolerance + 4 s); at tau = 3 s the filter keeps about 1/1,900 of the wrong pairs, and each answer is two
fly-overs' lines crossing. Beyond 3600 s mode A covers that start ("A needed"), and the alternatives with their own
smaller `tol_s` still run as C. **K** (a known time, below) runs only as the fallback: when the picker stops with
"the search needs two" there are no pairs for C, and K searches the starts with a tolerance up to 15 s (inclusive)
from single fly-overs. `python modes.py plan inputs.json` prints `A needed` or `A optional`, then `RUN C <tag> <n>` and
`FALLBACK K <tag> <n>`. `python modes.py hours [--stamp-minus-length 2400] [--pst]` writes the usual alternatives: ±1 h
(DST), +4..+7 h (CONUS daylight time written as UTC), +8 h (PST), and the stamp minus the length.

```bash
INPUTS=/path/inputs.json WALK_DATA=/path/with/space ./run.sh NAME path/to/audio YYYY-MM-DD
WITH_A=1 INPUTS=/path/inputs.json WALK_DATA=/path/with/space ./run.sh NAME path/to/audio YYYY-MM-DD   # A too
```

Mode A's picker and step 1 always run (they are shared); its steps 2-5 and reports run only with `WITH_A=1` (also
`true`, `yes`; `0`, `false`, `no` or empty: not; anything else is refused) or when a start's tolerance exceeds an hour.
Without `INPUTS`, `run.sh` is unchanged and never reads `WITH_A`. The K/C run reuses mode A's picker output and step 1
and writes `$WALK_DATA/us/NAME/<mode>-<hash>/` (with its own `VERSION`, v3.2.1, and the inputs it was made from) and
`$WALK_DATA/NAME.<mode>-<hash>.<step>.log`, never mode A's files. The hash names the inputs, salted by
`$WALK_DATA/.kc_salt` (128 random bits, made on first use; never share or commit it). A start off the recording's
UTC date (another day, an epoch in ms) is refused; an alternative whose window falls off that day (e.g. +4..+8 h
past midnight) is not searched, with a note. Mode C's step 5 keeps v3.1.1's hold-out set and verdict rule, reported
**unchecked** (`holdout.json`: `"verdict_checked": false`); each C finalist line names the window it used. The K/C
verdict is `kt_verdict.py`'s (below). A `config.json` with a v3.1 `clock` cannot be combined with `INPUTS`.

> **PARKED (v3.3 PR-A, 2026-12-12): see [PARKED_MODE_K.md](../../walkthrough/oyster_bay/us/PARKED_MODE_K.md); nothing in this mode K paragraph runs.**
> When the picker keeps fewer than two fly-overs and a start up to an hour is given, `run.sh` now writes "not located"
> (mode K is parked) and exits 0. K's scripts are in `parked/mode_k/`.

**Mode K, the fallback (PR-5b: seeds and scoring).** A known start removes the clock, so one fly-over is a search on
its own and the picker's "needs two" stop does not apply: when the picker stops ("the search needs two"; any other
picker failure still ends `run.sh`), mode A ends there, C is skipped (it needs two fly-overs) and K runs over the
starts with a tolerance up to 15 s (`modes.py kbase` writes K's own base config; step 1 runs). Without such a start a
stopped picker ends `run.sh` with exit 1, as in v3.1.1. A K folder made from a stopped pick is refused once
`config.json` exists, and the other way round. Every usable fit seeds a search: the picker's kept fits,
and every other traced, falling detection in `work/NAME.candidates.json` (not a part a merged box replaced), each with
n_eff >= 8, not a junk fit (v >= 0.5 c, d at afg's fit bound, < 25 points) and not the same pass as one already
taken, whatever its residual (`kt_fits.py`; a stale candidates.json, older than `boxes.json`, is refused).
`kt_seed.py` lays, beside every propeller/unknown plane airborne at the heard time with a speed and height the fit
allows, two patches left and right of its track (across: the fit's slant window at the plane's own speed and height;
along: each across row centred where a microphone at that slant is abeam the plane, +-v (tau + t_tol), t_tol afg's
max(3 sigma_t, 4 s)), in step 2's style; inputs.json's region only flags spots and finalists (`in_region`).
`kt_score.py` scores each seed's patches with afg's scorer, one event and the given clock, coarse then fine (batches
of 100 planes by coarse rank, per seed and window, until a batch gives no finalist), then afg's trace check; every
trace-consistent hypothesis is a finalist, written to `$WALK_DATA/us/NAME/K-<hash>/ranked_k.json` (with
`seeds_k.json`, `patches_k.npz`). Detections heard within 30 s of each other form one hold-out group
(`kt_fits.group_holdouts`; each finalist names its seed's group). One curve is reproduced by many wrong planes, so
K's finalists are proposals, not a location, until the rest of the recording confirms one.

> **PARKED (v3.3 PR-A, 2026-12-12): see [PARKED_MODE_K.md](../../walkthrough/oyster_bay/us/PARKED_MODE_K.md); nothing in this mode K paragraph runs.**
> When the picker keeps fewer than two fly-overs and a start up to an hour is given, `run.sh` now writes "not located"
> (mode K is parked) and exits 0. K's scripts are in `parked/mode_k/`.

**The picker in K only (PR-5d).** Mode A keeps v3.1's picker. Before seeding, `kt_measure.py` measures the picker's
boxes again for K (the same MAX_TRY falling boxes and tags, into `K-<hash>/measure/`, never the picker's files):
`afg trace --steady 20 --plain-corridor` (afg's second, model-guided pass on the plain spectrogram, which keeps the
flat approach and departure the steady view removes), afg fit, and, in place of `MERGE_GAP`, a physical merge of
consecutive pieces in time order: the later one starts below the earlier one's end within afg detect's rise
tolerance max(3 Hz, 3 %), the jump is at most 10 Hz/s x gap + 2 Hz, the gap lies where the joint curve's
|u| = |v (t - t_cpa) / d| <= 1 (where window smear cuts a pass) or is a gate's hole (its ungated frames add up to no
more than one analysis window), the joint curve lies inside each piece's own afg search windows (v, k = v^2/d and
t_cpa from search_constraints of the piece's own fit: one pass, not two planes; 5d review), and the chain falls by at
most 2v/(c+v) at the top of afg's speed window. Every later piece is tried, and the passing one with the smallest gap
joins. A chain replaces its pieces when its fit is admitted. `kt_seed.py` then reads that list (`measure_k.json`)
instead of candidates.json (rows standing for a picker's kept fit keep its name; when K refuses such a row's fit, the
picker's own kept fit stands in). A fit seeds a search unless afg's whole speed
window for it is faster than 150 m/s or its whole distance window nearer than 150 m (the picker's cuts, on
search_constraints' floored windows); such a fit is still a hold-out. No residual or "implausible" cut, no new sigma
inflation.

**Evidence and the K/C verdict (PR-5c, PLAN_v3.2 §1.2 steps 4-6, §1.4; v3.2.1).** `kt_evidence.py` (K and C) tests
each finalist on every hold-out group but its own search's: step 5's matcher and curve check, and a luck null that
moves the whole group to 52 wrong times (a 30 s grid over 120-900 s either way); q per group is the larger of the
pooled and the finalist's own rate. Mode C's hold-outs are every fit K would admit (the extra detections enter here
only). The heard test (`quiet_heard.py`) runs at every finalist with the finalist's clock (K: the given start, slip
+-tau): a pass it can judge is one more hold-out, priced by its rank among its own wrong-time blocks, and grouped with
a detection within 30 s; an unheard plane only turns "located" into "ambiguous". Finalists within 2 km and 10 s are
one answer. In K an answer is scored per seed group and takes the best one, priced for every seed group it had (two
fly-overs at a known time are worth one hold-out, not two); in C it takes the union over searches (v3.1's rule). A
group confirmed by any member is priced by any member being lucky. p_luck is an exact dynamic program; E[others]
sums over every other answer with something to test, confirming or not (step 5's rule). At the best answers an offset
scan scores everything again with the start moved (below). `kt_verdict.py` then decides, on every
`run.sh` run (it is cheap, and mode A's result may have appeared since), with mode A's `holdout.json` when there is one
(written to `<mode>-<hash>/result_k.json`, printed as `VERDICT (K): ...` or `VERDICT (C): ...`). There are no decoys:
"located" in K/C is mode A's bar (one best answer, E[others] < 0.5, no unheard airframe at it) plus the offset scan.

| K/C result | Mode A | Reported |
| --- | --- | --- |
| nothing confirms at the given time | anything | A's verdict if A ran, else "not located (nothing to test at the given time)"; K/C's noted |
| the offset scan flags the given start at a located best answer, or at every answer scanned | anything | A's verdict if A ran, else "not located"; "the given time is not supported; best offset X" |
| located | ran, located elsewhere (> 5 km, or starts > tau + 4 s apart) | "conflict: given time suspect", nothing located |
| located | did not run, not located, ambiguous, or the same answer | "located (given time)", A noted if it ran |
| not located or ambiguous | anything | A's verdict if A ran, else K/C's |

**The offset scan (v3.2.1, fair).** At each of the 3 best answers (`KC_SCAN_TOP`, the best first) every hold-out
and heard pass is scored again with the start moved, with no time gate. The given start's window (every offset
within +-(tau + 4 s), what the search used) is ranked by its best evidence against windows of the same width at other
starts, tiled out to +-900 s (the luck null's own wrong-time range; further for a wide tau, so there are at least 10):
p = (1 + other windows at least as good) / (others + 1), flagged when p > 0.5 (the given start does no better than a
typical other start; a choice). The step is 3 s, or (tau + 4 s) / 6 for a wide tau. The day's plane positions are
built once for all three scans. It counts against the given time when it is flagged at the best answer and that
answer would be "located", or when it is flagged at every answer scanned; a flag at the best answer alone is noted.
Why: on Oyster Bay (start given +-15 s) the old test, the best single offset in +-75 s against the best inside
+-19 s, flagged the true start at the true site (112 outside offsets against 39 inside give the outside about 3x the
chances to win by luck), and at every other answer too.

X is the scan's best offset. Logged only: the audio margin, the scan's margin, graded hold-out p-values and a
pitch-step ordering. A region (inputs.json) picks the best answer inside it; the best one outside is reported. What
the decoys and the wrong-time self-test checked is lost (PLAN_v3.2-exact §4): nothing tests a given time against
other times but the luck model, the offset scan (+-900 s) and mode A when it runs; a whole-hour or
end-as-start mistake is no longer named (with a wrong hour the clock filter keeps only pairs that fit the wrong time,
so the expected outcome is "not located", but a wrong "located" is possible). Feed correct start times.

**The pass test (stage 5f, `KC_PASS_TEST=pass`, `pass_test.py`; K and C only).** The heard test and v4's traffic
check (step 6 on `origin/timestampaudioclipeval`) combined into one measurement, behind a switch: `KC_PASS_TEST=heard`
(the default) is the heard test above, unchanged; `pass` replaces it with the pass test; `off` uses neither (and no
unheard downgrade). Mode A never reads it, and a frozen run (`FROZEN=1`) refuses it. At each finalist every pass of
every non-jet airframe within 10 km heard inside the recording is laid on step 6's map (steady view, log pitch rows,
0.8 s columns, clipped to the recording's own 99th percentile) as its Doppler curve, at every placement of the
recording; its brightness S is the best rest pitch's mean (fundamental and 2nd harmonic, a pitch step when ADS-B shows
a power change). Every pass of the finalist's own search planes is left out (step 6's rule), the finalist's own
fly-overs' stretches are masked at every placement alike, S' is the largest S
within the finalist's clock slack, and q_rank is the share of placements at least as bright as the predicted one: under
a wrong spot or clock the predicted placement is just one more placement, so q_rank is a p-value. A pass is **found**
at q_rank ≤ 1/53 and is then a hold-out with its exact luck rate (the share of placements that would pass); passes
whose curves can share a ridge (within the shorter curve's half-length plus the clock slack) are one test, and one
joins a detection that near. Within 3 km and not found, it is **unheard** when a test tone at the level of the
faintest fly-over the picker kept would have been found, else **masked**; unheard only turns "located" into
"ambiguous", checked at the answer's representative (the heard test checks any member). The offset scan reads the same rule at every offset. Its luck can be
checked on a real recording without the key: `dev/selftest_pass.py` (random wrong spots and clocks, the share of
q_rank ≤ x against x + 3σ). The settings and the open calls are in [V3.2.md](V3.2.md) (§1.6, §2.1, §3 f1-f9).

```bash
KC_PASS_TEST=pass INPUTS=/path/inputs.json WALK_DATA=/path/with/space ./run.sh NAME path/to/audio YYYY-MM-DD
RECORDING=recordings/NAME WALK_DATA=/path/with/space python dev/selftest_pass.py [--n 50] [--near LAT,LON]
```

Switching `KC_PASS_TEST` on a finished (or partly finished) K/C folder is refused. `run.sh` skips a finished
`kt_evidence.py`, so the folder would keep its old evidence and the verdict and reports made from it; before the K/C
run's first step it reads the folder's `evidence_k.json` and `result_k.json` (each records `"pass_test"`; an evidence
file without it was made with `heard`, a `result_k.json` without it with the evidence's mode) and, when either was
made with another mode than this run's, stops with exit 1 (`modes.py passtest`). The message names the current mode,
the recorded one(s) and the files to delete: the evidence file, `result_k.json` and `report/`. A C folder's `S<k>/`
hold no evidence and are not read. `kt_verdict.py` also refuses evidence made with another mode.

`run.sh` calls `${PYTHON:-python3}`, and `REC_ROOT=/folder` makes it (and the picker) use `/folder/NAME/` instead of
`recordings/NAME/`. A committed recording needs its spectrograms and detection boxes in `work/` before it can run
on a fresh clone: `python dev/prepare.py TS02` (or `--config recordings/NAME/config.json --audio FILE`) rebuilds them
with the picker's own afg commands and checks the boxes against the config's detection list. It reuses a spectrogram
already in `work/` and prints each one's content hash; `--rebuild` makes them again.

### A second quiet check: `QUIET_MODE=heard`

Step 3 has a second mode, off by default and still experimental (it helps on Oyster Bay and does not yet
help on a busy 40-minute test clip; see the limits in QUIET.md). Instead of trusting detection boxes to say when the recording was
quiet, it takes the whole recording as quiet time and asks each aircraft inside the radius whether its own
Doppler curve is in the spectrogram. Heard aircraft are excused, aircraft that could not be judged do not
count, and only one that should show and does not rejects the spot. [QUIET.md](../../walkthrough/oyster_bay/us/QUIET.md) has the assumptions,
what was measured about pick-up distance, every setting, the audit tool (`quiet_audit.py`) and the results.
v3.2 PR-1b fixed its test tone (now drawn into the map and put through the same test), made it test every pass
of an aircraft (afg's minima code, track ends included), left out "unknown" aircraft faster than 186 m/s, and
records every `QUIET_*`/`HEARD_*` override; QUIET.md's measurements predate those changes. With `FROZEN=1` (a blind
run) `run.sh` refuses to start while any such override is set, and `blind_check.sh` fails while any is set.

```bash
QUIET_MODE=heard python step3_quiet.py          # or export QUIET_MODE=heard before ./run.sh, with a new NAME
                                                # (a NAME that already has step outputs keeps them)
python -m pytest tests -q                       # its tests: synthetic data, no flight archive needed
```

## See what a run did

Every run ends with two reports in `$WALK_DATA/us/NAME/report/`, built from that run's own outputs:

- `slides/index.html`, the deck (`slides.py`). It starts with every aircraft over the US that day on a map and
  narrows down step by step: the fly-overs found in the spectrogram, every flight pair that fits them, the quiet
  check, the audio score, the finalists, the hold-out check and the verdict. It ends on a regional map, a street
  map and a satellite close-up of the answer. Each slide shows its equations, the numbers from this run, what it
  read and wrote, and (click **code**) the functions that did it. `run.kml` opens the answer, the finalists and
  both planes' 3-D paths in Google Earth. `--pdf` also prints the deck to `slides.pdf`.
- `trace/index.html`, the trace (`trace_report.py`): every step with all its equations, code and numbers.

Three diagnostics files (v3.2 PR-2) say what a run tried and why; no result reads them, and `dev/golden.py` hashes
them apart (`*_diag.json`), so they never count as a changed output. Their counting is in `diagnostics.py`, and
every call that builds or writes one goes through `diagnostics.guarded`: an error there prints one
`(diagnostics skipped: ...)` line on stderr and the step finishes as v3.1 would.

- `work/NAME.candidates.json` (the picker, next to `boxes.json`): every box tried, single or merged, with its fit
  (sigmas included), drop reasons, the share of its frames afg gated, the traced and fitted pitch slopes over the
  first and last 10 s of its trace, and whether it was kept (as E1, H2, ...), dropped, replaced (with the merged
  box that replaced it) or failed. It is also written when the picker stops with fewer than two fly-overs.
- `$WALK_DATA/us/NAME/pairs_diag.json` (step 2): flight pairs with a valid crossing outside what step 4 scores
  around the one kept (its +-1.6 km square grid, `NODE_HALF` x `NODE_STEP`; for a strip, its band), and how many
  of those lie 2 min or more apart in time (another meeting of the same planes rather than one meeting's spread).
  The crossings are binned into ~200 m cells as they come, so the file costs little memory.
- `$WALK_DATA/us/NAME/holdout_diag.json` (step 5): every curve check of a timed plane, with which criterion opened
  the power gate (climb-rate change, speed ratio, both, closed) and whether it would still confirm without the
  speed criterion; every luck trial's best rms, with and without it (so the luck q without it is there too); and
  per finalist and ADS-B piece, the local range minima inside the `n_hour` window (v3.1's pass 1 matched only each
  piece's closest sample; v3.1.1 tests every one). Planes are cache rows and times recording seconds.

**A K/C run's reports (v3.2 PR-5e).** With `INPUTS`, each K/C run ends, after its verdict, with its own two reports in
`$WALK_DATA/us/NAME/<mode>-<hash>/report/{trace,slides}/` (`trace_report.py` / `slides.py --kc
$WALK_DATA/us/NAME/<mode>-<hash>`); mode A's reports above are built as before, by the same call. A K/C report is mode
A's, unchanged, followed by the K/C section, read only from the K/C folder's files: what was given (mode, tau, the
windows and alternatives as offsets, the region as "given"), K's own measurement (`measure/measure_k.json`: every row
measured, merged or replaced, each join with its gap, rise, jump, |u| and fall against their limits), the seeds and
patches (`seeds_k.json`), the scoring (`ranked_k.json`), or for C its pair search (`holdout.json`, v3.1.1's rule,
labelled unchecked), the evidence (`evidence_k.json`: hold-out groups, pooled q, the best answer's items with q =
max(q_pool, q_own), p_luck, E[others], heard passes), the offset scan, and the verdict with mode A when it ran (the
v3.2.1 table, its row marked). A "by hand" slide redoes the best answer's q, evidence and p_luck from the saved files,
summed over every subset of its items (with one confirmed item, p_luck = q; with several seed groups on one site, the
union bound), next to the saved value (`by_hand.kc_luck`; past 16 items the subsets are not hand work and only the
saved value is shown: a choice). The given start is never printed: it is "given",
and every other start is an offset from it; the user's own words in `inputs.json` (its `source`, an alternative's `why`)
are shown with every digit as `#`, since they may hold the time (a choice). A file the run did not get to (it stopped
partway) is shown as not written; when mode A stopped at the picker or wrote no `holdout.json` (v3.2.1: by default
mode A's steps 2-5 do not run with `INPUTS`) the K/C report is mode A's verdict ("not run") and the K/C section alone,
so it does not walk from every flight in the US down to the spot; `WITH_A=1` adds mode A's deck in front. They run without `INPUTS` (they read mode A's files), except when mode A stopped
at the picker. Without `--kc` both scripts are v3.1.1's, byte for byte (`tests/test_reports_kc.py` builds both reports
from a synthetic run with the code before `--kc`, from git, and with this code, and compares them).

The "by hand" slides (`by_hand.py`) put this run's numbers into each step's equations, so every result can be
redone with a calculator; they reproduce the pipeline's own values (the predicted-curve average matches the
scorer's score, the luck sum matches step 5). Both reports open by double-clicking `index.html`; keep its folder
together (`fig/`, `mathjax.js`). The equations render offline from the bundled `mathjax.js`; without a network
only the fonts and map tiles fall back (the maps are already drawn into the figures).

The maps use Esri basemap tiles, credited on each map, and are cached in `$WALK_DATA/tiles/`. An answer key with
`"private": true` is never drawn on a map. Keep the decks out of the repository: a correct answer for a
volunteer's recording is their location.

Each recording has a folder under `recordings/` with `config.json` (UTC date, length, the two search
fly-overs, hold-out times) and, for grading only, `answer_key.json`; pick one with `RECORDING=recordings/<name>`
(default `oyster_bay`). In `recordings/oyster_bay/` the fly-overs were traced by hand (`afg_cli.py trace --steady 20`
on the default spectrogram, then `fit`); `results/holdout.json` there holds the final top 15.

`pick_events.py` measures the fly-overs of a new recording by a fixed rule instead (detect, trace, fit, keep
plausible passes). It is being tuned on Oyster Bay (`recordings/oyster_bay_auto/`) before a blind test: so far it
finds E1 and E2 but keeps boat-like sounds as hold-outs and misses the faint plane at 1,409 s.
