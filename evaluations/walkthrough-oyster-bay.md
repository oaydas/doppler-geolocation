# Evaluation: Oyster Bay walkthrough (`walkthrough/oyster_bay/`)

Branch `origin/claude/sleepy-noether-kb0kzg` (commit `c485107`), exported with `git archive` to
`~/flyover-data/work/walkthrough/tree` (the user's working tree was not touched).
All evaluation work, logs and outputs: `~/flyover-data/work/walkthrough/`.
Evaluated 2026-11-27/28 on the real clip (`oyster_bay_48k_mono.wav`, 3600.18 s) and the real adsb.lol archive
`v2026.09.08-planes-readsb-prod-0`.

**Bottom line.** The published pipeline reproduces almost exactly (rank 248 vs 249 claimed; 910 → 577 / 37 / 16 vs
909 → 578 / 36 / 16; true spot 1.08 km, start 20:17:31). Its "ambiguous" verdict comes from the stand-in curves.
When the stand-ins are replaced by ridge points traced from the real WAV with the repo's own `afg trace`/`afg fit`,
the true pair ranks **1st of 1,640** (0.61 Hz against 0.95 Hz for the runner-up). Under a candidate cut fixed
before scoring, it is the **only survivor** of steps 3–4: **112 m** from the answer, start time −0.3 s. The full real-audio pipeline
(step 2 driven by the afg fits too) gives the same result: rank 1 of 1,807, a single survivor 123 m from the answer, −0.1 s.
One caveat matters: this needed one anchored re-trace of fly-over 2. With the unanchored trace, the true pair is
2nd by 0.01 Hz and the pre-registered cut keeps nothing ("not located", which is not a wrong answer).

---

## 1. What it is and how each step works

A four-script, US-wide, "flight-first" search for the recording site. The only input is the date. It imports
`flyover-locate` (`flyloc`: ADS-B download, extraction, `Track` physics, geo helpers) and
`audio-flyover-geolocation` (`afg.physics.doppler_linear`) from the same repo (`common.py` puts both on `sys.path`).
The audio side is a **stand-in**: `inputs/oyster_bay_ev1.json`, `ev2.json`, `ev_faint.json` and `detected.json` are
dopplertrack's straight-line Doppler fits (`t_cpa`, `f0`, `v`, `d`, window) copied from mjshiggins/dopplertrack.
`common.measured_curve()` samples the straight-line curve every 0.5 s and uses that as the "measured" ridge.

| Step | File | What it does |
|---|---|---|
| 1 | `step1_extract.py` | `flyloc.adsb.extract(DATE, CONUS)` streams both tar parts and keeps every airborne point in lat 24–50, lon −125 to −66. Output: an `.npz` cache (1.43 GB on disk, 479.5 M floats in `pts`). |
| 2 | `step2_pairs.py` | Resamples every prop/unknown flight piece to 4 s (gaps > 45 s split a piece). It keeps samples whose ground speed is within ±25 % of each event's fitted `v` and whose height fits `k = v²/d` (±20 %). A KD-tree in (ECEF, heard-time) space pairs an ev1 sample with an ev2 sample heard `gap` (= t_cpa2 − t_cpa1 = 918 s ± 12 s) later. The microphone is placed where the two perpendicular-to-heading lines cross (crossing angle ≥ 15°, both within 9.5 km). Pairs are then filtered on k (±20 %) and gap, and the best moment per flight pair is kept. Output: `pairs.npz`. |
| 3 | `step3_fit.py` (+ `terrain.py`) | For each pair it builds exact 1 s `flyloc` tracks and runs `scipy.least_squares` over (east, north, ±40 m height, record start T0 ± 30 s, ev2 slip ± 15 s), with 5 starts. The predicted Doppler ratio uses the emission-time radial velocity along the real ADS-B path. f0 is solved in closed form per event. The microphone is pinned to AWS Terrarium terrain tiles (zoom 9, ~250 m, `s3.amazonaws.com/elevation-tiles-prod`; not Copernicus) with a constant geoid of −30 m. Score = RMS Hz over both curves. Output: `ranked.json`. |
| 4 | `step4_checks.py` | Candidate cut: RMS ≤ "stand-in yardstick", the RMS disagreement between dopplertrack's two fits of ev2 (10.76 Hz). **Quiet check**: no other non-jet within 3 km slant heard outside dopplertrack's busy windows (±25 s). **Hold-out check**: some non-jet with 15–120 m/s ground speed within 10 km, heard within ±15 s of the faint event's t_cpa (timing only, after the README's admitted post-hoc change). It also reports a per-spot chance rate. Output: `checked.json`. |

Answer-key use: `TRUTH` and the hard-coded ICAOs `a1dfeb`/`ace391` appear only in step 4's final printout.

## 2. What I ran

Environment: Windows 11, Git Bash, Python 3.13.5 (anaconda), 16 GB RAM, shared with three other evaluation agents
(free RAM was often under 1–2 GB). `FLYLOC_DATA=~/flyover-data`.

Wrappers (in `work/walkthrough/runs/`, no project file was edited):
- `runstep.py WORKDIR STEP [HOOK]` runs a step unchanged via `runpy`. It redirects `common.WORK` to a per-variant
  folder and optionally execs a hook that monkeypatches `common.event` / `common.measured_curve`.
- `step1_guarded.py` has the same body as `step1_extract.py`, inside `if __name__ == "__main__"` with `workers=4` (see Blockers).
- `step4_driver.py` imports `step4_checks`, resamples once, and calls `main()` under different candidate cuts by
  replacing `standin_error`.
- `variant_hook.py`: real-audio curves (see below). `grade.py`: answer-key grading (rank, metres, start-time error).

| Run | Command | Wall time |
|---|---|---|
| Step 1 | `python runs/step1_guarded.py` | 2,272 s (README: 4 min) |
| Step 2 | `python -u runs/runstep.py published step2_pairs.py` | 435 s (347 s of it resampling; README: 37 s) |
| Step 3 | `python -u runs/runstep.py <abs>/published step3_fit.py` | 4,300 s (README: 4.5 min) |
| Step 4 | `python -u runs/runstep.py <abs>/published step4_checks.py` | 683 s (README: 1 min) |
| afg spectrogram | `afg_cli.py spectrogram oyster_bay_48k_mono.wav --out ob --fs 4000 --win 1.0 --hop 0.2 --fmin 20 --fmax 1000` | 330 s |
| afg trace ×3 | `afg_cli.py trace ob.spec.npz --t0 … --t1 … --fmin … --fmax … --harmonics 3` | 253 s |
| afg fit ×3 | `afg_cli.py fit <ev>.trace.csv --c 343.2` | ~1–3 min each |
| ev2 re-trace | `afg_cli.py trace … --t0 3025 --t1 3125 --anchors 3030:177,3045:171,…,3125:103` | ~1.5 min |
| Variant A step 3 | `RA_MODE=A python runs/runstep.py …/realaudio/A step3_fit.py runs/variant_hook.py` | 4,168 s |
| Variant A step 4 | `python runs/step4_driver.py …/realaudio/A A primary,top909` | 159 s + 181 s + 211 s |
| Variant B step 2 | `RA_MODE=B python runs/runstep.py …/realaudio/B step2_pairs.py runs/variant_hook.py` | 522 s |
| Variant B step 3 | same with `step3_fit.py` | 30,682 s (machine slept overnight; ~1 h of compute) |
| Variant B step 4 | `python runs/step4_driver.py …/realaudio/B B primary,top909` | ~5 min |
| Sensitivity (A, unanchored ev2) | `RA_DIR=…/realaudio_v1 RA_MODE=A … step3_fit.py` | 29,681 s (slept; ~1 h of compute) |

Step-3 speed here was about 2.6 s per pair, single-threaded, on a contended machine.

### Real-audio protocol (fixed before scoring; `realaudio/PREREGISTRATION.md`, timestamp 2026-11-28 02:18:46 UTC)
- **Curves.** afg spectrogram of the WAV, then `afg trace` in the box given by dopplertrack's own windows
  (t_start–t_end; f_post−10 to f_pre+10 Hz), then `afg fit`. One re-trace was allowed per event if its PNG showed it following an
  obviously wrong line, judged on the spectrogram alone. Step 3's curve = the traced ridge points, decimated to ≥ 0.4 s
  (in place of `measured_curve`).
- **Variant A.** Published step-2 pairs (stand-in v/d/k/gap); only step 3 scoring uses real ridge points.
- **Variant B.** Step 2 is driven by the afg fits too (ev1: t_cpa 2156.0 s, 141.3 m/s, 6,513 m; ev2: 3076.6 s, 105.3 m/s,
  3,064 m; gap 920.6 s).
- **Step 4 rules, unchanged** except that the hold-out time is the afg fit of the faint event (1410.2 s; stand-in
  1408.8 s). The cut is new because the 10.8 Hz stand-in yardstick means nothing for real ridge points.
  - PRIMARY: RMS ≤ 2 × the quadratic mean of the afg straight-line-fit RMS of ev1 and ev2 (= 1.53 Hz).
  - SECONDARY: the best 909 candidates, so counts are comparable with the README.
- **Logged deviation.** ev2's first trace (`v1_ev2.trace.png`) followed a flat ~110 Hz line after a dropout at 3097 s.
  It was re-traced once with anchors read by eye off that PNG, before any ADS-B scoring of real-audio curves.
  The fit changed from 88.7 m/s / 1,944 m to 105.3 m/s / 3,064 m. The original trace was kept as a sensitivity run.

## 3. Results

### Reproduction of the published (stand-in) numbers

| Quantity | README claim | Reproduced |
|---|---|---|
| Aircraft in world archive / over US | 79,049 / 46,314 | **79,049 / 46,314** |
| Non-jet pieces → fast enough (ev1 / ev2) → flight pairs | 112,373 → 9,060 / 8,638 → 1,795 | **112,373 → 9,060 / 8,638 → 1,795** |
| Pairs fitted in step 3 | 1,640 | **1,640** |
| True pair rank (N22NY PC-12 + N93CQ B350) | 249th of 1,640 | **248th of 1,640** |
| True pair RMS / best wrong RMS | 2.9 Hz / 0.6 Hz | **2.95 Hz** (ev1 1.59, ev2 3.86) / **0.65 Hz** (N690SC + 17-01609, VA, 699 km away) |
| Stand-in yardstick → candidates in | 10.8 Hz → 909 | **10.76 Hz → 910** |
| Quiet / hold-out / both | 578 / 36 / 16 | **577 / 37 / 16** |
| True spot among survivors | yes, 1.1 km, start 20:17:31 | **yes, 1,078 m, start 20:17:31 (+1.0 s)**; 7th of 16 by fit |
| Other survivors | "California to Ontario" | nearest wrong survivor 80.6 km away, others 151–4,052 km |
| Held-out plane at true spot | N7681Y PA-30, 8.2 km | N7681Y PA-30, 7,744 m from the fitted spot, heard at 1407.6 s |

The ±1 differences (248/249, 910/909, 577/578, 37/36) look like borderline ties under slightly different numerics.
Expected chance hold-out passes among the 577 quiet-passers (sum of the per-spot chance rates): 9.0, against 16
observed. That is consistent with the README's "luck" explanation.

### Real-audio variants (curves traced from the WAV by afg)

Curve fits (afg straight line), compared with the stand-in:

| Event | Stand-in (dopplertrack) v / d / t_cpa | afg on the WAV v / d / t_cpa, RMS |
|---|---|---|
| ev1 | 139.9 m/s / 6,433 m / 2156.0 s | 141.3 / 6,513 / 2156.0 s, 0.19 Hz (550 pts) |
| ev2 | 141.2 m/s / 5,920 m / 3073.9 s | 105.3 / 3,064 / 3076.6 s, 1.06 Hz (454 pts, anchored re-trace) |
| ev2 (first, unanchored trace) | | 88.7 / 1,944 / 3071.5 s, 1.22 Hz |
| ev_faint | 40.9 m/s / 747 m / 1408.8 s | 32.2 / 160 / 1410.2 s, 0.96 Hz (distance and speed not trustworthy, as the README says) |

Step 3 ranking and step 4 survivors:

| Run | Candidates | True pair rank / RMS | Runner-up | Step 4 PRIMARY cut (in → quiet → hold-out → both) | Step 4 top-909 cut |
|---|---|---|---|---|---|
| Published (stand-in) | 1,640 | 248 / 2.95 Hz | 0.65 Hz | n/a (stand-in cut: 910 → 577 → 37 → **16**) | n/a |
| **A**: stand-in step 2, real ridge points in step 3 | 1,640 | **1 / 0.61 Hz** (ev1 0.45, ev2 0.77) | 0.95 Hz (CO, 2,655 km) | 23 → 17 → 1 → **1** (true spot) | 909 → 584 → 36 → 16; true spot 1st by fit |
| **B**: afg fits drive step 2, real ridge points in step 3 | 1,960 pairs → 1,807 fitted | **1 / 0.64 Hz** (ev1 0.52, ev2 0.76) | 0.94 Hz (same CO pair) | 31 → 22 → 1 → **1** (true spot) | 909 → 505 → 46 → 18; true spot 1st by fit |
| Sensitivity: A with the unanchored ev2 trace | 1,640 | 2 / 1.77 Hz (ev2 2.56) | 1.76 Hz (Montreal-area DH8s, 500 km) | cut = 1.75 Hz → **0 candidates → "not located"** | not run |

Expected chance hold-out passes among quiet-passers under PRIMARY: 0.2 (A), 0.3 (B).

### Error against the answer key (lat 40.876466, lon −73.524951, start 20:17:30 UTC)

| Run | Final answer | Position error | Start-time error |
|---|---|---|---|
| Published (stand-in) | 16 survivors, ambiguous (true one among them) | 1,078 m for the true candidate; no single answer | +1.0 s |
| Variant A (real audio, PRIMARY) | single survivor: 40.8755, −73.5254 | **112 m** | **−0.3 s** (20:17:29) |
| Variant B (real audio end-to-end, PRIMARY) | single survivor: 40.8760, −73.5263 | **123 m** | **−0.1 s** |

### Verdict
- **Reproduction:** confirmed. Every published number reproduces, to within ±1 on the counts.
- **The README's diagnosis is right.** The stand-in curve for fly-over 2 is the weak link: dopplertrack's 141 m/s at 5.9 km
  against afg's 105 m/s at 3.1 km from the same audio; the README gives the King Air as 104 m/s at 3.6 km. Scoring against the traced
  audio moves the true pair from 248th to 1st with a 0.3 Hz margin. With a cut fixed in advance, the pipeline goes from "ambiguous, 16 survivors"
  to a single correct answer about 110–120 m from truth.
- **Robustness is limited.** The win depends on a clean ev2 trace. afg's automatic trace locked onto a wrong flat line after
  a 2-s dropout. Without one human-anchored re-trace, the true pair ties for first (0.01 Hz behind) and the cut correctly
  refuses to answer. This is one recording, with one hold-out event.

## 4. Strengths, weaknesses, failure modes

**Strengths**
- The flight-first search (step 2) is a strong idea. Whole-US coverage reduces to about 1,800–2,000 pairs from 30.9 M samples; the search
  itself takes about 50 s (plus about 6 min of resampling here). The true pair survived in both stand-in and real-audio parameterisations.
- Step 3's physics (emission-time Doppler along the real ADS-B path, shared clock, f0 solved per event) is exact
  enough that, with real ridge points, the correct pair fits to 0.6 Hz and the start time to ±0.3 s.
- Terrain pinning closes the "microphone in the air" loophole.
- The quiet and hold-out checks are independent of the fit and well motivated. The README reports expected chance survivors and
  admits its own post-hoc rule change, which is unusually honest.
- Code is short and readable; the answer key stays in grading.

**Weaknesses**
- **No audio front end.** The walkthrough never measures anything from the recording; the stand-in curves cause the
  failure the README reports. The fix (afg trace → ridge points) took about 10 lines of hook code.
- **Step 3 is slow:** single process, 5 least-squares starts per pair, about 2.6 s per pair here (README: about 0.16 s per pair). It loads the
  whole 3.6 GB `pts` array. Neither step 3 nor step 4 is parallelised.
- **Fixed constants:** speed of sound 343.2 m/s; geoid −30 m applied to all of CONUS (valid only near the eastern US);
  ±40 m terrain slack; 250 m terrain cells.
- **Step-2 windows depend on the curve fit.** The speed window is ±25 % around the fitted `v`. The stand-in ev2 `v` (141 m/s) puts
  the lower bound at 105.9 m/s, just above the King Air's 104 m/s given in the README. The true pair still survived, but that was
  close. A worse fit would silently drop the right answer before any physics runs.
- **The step-4 candidate cut has no principled definition for real data.** The stand-in yardstick only works for stand-ins. I had to
  invent and pre-register a cut (2 × straight-line-fit RMS). It worked, but it is not part of the project.
- One hold-out event. Under the stand-in cut, 909 candidates × about 3 % chance leaves about 16 lucky survivors, as the README says.
- Step 4 prints only 15 of the survivors (16 survived).

**Failure modes seen**
- A wrong ridge segment after an audio dropout (afg trace) can push the true pair out of first place.
- A wrong straight-line summary of a curve (stand-in) ranks the true pair 248th.
- On Windows, step 1 crashes (no `__main__` guard). Step 1 also defaults to `cpu_count()-1` = 21 worker processes.
- Memory: the 3.6 GB `pts` load fails when other processes hold RAM.

## 5. What a combined effort should take from it
1. **Keep the flight-first pair search (step 2)** as the US-wide candidate generator. Widen or loosen its v/k windows (or
   derive them from the fit's sigma) so that a biased curve fit cannot exclude the true flight.
2. **Keep step 3's exact-track scorer, fed with traced ridge points (afg trace), not straight-line summaries.** This
   one change turned an ambiguous result into a 112 m answer.
3. **Make the trace step robust:** split at dropouts, reject flat segments that do not fit the curve, or score against the
   spectrogram directly. The unanchored afg trace nearly lost the answer.
4. **Keep the terrain pin, quiet check and timing-only hold-out check.** Report expected chance survivors.
   Define the candidate cut from the measurement noise of the traced curves, and freeze it before any blind run.
5. Engineering: parallelise step 3; load only the rows it needs from the cache (memory-map or a per-flight index);
   put a `__main__` guard on step 1 and cap its workers; use a real geoid model.

## 6. BLOCKERS (and workarounds)

1. **`step1_extract.py` cannot run on Windows (spawn multiprocessing; no `__main__` guard).** Each worker re-executes the
   script's top level. When run through `runpy`, the child traceback shows
   `File "...\oyster_bay\step1_extract.py", line 14, in <module>  path = adsb.extract(DATE, CONUS)` inside
   `multiprocessing\spawn.py _fixup_main_from_path`, and the parent dies with
   `concurrent.futures.process.BrokenProcessPool: A process in the process pool was terminated abruptly while the future was running or pending.`
   Workaround: `runs/step1_guarded.py` (same body, guarded, `workers=4`). I did not run the unguarded script directly,
   because it would have started 21 workers on a shared machine. The failure mechanism is the one shown above.
2. **Out of memory in step 3 when run alongside other jobs:**
   `numpy._core._exceptions._ArrayMemoryError: Unable to allocate 3.57 GiB for an array with shape (479525400,) and data type float64`
   (in `step3_fit.load_tracks`, reading `c["pts"]`). Workaround: re-ran with the memory-heavy loads staggered.
3. **afg spectrogram overview PNG, out of memory** (non-blocking; the `.spec.npz` had already been saved):
   `numpy._core._exceptions._ArrayMemoryError: Unable to allocate 2.15 GiB for an array with shape (4015, 17996, 4) and data type float64`
   in `afg/audio.py plot_spec`. Per-event trace and fit PNGs rendered fine.
4. **Terrain tiles: no failure.** 359 Terrarium tiles were fetched from `s3.amazonaws.com/elevation-tiles-prod` (this is AWS
   Terrarium, not Copernicus DEM).
5. **Wall-clock times for variant B step 3 and the sensitivity run are not meaningful.** The machine slept overnight
   (30,682 s and 29,681 s). Compute time was about 1 h each, judging from the 250-pair progress lines.
6. **Not obtained:** step 4 for the unanchored-ev2 sensitivity run (its pre-registered cut admits 0 candidates, so step 4
   has nothing to check). I did not check the README's claim that dopplertrack's regional search ranks the true pair first.
   I did not run blind event detection (`afg detect`); the tracing boxes came from dopplertrack's detected windows.

Caveat on blindness: I knew the answer-key values in `common.py` and the README (including the King Air's true speed) before
tracing. The only manual step was the ev2 anchor re-trace; its anchors follow the visible ridge in `v1_ev2.trace.png` and
`ev2.trace.png`. Under the pre-registered rule, the unanchored result ("not located") is the purely automatic outcome.

Key files: `work/walkthrough/published/{step*.log,ranked.json,checked.json}`,
`work/walkthrough/realaudio/{PREREGISTRATION.md,ev*.trace.csv,ev*.trace.png,ev*.fit.json,v1_ev2.*,A/,B/}`,
`work/walkthrough/realaudio_v1/A/`, `work/walkthrough/runs/*.py` (all under `~/flyover-data/`).
