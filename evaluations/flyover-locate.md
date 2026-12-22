# Evaluation: `flyover-locate` (`flyloc`) on the Oyster Bay recording

Evaluator: blind run by an agent, 2026-11-27. The only prior given to the pipeline was the date 2026-09-08 and the agreed search box. The answer key was used only for grading, after the blind run had finished (see section 3.0 for the order of events).

---

## 1. What the project is and how it works

`flyover-locate/flyloc` is a small, standalone Python package (about 1,500 lines; numpy, scipy, matplotlib, ffmpeg). You run it as `python -m flyloc <cmd>`. It finds where a recording was made by matching **two** propeller-aircraft fly-past Doppler curves heard in the audio against real ADS-B tracks for that day.

Step by step:

1. **Fetch ADS-B** (`flyloc/adsb.py: fetch`). Downloads one UTC day of the adsb.lol `globe_history` release from GitHub as two tar parts of about 2 GB each. Resumable.
2. **Extract a region** (`adsb.py: extract`). Streams the tar and decodes each `trace_full_*.json` in a process pool (`workers = cpu_count-1` by default). It keeps airborne points inside a lat/lon box and caches them as `region_<sha1>.npz`.
3. **Load and classify** (`adsb.py: load / classify / flights_from_points`).
   - Classifies each aircraft as prop, jet, rotor or unknown, using the tar1090-db type table (downloaded once) or the ADS-B emitter category.
   - Splits tracks at gaps over 45 s.
   - Converts altitudes to ellipsoidal height: GNSS altitude where present, otherwise baro altitude plus the median GNSS-minus-baro offset, otherwise baro plus a -30 m geoid.
   - Hermite-interpolates each track to a 1 s ECEF position/velocity `Track` (`doppler.py: Track`).
4. **Measure an event** (`cli.py: cmd_measure`, `audio.py`, `doppler.py`). This step is **manual**: the user gives a time window and a frequency band.
   - `audio.spectrogram`: ffmpeg resample to 2 kHz, 1 s Hann window, 0.25 s hop, 4x zero-padding (0.24 Hz bins). Each frame has its median removed and each frequency row is robust-z normalised.
   - `doppler.track_ridge`: dynamic-programming ridge tracker in the band.
   - `doppler.fit_line`: robust least-squares fit of a constant-speed straight-line fly-past model `line_model(f0, v, d, th)` with sound-propagation delay, giving f0, speed v, slant CPA distance d, CPA arrival time th, 1-sigma errors and RMS.
5. **Locate** (`cli.py: cmd_locate`, `locate.py: run`). The user writes `events.json` with exactly two events, A and B. Each has th and f0 plus **user-chosen ranges** for v and d.
   - **Search grid**: a 500 m grid over the search box. The search box defaults to the extraction box shrunk by `SEARCH_MARGIN` = 0.12 deg (`cli.py: _search_box`). Terrain heights come from the AWS skadi SRTM tiles (`dem.py`).
   - **Stage A** (`cpa_table`, `stage_a`): for every flight and cell, a KD-tree finds the nearest 1 s track sample, giving the heard time, slant distance and speed. A cell keeps flight A if its CPA speed and distance fall in event A's ranges, and likewise for B. The heard-time difference must equal the measured gap (th_B - th_A) within +-15 s. There is also a "silence" filter: no other prop/unknown aircraft may pass within 3 km of the cell between the two events.
   - **Stage B** (`stage_b`, `curve_score`):
     - For each surviving (cell, flightA, flightB), it models the exact Doppler curve that the **real interpolated track** would produce at that observer, using emission-time radial velocity, plus 2nd and 3rd harmonics.
     - It scores the curve against the normalised spectrogram, weighted by the recording's own ridge strength. It sweeps a +-6 s time shift and a 0.85-1.18 scale on f0 for each event.
     - Pass 1 scores every candidate at its coarse cell centre. Pass 2 re-scores **every cell** of the top `--refine` (default 300) flight pairs on a 100 m sub-grid (7x7 points per cell).
     - Output: one best point per flight pair, ranked by score.
6. Utilities: `plot` (overlays the modelled curves), `passes` (lists all passes and gap-matched pairs at a point), and `selftest`. `selftest` plants synthetic curves (`synth.py`); I did **not** use it for any result here.

The approach is a pair constraint, not a single-event fix. Two fly-pasts with a known time gap, each with a (v, d) signature, must be produced by two real ADS-B tracks at one ground point. The recording's absolute clock is not needed, because only the gap is used. An optional `--t0` can add the clock if it is known.

## 2. Exactly what I ran

Environment: Windows 11, Python 3.13 (anaconda), run from inside `flyover-locate/`, `FLYLOC_DATA=~/flyover-data`. The repo was not modified. All helper scripts are in `~/flyover-data/work/flyloc/`.

### 2.1 Finding the fly-overs (audio only, done by me)

- `overview.py`: `flyloc.audio.spectrogram` over the full 3600 s in 600 s chunks (40-500 Hz, 1 s window, 0.5 s hop), saved as `ov_0000.png` to `ov_3000.png`. Took 32 s.
- `zoom.py`: zoomed spectrograms of the candidates (`zoom_*.png`).
- Candidates I saw by eye:
  - **~2090-2235 s**: a long, clean falling tone from 178 to 84 Hz, plus a 2x harmonic from 345 to 195 Hz. This is the strongest fly-past in the hour.
  - **~3040-3125 s**: a clean falling tone from 175 to 103 Hz.
  - ~1255-1300 s: a falling tone from 500 to 315 Hz (not used).
  - ~1600-1700 s and ~2680-2760 s: falling tones broken into steps (not used; they look like pitch-stepping sources, not a smooth Doppler curve).
  - Several short sweeps in 40-200 s (not used).
- I chose the two clearest sigmoids as A and B. flyloc only accepts a pair.
- **Disclosure:** the example in the `flyloc/cli.py` docstring (`th=2155.1 f0=113.4` / `th=3072.6 f0=134.2`) is evidently from this same clip. I read it while reading the code, before looking at the audio. I found the events independently on the spectrogram and measured them with `measure`. My numbers differ from the docstring's: f0_B is 129.6, not 134.2, and the v/d ranges differ. The ranges in `events.json` are mine.

### 2.2 `measure` (each call took about 8-11 s)

```
python -m flyloc measure ~/flyover-data/audio/oyster_bay_48k_mono.wav --start S --end E --band FMIN,FMAX
```

| event | window (s) | band (Hz) | f0 (Hz) | v (m/s) | d (m) | th (s) | rms (Hz) | n |
|---|---|---|---|---|---|---|---|---|
| A (chosen) | 2088-2235 | 75-182 | 112.84 +-0.46 | 139.2 +-1.9 | 6333 +-274 | 2155.70 +-0.65 | 1.65 | 576 |
| A | 2095-2225 | 80-180 | 112.89 | 138.9 | 6298 | 2155.62 | 2.45 | 512 |
| A (2nd harmonic) | 2100-2180 | 170-350 | 225.84 (=2x112.9) | 138.6 | 6263 | 2155.60 | 0.57 | 296 |
| B (chosen) | 3038-3125 | 95-180 | 129.55 +-0.42 | 109.5 +-2.7 | 3415 +-242 | 3076.31 +-0.45 | 0.80 | 337 |
| B | 3040-3110 | 100-178 | 130.73 | 105.5 | 3097 | 3075.30 | 0.74 | 267 |
| B | 3030-3140 | 95-180 | 133.87 | 92.9 | 2248 | 3072.74 | 4.89 | 420 |

- Event A is very stable across windows.
- Event B is window-sensitive. Across windows, v ranged 93-110 m/s, d 2.2-3.4 km and th 3072.7-3076.3 s. The quoted 1-sigma errors understate this spread by roughly 5x.
- Ridge and fit overlays: `ridge_A.png`, `ridge_B.png` (made by `ridgeplot.py`, which replicates `cmd_measure` and adds a plot).

`events.json` (`~/flyover-data/work/flyloc/events.json`). The ranges were set by me from the measurements above, with generous margins:

```json
{"a": {"th": 2155.70, "f0": 112.84, "v": [115, 165], "d": [3000, 10000]},
 "b": {"th": 3076.31, "f0": 129.55, "v": [80, 130],  "d": [1200, 5500]}}
```

That gives gap = 920.61 s, with the default tolerance of +-15 s.

### 2.3 Extract

- The agreed box is lat 40.45-41.35, lon -74.35 to -73.05. flyloc searches `extraction box - 0.12 deg`, so I **extracted lat 40.33-41.47, lon -74.47 to -72.93**. The resulting search box was confirmed by `cli._search_box` as (40.45, -74.35, 41.35, -73.05), which is exactly the agreed box.
- The CLI `extract` does not expose `workers` and would use 21 processes. To keep within the shared-machine limit, I called the same library function with `workers=4` (`extract4.py`: `adsb.extract(date, box, workers=4)`).
- Result: `79049 aircraft scanned, 3891 with points in region -> region_0b78f5552d.npz (724s)`.

### 2.4 Locate

- **Run 1: the stock CLI.**
  ```
  python -u -m flyloc locate 2026-09-08 --box 40.33,-74.47,41.47,-72.93 --audio ...oyster_bay_48k_mono.wav --events ...events.json --top 30
  ```
  - Log: `locate1.log`.
  - Loaded 3001 prop/unknown flights (26 s). Grid 220x200 = 44,000 cells. Stage A: 5,961,109 flight/cell entries and **2,549 candidate pairs** (about 6.5 min including DEM tile downloads).
  - Stage B pass 1, single-threaded: about 17 min. Result: `2526 scorable entries, 107 pairs; refining top 107 pairs over 2526 cells`.
  - At the measured ~0.4 s per evaluation, the refine pass would need about 2,526 x 49 x 0.4 s, roughly **14 h**, and it has no progress output. I killed it.
- **Runs 2 and 3: `locate_par.py`**, my parallel replica.
  - It calls the same library functions: `adsb.load`, `audio.spectrogram`, `geo.Grid`, `DEM`, `locate.cpa_table`, `locate.stage_a`, and `locate._score_at` for both pass 1 and the 7x7 refine, with the same default parameters.
  - Only the pool mapping (4 workers) differs, plus a smaller `--refine` and saving the pass-1 table.
  - Run 2 (`--refine 20`, 1,206 cells) was again too slow (more than 12 s per cell wall time on the loaded machine) and was killed after pass 1. Its pass-1 table was kept: `~/flyover-data/locate/2026-09-08_run2_20261127-221037_pass1.json`.
  - **Run 3 (`--refine 5`)** is the reported run. Stage A took 371 s and pass 1 took 734 s (cumulative). The refine covered 5 pairs over 228 cells, at about 11-12 s per cell wall time with 4 workers on a machine shared with three other agents. **Total: 3413 s (57 min).**
  - Log: `locate3.log`. Results: `~/flyover-data/locate/2026-09-08_run3_20261127-222901.json`.
  - Overlay plots from the stock `python -m flyloc plot <results> --audio ... -n 2`: `...\locate\2026-09-08_run3_20261127-222901_plots\`.

Totals:

- **Wall time** for the reported pipeline: about 12 min extract, 1 min measuring, and 57 min locate.
- **Human or agent effort:** visual event picking, about 6 measure calls, and range choices.

## 3. Results on Oyster Bay

### 3.0 Order of operations

Events were measured and `events.json` was frozen before any ADS-B was loaded. Grading (`grade.py`, and `passes` at the true point) was done only after run 2's pass 1 had finished; run 3 then repeated the same deterministic stage A and pass 1. Nothing from the answer key was fed back into the pipeline.

### 3.1 Events found

| | th (rec s) | f0 (Hz) | v (m/s) | d (m) |
|---|---|---|---|---|
| A | 2155.70 | 112.84 | 139.2 | 6333 |
| B | 3076.31 | 129.55 | 109.5 | 3415 |

### 3.2 Stage B pass 1 (coarse, 500 m cell centres, all 107 flight pairs). Deterministic: identical in runs 2 and 3.

| rank | score | A | B | cells | nearest of its cells to the truth |
|---|---|---|---|---|---|
| **1** | **4.735** | **N22NY PC12** | **N93CQ B350** | 34 | 254 m |
| 2 | 3.968 | N63TP TBM7 | N39AA SR22 | 52 | 42.7 km |
| 3 | 3.744 | N320SA | C-GSAG PC12 | 43 | 34.9 km |
| 4 | 3.707 | N63TP TBM7 | N137TW BE35 | 55 | 53.4 km |
| 5 | 3.409 | a8a6fa | N531AF PC12 | 44 | 43.8 km |

- **The correct aircraft pair (N22NY Pilatus PC-12, then N93CQ King Air 350) ranks #1 out of 107 flight pairs**, from 2,549 candidates over a 100 x 110 km box.
- Its score is 4.735 against 3.968 for the runner-up, a margin of 0.77 (19 %).
- The next pair containing N22NY is ranked #22.

### 3.3 Refined result (run 3)

Full output from `locate_par.py`, top 5 pairs refined on the 100 m sub-grid:

```
  1. score= 5.000 (A 3.63 B 1.37) at 40.87368, -73.52697 shift=+0.0/+3.5s kA=1.00 kB=0.97 A: N22NY PC12 B: N93CQ B350
  2. score= 4.046 (A 3.18 B 0.86) at 40.64045, -74.22481 shift=-2.0/+3.0s kA=1.01 kB=1.08 A: N63TP TBM7 B: N137TW BE35
  3. score= 3.991 (A 3.31 B 0.68) at 40.66566, -73.98507 shift=+0.0/-6.0s kA=1.00 kB=1.12 A: N63TP TBM7 B: N39AA SR22
  4. score= 3.878 (A 2.78 B 1.10) at 41.23477, -73.49491 shift=+0.0/+2.0s kA=1.00 kB=0.98 A: N320SA B: C-GSAG PC12
  5. score= 3.619 (A 2.87 B 0.74) at 41.24377, -73.27894 shift=+0.0/+6.0s kA=1.00 kB=0.90 A: a8a6fa B: N531AF PC12
```

**Graded against the answer key.** Answer-key provenance: a walkthrough branch and the docs of `mjshiggins/dopplertrack`.

- **Best location: 40.87368, -73.52697. The error against the key (40.876466, -73.524951) is 354 m.**
- **Aircraft matched:** A = **N22NY (PC-12)**, B = **N93CQ (King Air 350)**. Both are correct.
- **Rank of the truth:** the correct pair is #1 in pass 1 (out of 107 pairs) and #1 after refining.
  - The runner-up after refining is 64.7 km away, at score 4.046 against 5.000, a margin of 0.95 (19 %).
  - The other top-5 points are 39.9-64.7 km from the truth.
  - Pairs ranked 6-107 were not refined (see Blockers); their pass-1 scores are at or below 3.381.
- **Recording-start error.** Computed with `grade_precise.py`, which uses `Track.cpa` at the reported point and the fitted shift: start = heard - (th + shift).
  - From event A (N22NY heard 20:53:23.31Z, d = 6044 m, v = 136.8 m/s, shift +0.0 s): implied start 20:17:27.61Z, **error -2.4 s**.
  - From event B (N93CQ heard 21:08:52.70Z, d = 3668 m, v = 102.0 m/s, shift +3.5 s): implied start 20:17:32.89Z, error +2.9 s.
  - flyloc itself does not output a start time. These are derived from its result fields.
- **f0 scale factors:** kA = 1.00 and kB = 0.97. The fitted fundamentals needed almost no correction.
- **Confidence:** flyloc gives no calibrated confidence, only the score and its per-event split (A 3.63, B 1.37). The A-curve fit is strong; B is weaker. The plot `01_N22NY_PC12_N93CQ_B350.png` shows the modelled A and B fundamentals lying on the recorded sweeps.

### 3.4 Diagnostic at the true point (grading only, after the blind run)

```
python -m flyloc passes 2026-09-08 --box 40.33,-74.47,41.47,-72.93 --at 40.876466,-73.524951 --radius 10000 --gap 920.6 --gap-tol 15
```

- N22NY PC12: heard 20:53:25Z, d = 6117 m, v = 136.8 m/s. My measurement for A: d = 6333 m, v = 139.2 m/s.
- N93CQ B350: heard 21:08:48Z, d = 3647 m, v = 103.5 m/s. My measurement for B: d = 3415 m, v = 109.5 m/s.
- The gap between these passes is 922.7 s; I measured 920.6 s.
- Recording start implied at the true point: 20:53:25 - 2155.70 s = 20:17:29.3Z, against the key's 20:17:30 (about -0.7 s; ADS-B heard times are rounded to 1 s in this printout).
- At the true point, 10 gap-matched pairs exist within 10 km across all aircraft classes. Only N22NY -> N93CQ fits both (v, d) signatures, which is why the pair constraint is so discriminating.

### 3.5 Comparison with dopplertrack's published events (comparison only, read after my measurements)

From `repos/dopplertrack/docs/results/oyster_bay_ev*.json`:

- ev1: t_cpa 2155.96, f0 112.62, v 139.9, d 6433. This agrees closely with my A.
- ev2: t_cpa 3073.94, f0 132.41, **v 141.2, d 5920**. This is very different from my B (v 109.5, d 3415).
- The ADS-B values at the true point (103.5 m/s, 3647 m) support flyloc's B fit. dopplertrack's ev2 v and d would have fallen outside the B ranges I used.
- dopplertrack also lists a faint event at ~1408.8 s (f0 80.8). I did not see or use it.

## 4. Strengths, weaknesses, failure modes

Strengths:

- **It worked blind on real data.** Given only the date and a 100 x 110 km box, it put the true aircraft pair at #1 by a clear margin (score 5.00 against 4.05). The location was 354 m from the truth, and the recording start was within about 2-3 s.
- **Measurement quality.** The DP ridge tracker plus the line-model fit gave v and d within about 6 % of the ADS-B truth for both events, and f0 consistent with its harmonic (A: 225.8 = 2 x 112.9).
- **Physics.** The stage-B model is physically careful: real interpolated tracks rather than straight lines, emission-time Doppler, terrain-height observer, GNSS/baro height reconciliation, and harmonics.
- **Clock not required.** It needs no absolute clock (the gap does the work), and `--t0` is available when the clock is known.
- **Code.** Small, readable, few dependencies. Useful `passes` and `plot` diagnostics.

Weaknesses and failure modes observed:

- **Heavy manual input.** You pick the events by eye, pick the window and band for each, then hand-pick v and d ranges, which act as hard stage-A gates. There is no event detector.
- **Fragile ranges.** The v/d ranges are hard filters. Event B's v and d moved by about 20 %/50 % with the window choice. A different but plausible fit, such as dopplertrack's ev2 v = 141, would have **excluded the true pair** in stage A with no warning. The reported 1-sigma errors understate the window sensitivity.
- **Exactly two events.** It cannot use a third fly-past or a single event, and a mis-paired event cannot be recovered.
- **Refine stage is impractically slow** with the defaults. `--refine 300` refines every cell of up to 300 pairs at 49 sub-points each. Here that was about 14 h single-threaded, with no progress logging and no multiprocessing.
  - Pass 1 alone took about 17 min single-threaded, or 6 min with 4 processes.
  - Stage A took about 6 min.
- **Ignores some aircraft.** Stage A's silence filter and candidate set only use the loaded classes (prop and unknown by default). Jets and same-flight re-passes are ignored, because `cpa_table` keeps one nearest sample per flight per cell.
- **No calibrated confidence.** The only confidence signal is the score margin between pairs; there is no probability or error ellipse.
- **Minor.** `extract` does not expose `--workers` (the default is cpu_count-1, 21 here). Ad-hoc scripts need an `if __name__ == "__main__"` guard on Windows (the pool uses spawn).

## 5. What a combined effort should take from this project

- `doppler.fit_line` + `track_ridge`. It is accurate (within about 6 % on v and d here) and returns usable (f0, v, d, th) per event; add window-jitter bootstrapping to get honest error bars.
- **The pair/gap constraint from stage A**, with (v, d) gating from the fits, applied over a KD-tree CPA table. It is very discriminating: 2,549 candidates went to 107 pairs, with the truth at #1. It should use soft likelihoods instead of hard ranges, and generalise to N events.
- **Stage-B scoring of real-track curves.** That means emission-time Doppler on Hermite-interpolated ADS-B, terrain observer height, harmonics, and the ridge-weighted score. Parallelise it, and refine only the top few pairs with a coarse-to-fine search instead of every cell x 49.
- `passes` as a validation tool, and the GNSS/baro altitude handling in `flights_from_points`.

## 6. BLOCKERS and limits (all worked around; none stopped the evaluation)

1. **Stock `locate` refine is impractically slow.** The stock run reached `stage B pass 1 done: 2526 scorable entries, 107 pairs; refining top 107 pairs over 2526 cells` and then went silent. At about 0.4 s per evaluation x 49 sub-points x 2,526 cells, roughly 14 h, I killed it. *Workaround:* `locate_par.py`, which uses the same library functions in a 4-process pool with `--refine 5`. Run 2 (`--refine 20`, 1,206 cells, more than 12 s per cell on the shared machine) was also stopped after pass 1. **The refine therefore covers only the top 5 pass-1 pairs**, not the default 300.
2. **`extract` worker count is not exposed** in the CLI; the default would be 21 processes on a shared machine. *Workaround:* called `adsb.extract(..., workers=4)` from `extract4.py`.
3. **My wrapper's first attempt failed** with `RuntimeError: An attempt has been made to start a new process before the current process has finished its bootstrapping phase.` and then `concurrent.futures.process.BrokenProcessPool: A process in the process pool was terminated abruptly while the future was running or pending.` This was Windows spawn plus a missing `__main__` guard in my script, not a flyloc bug. Fixed in my script.
4. **The search box is the extraction box shrunk by 0.12 deg.** I extracted a larger box (40.33, -74.47, 41.47, -72.93) so the search covered exactly the agreed box.
5. **Possible prior contamination:** the `cli.py` docstring example contains event times and f0 values from this clip (see 2.1).
6. **Network fetches during locate:** 4 SRTM tiles from AWS and the tar1090-db type table from GitHub. Both succeeded.
7. **Harmless RuntimeWarnings** from `audio.py:54` and `doppler.py` (`invalid value encountered in cast`) whenever a curve leaves the track or spectrogram. These NaN casts are masked afterwards.
