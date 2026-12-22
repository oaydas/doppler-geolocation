# hermes-doppler: evaluation on the Oyster Bay recording (whole-US, date-only test)

Tool: **hermes-aircraft-doppler-geolocation** v0.3.1, https://github.com/mojomast/hermes-aircraft-doppler-geolocation,
commit `14b4b0c841de0a77c0eb405a311acc540d3a1b58` (2026-11-03), cloned `--depth 1` to
`~/flyover-data/repos/hermes-doppler`. Licence: **MIT** (Kyle Durepos, 2026). It allows running and evaluating it.
Work dir: `~/flyover-data/work/hermes-doppler/`. Evaluated 2026-11-28.

Before measuring I had seen only the shared brief (which has the answer key, used here only for grading). The repo's
eval set does **not** include Oyster Bay: `docs/evaluation.md` lists all clips (CRQ, DAB, VNY, LGB, ADS, OSH, livestreams,
Freesound / aporee field recordings). A grep of the repo for "oyster", "N22NY", "N93CQ", "40.87", the 2026-09-08 date and
the start time found nothing, so nothing from the key or published values was fed in.

## 1. What it is and how it works

A Hermes-agent plugin (`plugin.yaml`, `__init__.py` registers one skill and two tools, `doppler_detect` and `doppler_locate`)
wrapped around a plain Python package `dopplergeo` with a CLI (`python -m dopplergeo detect|locate`). I used only the CLI /
the same Python call; Hermes was not installed. Deps (numpy, scipy, soundfile, matplotlib, tifffile, optional orjson) went into
a uv venv in the work dir.

Pipeline (file references are in the clone):
1. **Decode** (`dopplergeo/detect.py: load_audio`): ffmpeg to 4 kHz mono.
2. **Tonal detection** (`detect.py: detect_events`): 1 s STFT, hop 0.25 s, per-frame whitening, harmonic sum over f0
   40-400 Hz (k <= 6), CA-CFAR, Viterbi multi-ridge tracking with an off state, per-harmonic refinement, joint
   harmonic-family fit of the straight-pass Doppler model (shared v, CPA slant distance, CPA time), segment linking across
   dropouts, and an acceptance test (`_accept`): F-test vs a constant tone (p < 1e-4), frequency drop >= 1 %, speed 15-330 m/s,
   CPA distance >= 60 m, CPA inside the tone. At most 8 events. Events slower than 35 m/s are flagged as road vehicles.
   Detected events are cached by audio SHA-256 + detector settings + detector source hash (`evcache.py`).
3. **Optional broadband detection** (`broadband.py`, `--broadband`): band-limited power cepstrum, tracks the ground-reflection
   (Lloyd's mirror) delay tau(t) and fits tau_max / sqrt(1+((t-tc)/T)^2). Meant for jets.
4. **ADS-B** (`adsb.py`): streams the adsb.lol daily release tar (~3 GB) from GitHub and keeps a crop (bbox + time window) in a
   local cache; `fetch_tracks(..., tar_parts=...)` can read local tar parts; `offline` uses the cache only. Aircraft are labelled
   piston / turboprop / helicopter / jet / unknown from the tar1090-db type table (`typedb.py`, 110 KB download). Only
   piston, turboprop, helicopter and **unknown** types are scored for tonal events (`TONAL_CLASSES`).
5. **Environment** (`env.py`): Copernicus GLO-30 DEM tiles (1 x 1 deg COGs from AWS) for ground height, Open-Meteo hourly
   temperature for the speed of sound; both cached; offline falls back to flat 0 m terrain and c = 343 m/s.
6. **Scoring** (`score.py`): for every grid point, find each track's local slant-range minima < 8 km (`find_passes`), predict
   the received Doppler ratio from the real ADS-B track with the emission-time delay solved, fit one rest-frequency scale and a
   +/- 6 s clock slack per event, robust Gaussian log-likelihood (sigma = hypot(detector, model 0.008)), CPA-distance consistency
   term, a "silence" penalty for close tonal passes that no event explains, marginalisation over candidate aircraft, and one shared
   recording start T0 per hypothesis. Date-only mode: every pass gives a T0 hypothesis inside the UTC day.
   Search is coarse-to-fine over a flat local ENU grid: 1000 m, then 200 m and 50 m around the 10 best basins (`search`).
   Posterior tempered by the Birge ratio x `temper_extra` (4) gives 68 / 95 % areas.
7. **Report** (`locate.py: locate`): best point, T0, matches, `confidence = ok` if >= 2 events match consistently
   (chi2/nu <= 6 and CPA consistent), else `low` with the whole disc as the 95 % region.

Hard limits in the code: `--region lat,lon,radius_km` is **required** and the radius is capped at **60 km**
(`locate.py`: "region_hint (lat,lon,radius_km) is required: a wider search is not supported"). There is no native wide-area or
whole-country mode.

## 2. Inputs and exactly what I ran

Inputs: the real clip `audio\oyster_bay.webm` (SHA-256 verified 6884324b...692d), the date 2026-09-08 (no time, no area),
and the US-wide readsb traces `~/flyover-data/adsb_conus/traces` (48,496 aircraft). No event windows, bands or
other hand input. DEM and weather were **not** downloaded: all locate runs used `--offline`, so the tool used flat terrain
(0 m + 1.5 m mic) and c = 343 m/s (its documented offline fallback). The only download was the 110 KB aircraft-type table.

Commands (all with `DOPPLER_GEO_CACHE=<work>\cache`, run from the clone):
- Detection, tonal: `python -m dopplergeo detect oyster_bay.webm --out detect_tonal`
- Detection, broadband: `python -m dopplergeo detect oyster_bay.webm --broadband --out detect_bb`
- ADS-B into the tool's own cache format: `scripts\build_cells.py` (my 90-line driver) reads every CONUS trace file and calls the
  tool's own `adsb._crop_trace` (same point filter, unit conversion and engine-class labelling as its tar streamer) for each
  2 x 2 deg cell grown by 0.70 deg lat / 1.05 deg lon, whole day (+/- 1000 s), keeping only `TONAL_CLASSES` aircraft (the tool
  drops jets anyway for tonal events, and the broadband detector found no broadband events, so jets are never scored).
  `scripts\merge_cells.py` writes one standard crop per cell (390 files, 3.4 GB gz) plus an **empty** crop for 2026-09-09,
  because the tool's date-only mode also asks for the next UTC day (see blockers); I had no 09-09 data and the online tool would
  have streamed another ~3 GB release for it. Kept 33,389 aircraft, skipped 13,113 jets.
- Whole-US search: `scripts\tiles.py` - a hex lattice of the tool's largest allowed disc (60 km radius) over lat 24-50,
  lon -125..-66: **1,727 tiles**, run in a fixed seeded random order (seed 20260908, answer-agnostic). Each tile is one call of
  `dopplergeo.locate.locate(clip, "2026-09-08", "LAT,LON,60", offline=True, plots=False)`, i.e. exactly
  `dopplergeo locate clip --date 2026-09-08 --region LAT,LON,60 --offline --no-plots`. 3 worker processes, one heavy-job slot.
- Secondary (shared regional box, clearly separate): the stock CLI
  `dopplergeo locate oyster_bay.webm --date 2026-09-08 --region 40.9,-73.7,60 --offline --out regional` - one 60 km disc (the
  tool's maximum) at the centre of the box lat 40.45-41.35, lon -74.35..-73.05. A 60 km disc covers the box except its
  corners (the box half-diagonal is ~74 km). Same ADS-B data (my CONUS crops are a superset of the pre-filtered regional traces).
  It was started at 17:39 UTC while the US-wide tile run was already going with frozen settings (inside the same slot as the 4th
  process), to avoid waiting hours for another slot; nothing in the US-wide run was changed after that.

## 3. Results on Oyster Bay

### Detection (identical with and without `--broadband`; no broadband events were found)

| # | window (s) | t_CPA (s) | f0 (Hz) | v (m/s) | CPA slant d (m) | harmonics | note |
|---|---|---|---|---|---|---|---|
| 1 | 480-525.5 | 487.4 | 47.9 | 50.1 | 1011 | 1, 4, 5 | unknown aircraft (no key event here) |
| 2 | 2100.8-2157.3 | 2138.7 | 123.9 | 61.9 | 221 | 1, 2 | rms 13.6 Hz, poor fit; near event-1 time |
| 3 | 2149.3-2154.0 | 2153.7 | 230.0 | 115.6 | 4361 | 1 | 4.75 s long; closest to the key's N22NY (CPA ~2156 s, 136.8 m/s, 6117 m) |
| 4 | 2683.5-2755.0 | 2737.7 | 46.4 | 185.8 | 20000 (fit bound) | 2, 3 | not a key event |
| 5 | 2907-3028 | 3006.5 | 56.3 | 18.4 | 66 | 2, 3 | flagged likely ground vehicle, set aside |

19 other segments were rejected (mostly "degenerate CPA distance 20 m"). Event 2 of the key (N93CQ, ~3076 s) and the faint
N7681Y (~1409 s) were **not** detected (a segment at 1428-1513 s was rejected: "implausible speed 8 m/s; degenerate CPA
distance 20 m"). Graded against the key: event 3 time is 2.3 s early, speed -15.5 % (115.6 vs 136.8 m/s), distance -29 %
(4361 vs 6117 m); event 2 is the same pass with a bad fit. So the tool had one usable true event plus three that are not key
events. Wall time 580 s tonal, 924 s with broadband; peak RSS 1.45 GB / 1.41 GB.

### Whole-US search (primary)

Not recorded: the run was stopped before it finished.

### Shared regional box (secondary, not the test)

Not recorded: the run was stopped before it finished.

## 4. Time breakdown

Not recorded: the run was stopped before it finished.

## 5. Strengths, weaknesses, failure modes, manual input

Strengths
- Honest, well-documented physics: emission-time-solved Doppler against the real ADS-B track (turns included), a fitted rest
  frequency per event, a CPA-distance consistency term, a silence penalty, marginalisation over candidate aircraft, a confidence
  flag and calibrated-ish credible areas. Candid README.
- Fully automatic detection (no hand-picked band or window). Clean caching (event cache keyed by audio hash and detector source;
  atomic ADS-B/DEM/weather caches) and an offline mode.
- Its ADS-B crop format is simple JSONL and `fetch_tracks(tar_parts=...)` reads local tar parts, so it can run on local data.

Weaknesses / failure modes seen here
- **No wide-area mode**: region is required and capped at 60 km. Whole-US needs ~1,700 runs and an external driver.
- **Cost explodes with traffic and with an unknown time**: the scorer is pure-Python loops over grid points x passes, and the
  date-only mode makes every pass of the whole day a T0 hypothesis. Measured: a rural tile with ~400 track segments takes ~17 min;
  the NYC/Long Island disc (1,158 aircraft, 3,807 segments) needed ~2 h for the 1 km level alone.
- **Detection recall on this clip is poor**: 1 of the 2 key flyovers found, and that one is 4.75 s long with -15 % speed and
  -29 % distance; 3 spurious or non-key events were accepted. It needs >= 2 consistent events for `confidence: ok`.
- **The confidence flag is not trustworthy at country scale**: some scored tiles away from the truth came back (the share was not recorded)
  `confidence: ok` with tight 95 % areas, because with 4 loose events and a whole day of traffic some aircraft pair always fits.
  The README itself warns that `ok` is not a guarantee (its one held-out `ok` was 13.2 km off).
- Date-only mode silently asks for the **next UTC day's** ADS-B too (t0 window end + clip duration lands on 00:00 of 09-09), i.e.
  another ~3 GB download online, or an offline failure.
- Flat local ENU projection per disc (fine at 60 km, not usable at continental scale, so a single huge disc is not an option).

Manual input needed: none for detection; a region (<= 60 km) and a date are mandatory. To run the whole-US test I had to write a
data converter and a tiling driver around the tool.

## 6. What a combined effort should take from it

- The scorer's physics: emission-time-solved predicted Doppler from the actual ADS-B track, fitted rest-frequency scale with a
  prior, CPA-distance consistency, silence penalty for close unexplained passes, marginalising over candidate aircraft, and the
  Birge-ratio tempering of the posterior. These are the right ingredients for ranking pairs.
- The acceptance test for detected tones (F-test vs constant tone + physical gates) and the rejected-segment reasons, which make
  detector failures diagnosable.
- The event cache keyed on audio hash + detector source hash, and the eval harness's `run_key` idea (see below).
- Not its search strategy: a whole-US search needs an index of passes (aircraft x time) and a candidate-pair stage before any
  grid, not a dense grid per disc with whole-day T0 hypotheses.

### Its evaluation harness (`scripts/eval_batch.py`, documented in `docs/evaluation.md`)

How it works: a JSON manifest lists clips (`id`, `audio`, `t0_unix`, `truth_lat/lon`, `truth_unc_m`, `split`, optional
`tol_s_fixed`, `skip`, provenance fields). For each clip and each start-time tolerance it detects events through the shared event
cache, loads **all cached ADS-B crops of the day(s)** for [T0 - tol - 900, T0 + tol + dur + 900], centres a 15 km disc 5 km off
the truth at a bearing hashed from the id (so the grid is not aligned on the answer), runs `score.search` with a fixed c = 343 m/s
and online DEM, and writes `rows.jsonl` / `results.csv` with `err_km`, `t0_off_s`, `confidence`, `n_consistent`, 68/95 % areas,
`in95` / `in95u` (truth inside the area, padded by truth uncertainty) and a calibration sweep over `temper_extra`. Each row has
a `run_key` = hash of code + audio bytes + truth + tolerance + settings, and `--resume` recomputes only stale rows. Workers are
sized from `/proc/meminfo` (Linux only; on Windows it falls back to 1 job) and BLAS threads are capped per worker.

Reuse for our regression testing: **partly**. Worth copying: the manifest format with provenance, the split policy (split by
location before tuning; held-out run once), the off-centre search disc, the `run_key`/resume design, the coverage metrics
(`in95u`, calibration sweep) and the per-row runtime. Not usable as-is: it only tests a *known start time +/- tol* and a *15 km
disc 5 km from the truth* - it never exercises the date-only, no-region mode that is our requirement; it merges every cached
crop of the day into memory (with a CONUS cache that is tens of GB of Python objects); it needs online DEM; and it is tied to
`dopplergeo`'s internal API. We would keep its manifest/row schema and metrics and plug our own whole-US pipeline in.

## 7. BLOCKERS (exact text)

- Whole-US search not supported natively. Without a region the tool returns:
  `"region_hint (lat,lon,radius_km) is required: a wider search is not supported"`; with a larger radius it silently clamps to
  60 km (`rad_km = min(rad_km, max_radius_km)`, `max_radius_km=60.0`).
- Date-only mode also requests the next UTC day. Offline with no 09-09 crop it fails (observed, exit code 2):
  `"offline: no cached ADS-B crop for 2026-09-09 covering lat 32.3874..33.6126, lon -97.7305..-96.2695"` (worked around with
  an empty 09-09 crop; online it would download the 09-09 release). Both error strings above were reproduced with the CLI.
- Whole-US tiling is infeasible in our time budget: no projection was recorded before the run was stopped
- Heavy-job slot waits: ~3 h waiting for a slot before the ADS-B conversion could run (not counted in the time table).
