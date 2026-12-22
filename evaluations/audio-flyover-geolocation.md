# Evaluation: `audio-flyover-geolocation` on the Oyster Bay clip

Evaluator: automated agent, blind run (answer key used only for grading at the end).
Project: `audio-flyover-geolocation/` (AlanBacker, MIT). The English and zh-CN skill copies hold the same scripts; the English one was used:
`skills/en/audio-flyover-geolocation/scripts/afg_cli.py` + package `afg/`.
Work dir: `~/flyover-data/work/afg/` (no repo files were modified; no pipeline code was patched).

## 1. What the project is and how it works

An agent skill (`SKILL.md` plus 8 reference docs) wrapped around a plain-numpy/scipy CLI pipeline. The agent is meant to look at PNGs at each step and choose boxes and anchors by hand. The pipeline does the physics. Stages:

| Stage | CLI | Code | What it does |
|---|---|---|---|
| Spectrogram | `spectrogram` | `afg/audio.py: load_audio, stft_power, whiten, gate_transients, compute_spectrogram` | Resamples to 4 kHz and computes a 1 s / 0.2 s STFT over 20–600 Hz. Each bin is whitened by a 120 s running median and every frame is flattened. Speech and knock frames are gated by bin occupancy. |
| Detection | `detect` | `audio.py: detect_events, noise_ridge_level, _ridge_trend, _turning_points` | Monotone-descending Viterbi ridge in 60 s windows (10 s step). Each window is judged against the recording median, or against a synthetic-noise "null" level for short or tonal clips. Hit windows are chained and split at loss of support and at turning points. Rising ridges are rejected. Warnings are raised for drops of more than 45 %. |
| Ridge tracing | `trace` | `audio.py: trace_curve, _trace_pass, track_ridge, harmonic_sum` | Two passes. (1) Stacked-harmonic monotone Viterbi in the user's box, kept only where it beats a null path built from time-shuffled frames (99th percentile). (2) Linear-pass fit of that segment, then re-trace in a corridor around the model (90th-percentile threshold). Optional manual `--anchors t:f,...`. |
| Doppler fit | `fit` | `afg/physics.py: doppler_linear, fit_linear, fit_split, search_constraints, plausibility` | Closed-form emission-time constant-velocity model (f0, v, d, tCPA_rx). Robust least squares, with sigmas inflated for residual autocorrelation (`corr_time`, `n_eff`). A split fit (v_in ≠ v_out) catches acceleration or climb. Search windows: a wide v window, a tight **k = v²/d** window, and d = [v_min²/k_max, v_max²/k_min], all with ±4 % sound-speed uncertainty. |
| ADS-B ingest | `adsb-ingest` | `afg/adsb.py: ingest_readsb, classify, finalize` | Reads readsb `trace_full_*` (gzip auto) and OpenSky/generic CSV. Splits at the new-leg flag, the stale flag or gaps over 45 s, and drops ground points. Altitude is geometric HAE − N or QNH-corrected baro. Classes come from the tar1090-db ICAO type table (downloaded from GitHub) plus the emitter category: prop/rotor/jet/glider/balloon/unknown. |
| Search funnel | `search` | `afg/search.py: run_search, corridor_nodes, cpa_events, _pair, _silence_violations`, `afg/tracks.py: Resampled`, `afg/geo.py: Grid` | 1 s PCHIP-resampled tracks in ECEF and a global 200 m grid. (A) Corridor nodes within d_max of event-1 class/speed samples, then KD-tree sparse-distance CPAs with a parabolic sub-second tCPA. Matches are kept by d, gs and k = gs²/d, and must not fall at a track edge. (B) Event-2 CPAs at the surviving nodes, paired when \|Δt_rx − ΔT\| ≤ tol. (C) Optional silence filter: no other aircraft within 2.5–3 km during quiet spans of the recording. |
| Scoring | `score` | `afg/scoring.py: CurveModel, score_point, score_candidates, trace_check, rank_consistent, pass_geometry, ambiguity, heatmap` | Exact emission-time model curve from the real track (`physics.doppler_from_track`), sampled along the whitened spectrogram (harmonics 1, 2). Both events share one clock shift δ ("locked"). Each event's f0 scale is free within ±0.6 %. Top flight pairs are refined by a 100→25 m hill-climb. A trace-check compares each model with the traced points; with two events, inconsistent hypotheses are ranked last. The 0.9 heat-map region gives the error bar. |
| Verdict | `score` → `_verdict` in `afg_cli.py` | | `NO CONSISTENT SITE` / `STRIP ONLY` (crossing < 25°) / `DEGENERATE` / `AMBIGUOUS` / `unique within scored set`, plus margin and robust z. `references/verification.md` gives a High/Medium/Low/Unusable rubric. |

Also in the repo: `simulate` and `selftest` (synthetic scenarios; not used for any result here), `thunder`, `audit` (privacy self-check), `dem-fetch` (Copernicus GLO-30; needs `rasterio`).

Claims from the project's own docs, quoted and **not** verified here: synthetic blind tests with two events and unknown clock reach 24–53 m in 5 of 6 seeds, and 477 m with a warning in 1 seed (README table, `references/verification.md` §E).

## 2. What I ran

All commands used `S=.../skills/en/audio-flyover-geolocation/scripts` and cwd `~/flyover-data/work/afg`, with Python 3.13.

1. `python $S/afg_cli.py spectrogram oyster_bay_48k_mono.wav --out rec`: defaults (win 1 s, hop 0.2 s, 20–600 Hz). 3600.2 s, df 0.244 Hz, 17,996 frames. **2 min 30 s.**
2. `python $S/afg_cli.py detect rec.spec.npz --out boxes.json`: defaults. **1 min 32 s.**
3. `plot` zooms (`zoomA.png` 2000–2320 s, `zoomB.png` 2850–3250 s, `zoomB2.png`). I then chose the two clearest Doppler curves by eye, as SKILL.md §3.2 instructs.
4. Tracing:
   - `trace rec.spec.npz --t0 2088 --t1 2235 --fmin 80 --fmax 182 --out eA.csv`: 729 points, 3 harmonics stacked, coverage 99.9 %.
   - `trace ... --t0 3025 --t1 3140 --fmin 98 --fmax 180 --out eB.csv`: the tail after about 3100 s wandered onto noise near 110 Hz. I re-traced with manual anchors read off `zoomB2.png`: `trace ... --t0 3030 --t1 3122 --fmin 98 --fmax 180 --anchors "3035:175,3050:166,3060:152,3070:137,3080:125,3090:116,3100:110,3110:106,3120:103" --out eB2.csv` (443 points).
5. `fit eA.csv --name eA --out eA.json` and `fit eB2.csv --name eB2 --out eB2.json`: defaults (c = 343 m/s, ±4 %; no temperature given).
6. ADS-B. The real adsb.lol `v2026.09.08-planes-readsb-prod-0` archive is 2 tar parts, 3.87 GB, 79,049 `trace_full_*` files. The pipeline's ingest only globs files already extracted on disk. So I streamed the split tar with my own pre-filter (`extract_bbox.py`, then the parallel `extract_bbox_par.py`, 3 workers). It copied **unmodified** every trace with at least one point inside the search box padded by 0.5° (lat 39.95–41.85, lon −74.85 to −72.55): **4,588 files**. This took about 25 min serial for the first 20k traces plus 10.5 min in parallel for the rest.
7. `adsb-ingest --src adsb_traces --start 2026-09-08T00:00Z --end 2026-09-09T00:00Z --bbox 40.45,41.35,-74.35,-73.05 --geoid-n -32 --out tracks.npz`:
   - 12,180 segments and 1,689,476 samples (jet 6,333, prop 4,164, rotor 1,109, unknown 574). **6 min 27 s.**
   - Only the date is known, so the whole UTC day was used.
   - QNH was left at 1013.25 (METAR not fetched). `auto` altitude prefers geometric altitude.
   - N = −32 m is a generic value for the NY area, not derived from the answer.
8. Search, first attempt (as documented): `search --tracks tracks.npz --events eA.json eB2.json --bbox 40.45,41.35,-74.35,-73.05 --ground-elev 20 --out cands_nosil.npy`.
   - No `--rec-duration`, so the silence filter was off.
   - **Crashed after 84 min 40 s with a MemoryError** (see BLOCKERS).
   - Funnel before the crash: 350 flights matched event-1 class/speed; 273,998 corridor nodes (practically the whole box); 3,085,019 event-1 CPA matches at 273,170 nodes.
9. Search, workaround: time tiling (`run_tiles.sh`). The same command was run once per 3 h tile with `--start/--end`, stepping 2.5 h (30 min overlap, more than ΔT = 923 s plus margins), over 00:00–25:30 UTC. Two lanes ran sequentially, with no code change. Tile candidate arrays were concatenated with `merge_tiles.py`. `score` de-duplicates candidates itself.
10. Score: see §3.

`--ground-elev 20` (constant) was used because `rasterio` is not installed, so no DEM could be read. The search box is mostly coastal lowland at 0–100 m.

## 3. Results on the Oyster Bay clip

### 3.1 Detection (automatic)
`detect` with defaults returned **61 "events" that tile almost the whole hour**. Their peaks were 1.7–16.2 dB over the noise model. 19 rising ridges were set aside, and 8 events carried "falls by more than one pass can" warnings. The status was `limited`: "the median window already sits 4.5 dB above the noise model (tonal content through most of the recording), so the recording's own median is not background".
- The recording is full of tonal lines: stepped engine-like tones, 60–80 Hz lines, and many short curves.
- On this real clip, automatic detection does not tell fly-overs apart from other tones by itself.
- The two strongest descending events were #39 (2084–2223 s, 76–181 Hz, peak 16.2 dB, the highest) and #53/#54 (2938–3117 s, 13.6/11.8 dB). These match the two clean Doppler curves I picked by eye on the zoomed plots.
- The event list was only a pointer. Event boxes were chosen by hand from `plot` zooms, as SKILL.md prescribes.

### 3.2 Traced events and fits (real clip, `fit` defaults, c = 343 m/s)

| Event | Box / trace | f0 (Hz) | v (m/s) | d (m) | tCPA_rx (rec s) | k = v²/d | rms (Hz) | Split fit | Search windows |
|---|---|---|---|---|---|---|---|---|---|
| A (`eA`) | 2088–2235 s, 80–182 Hz, automatic trace, 729 pts | 112.86 | 140.7 ± 0.4 | 6442 ± 57 | 2155.7 ± 0.1 | 3.07 | 0.27 | v_in 140.8 / v_out 140.5, d 6458 | v 107–174, k 2.02–4.11, d 2783–15044 m, t ± 4.0 s |
| B (`eB2`) | 3030–3122 s, 98–180 Hz, 9 manual anchors, 443 pts | 129.39 | 105.8 ± 4.1 | 3128 ± 376 | 3076.6 ± 1.1 | 3.58 | 1.05 | v_in 112.2 / v_out 99.6, d 3390 (note: speed/climb change) | v 63–149, k 2.18–4.43, d 897–10134 m, t ± 9.9 s |

- ΔT between the two CPAs (event-2 window centre minus event-1) is **922.9 s**, with a pairing tolerance of ±10.7 s.
- Neither fit was flagged `implausible`. Event A's v = 141 m/s is close to the 150 m/s plausibility cap.
- The overlays `eA.fit.png` and `eB2.fit.png` show the fitted curve on the bright line through both asymptotes and the CPA.
- The first, un-anchored trace of B (`eB.png`) ran onto noise after about 3100 s. Manual anchors were needed.

Grading-only check, done after the blind run with ADS-B values from `grade_check.py`:
- N22NY (PC-12) passed about 2.77 km horizontally from the answer point at 5,556 m MSL and 136.8 m/s gs. That gives a slant distance of about 6.2 km, consistent with event A (v 140.7, d 6.44 km).
- N93CQ (B350) passed about 3.49 km horizontally at 1,091 m and 102.5 m/s, about 3.65 km slant, consistent with event B (v 105.8, d 3.1–3.4 km).
- The fits are physically right.

### 3.3 ADS-B and funnel
- 4,588 trace files touched the padded box, giving 12,180 track segments (4,164 prop).
- Funnel summed over the 10 time tiles: 278 distinct flight pairs and 30,202 unique candidates after the offset filter (34,182 before de-duplication). No silence filter was used.
- Per tile, event-1 matches covered most of the box: for example tile 10–13 UTC had 695,731 event-1 CPA matches at 243,953 of 273,998 nodes. The k/v/d windows barely restrict anything over a whole day of NYC-area traffic.
- **The true pair survived the funnel** (grading check): 87 candidates pair N22NY (event 1) with N93CQ (event 2). The nearest such grid node is 77 m from the answer, with an implied recording start 0.4 s from the key.

### 3.4 Score (locked two-event, defaults, `--ground-elev 20`): **wrong answer**

`result.json` (runtime 31 min 53 s):

| Field | Value |
|---|---|
| best | **40.657555, −74.080694** (Staten Island/Bayonne area), flights N849CA (aba17b, type unknown) + N63TP (TBM7) |
| best rec_start | 2026-09-08T11:57:29Z |
| **error vs key** | **52,754 m**; recording start off by **−30,001 s (−8 h 20 min)** |
| trace_check (best) | consistent: ratio 1.42 (event A), 0.93 (event B) |
| n_hypotheses / n_consistent | 73 / 25 |
| margin_vs_2nd | 0.012 (weak) |
| robust_z | 1.33 (not significant; > 5 is needed) |
| geometry | crossing 5.7° gives a warning |
| verdict | "STRIP ONLY: tracks cross at only 6 deg …; 5 alternative(s) elsewhere (ambiguous_alternatives); f0 scale for event 1 sits at the ±0.006 limit …; re-run score with a larger --f-rel" |
| 0.9 region | radius 228 m, area 0.099 km², around the wrong point |
| truth inside the error region? | **No** (52.8 km away) |

**Rank of the true pair: 4th of 73 hypotheses.**
- Rank 4 is N22NY + N93CQ at 40.874739, −73.520012: **458 m from the key**, recording start **+1.8 s** from 20:17:30Z.
- Total 17.54 (event A 13.65, event B 3.89) against 18.76 for the best, a score ratio of 0.935. Trace check consistent (ratio 1.33 / 2.51).
- It is listed as the 3rd of the 5 `ambiguous_alternatives`, so the pipeline did surface it, but only as one of 5 alternatives spread 40–80 km apart.
- Ranks 1–3 (N849CA+N63TP, N234FX+C-GKQF, N433TW+N940EM) all pass the trace check and fit event A about equally well (13.4–13.7). They score *higher* on event B (4.6–5.2 against 3.89).
- The true pair's event-B model sits at d_cpa 4,077 m against a fitted 3,128 m (split fit 3,390 m). Its trace-check residual (2.24 Hz robust rms) is the worst of the top 4.
- Likely contributors, not proven:
  - the King Air's speed or climb change during the pass (the split fit shows v_in 112 against v_out 100);
  - QNH left at standard;
  - constant 20 m ground elevation instead of a DEM;
  - no temperature given, so c = 343 m/s.

Pipeline's own grade, by the `verification.md` rubric: margin < 0.05, a strip warning, and 5 alternatives give **Low / Unusable**. The pipeline did not claim a confident location. Its verdict was correctly hedged, but its top-ranked point was wrong by 52.8 km.

### 3.5 Robustness re-run: `score ... --f-rel 0.012` (the verdict's own suggestion)

`result_frel012.json` (runtime 66 min 14 s; the machine was shared):
- **The best point is unchanged**: 40.657789, −74.080181, N849CA + N63TP. Error vs key **52,704 m**, recording start −30,000.5 s.
- margin 0.008, robust_z 2.08, region radius 258 m. Same STRIP ONLY verdict with 5 alternatives. Event 2's f0 scale now sits at the ±1.2 % limit.
- **The true pair is again rank 4**: 40.874730, −73.521370, **358 m from the key**, recording start **+1.1 s**. Score ratio 0.929 to the best; it is the 3rd ambiguous alternative.

No other variants were run: no silence filter, no `--harmonics 1`, no `--lock e1`, no ±2 % c. See BLOCKERS.

### 3.6 Summary against the answer key

The answer key (lat 40.876466, lon −73.524951, start 2026-09-08 20:17:30 UTC, N22NY PC-12 + N93CQ King Air 350) comes from a walkthrough branch and mjshiggins/dopplertrack's docs. It was used only after the blind run.

| Question | Result |
|---|---|
| Events detected (useful) | 2 clear passes, chosen by eye from 61 auto-detections: A at 2155.7 s (f0 112.9 Hz, v 140.7, d 6442 m, k 3.07) and B at 3076.6 / 3078.6 s (f0 129.4 Hz, v 105.8, d 3128 m, k 3.58) |
| Aircraft matched (rank 1) | N849CA + N63TP: **wrong** |
| Best location error | **52.75 km** (default score); 52.70 km (`--f-rel 0.012`) |
| Recording-start error (rank 1) | −30,001 s (wrong pair, 8 h 20 min early) |
| True pair rank | **4th of 73** (default) and 4th of 70 (`--f-rel 0.012`), flagged among `ambiguous_alternatives` |
| True pair as scored | 458 m / 358 m from key; start error +1.8 s / +1.1 s; correct aircraft N22NY (event A) and N93CQ (event B) |
| Pipeline confidence | Verdict STRIP ONLY + 5 alternatives; margin 0.012; robust_z 1.3. By its rubric that is Low/Unusable |
| Truth inside reported region? | **No.** The 0.9 region (radius 228 m) surrounds the wrong rank-1 point. The truth is only among the listed alternatives. |

## 4. Strengths, weaknesses, failure modes observed

**Strengths**
- Correct physics on real data:
  - the emission-time linear model fits both real curves to 0.27 and 1.05 Hz rms;
  - fitted v/d agree with the true aircraft's ADS-B to a few percent (event A) and about 15 % in d (event B; split fit 3.39 km against about 3.65 km);
  - the k = v²/d windowing kept the true pair in the funnel.
- The funnel did not lose the truth: 87 true-pair candidates survived, with the nearest node 77 m and 0.4 s from the key. Its stated design rule ("loose windows, strict scoring") held.
- Scoring, when given the true pair, localises it to 358–458 m and gets the clock to about 1–2 s. If the aircraft identity were settled by other means, the location would be good.
- Honest hedging:
  - the verdict refused to call the answer unique (STRIP ONLY, 5 alternatives, margin 0.012, robust_z 1.3);
  - the true site was in the printed alternatives list;
  - `trace_check`, `ambiguous_alternatives`, `geometry`, `margin` and `robust_z` together give a useful machine-readable confidence.
- Good tooling for an agent in the loop: `plot` zooms, trace PNGs, fit overlays with split fit, `--anchors` for broken traces, rank overlays and heat maps.
- Pure numpy/scipy, readable code, and ingest that reads the adsb.lol format directly.

**Weaknesses and failure modes**
1. **Wrong top answer in busy airspace with only a date.** Over a full day of NYC-area traffic (278 candidate flight pairs), several wrong pairs explain both curves at least as well. Event A scored 13.4–13.8 for many pairs. Event B scored *higher* for wrong pairs (4.6–5.4) than for the true King Air (3.9–4.1), whose pass included a speed or climb change. The brightness score plus a lenient trace check (ratio ≤ 4, or ref + 1 Hz) did not separate them. Margin 0.008–0.012.
2. **Automatic detection is unusable on this clip.** It returned 61 events covering the whole hour because of pervasive tonal content. A human or agent has to pick the passes from plots.
3. **Tracer drift on faint tails.** Event B's tail jumped onto noise and needed 9 hand-read anchors.
4. **Search does not scale to a date-only prior.**
   - The whole-day search used 273,998 corridor nodes (all of the box), because event A's d_max is 15 km, and produced 3.08 M event-1 CPA matches.
   - It ran out of memory after 85 min.
   - Time tiling made it feasible, but it took about 25 min of compute for the night tiles and far longer for daytime tiles on a shared machine.
   - Scoring 30 k candidates is single-threaded Python: 32–66 min.
5. **ADS-B ingest only globs extracted files.** A 3.9 GB split tar has to be extracted or pre-filtered first; there is no tar streaming. 12,180 segments came from 4,588 aircraft: stale flags and the 45 s gap rule fragment tracks. N22NY's track had a 44-min hole and N93CQ was split into 6 segments, though the relevant pieces survived.
6. **No DEM without rasterio.** A constant 20 m elevation was used. QNH and temperature were not supplied (default c = 343 ± 4 %). Each is a plausible contributor to the King Air's 4.1 km model distance against the fitted 3.1–3.4 km.
7. `geometry` (crossing angle 5.7°) is computed for the rank-1 (wrong) pair, so the "STRIP ONLY" wording describes the wrong hypothesis, not the true one.
8. The 0.9 heat-map error region is drawn only around rank 1. It says nothing about the alternatives, so "truth inside region" fails even when the truth is in the alternatives list.

## 5. What a combined effort should take from this project

- **`physics.doppler_linear` / `fit_linear` / `fit_split` / `search_constraints`**:
  - the closed-form emission-time pass model;
  - robust fit with autocorrelation-inflated sigmas;
  - split-speed fit;
  - above all the **wide-v plus tight-k = v²/d windowing**. It kept the true pair alive on real data.
- **`physics.doppler_from_track` + `scoring.CurveModel`**: exact emission-time model curves from real ADS-B tracks. Given the right pair, they localise to about 400 m and about 1 s.
- **`search.cpa_events`**: KD-tree sparse-distance CPA finding with parabolic sub-second tCPA and track-edge rejection. Reuse it, but feed it a pre-narrowed time or space window.
- **`search._pair`**: exact, vectorised (node, time) key pairing for the ΔT constraint between events.
- **`scoring.trace_check` + `rank_consistent` + `ambiguity` + the `_verdict` logic in `afg_cli.py`**: a structured, honest confidence output (margin, robust_z, alternatives, geometry warning, NO CONSISTENT SITE). Worth keeping even though the trace check was too lenient here.
- **`audio.trace_curve` with the shuffled-frame null path and `--anchors`**: a good semi-manual tracer for an agent.
- **`audio.whiten` + `gate_transients`**: produced clean, readable spectrograms on this clip.
- Docs worth reusing: `references/search-and-scoring.md` and `references/verification.md` (the confidence rubric).
- Things to add from the other projects or new work:
  - a stronger discriminator between candidate aircraft pairs: tighter trace-residual scoring, a per-event v and d consistency check against ADS-B gs and slant distance, or likelihood weighting;
  - streaming tar ingest;
  - chunked or parallel search and scoring;
  - error regions reported for every alternative, not just rank 1.

## 6. BLOCKERS

1. **Whole-day search ran out of memory** (`search` with the date-only prior, no `--start/--end`), after 84 min 40 s:
   ```
   File ".../afg/search.py", line 200, in run_search
       ev2 = cpa_events(necef[cand_nodes], R, s2, e2["d_max"] * 1.02, c)
   File ".../afg/search.py", line 54, in cpa_events
       dn = np.where(hn, np.linalg.norm(R.ecef[jn] - nodes[i], axis=1), np.inf)
   numpy._core._exceptions._ArrayMemoryError: Unable to allocate 1.40 GiB for an array with shape (62442829, 3) and data type float64
   ```
   Workaround without code changes: 10 time tiles (3 h each, 30 min overlap) with `--start/--end`, merged with `merge_tiles.py`. The coordinator reported only about 1.8 GB of free RAM on the shared machine, and I saw 0.3–2.8 GB free.
2. **`rasterio` not installed** (`ModuleNotFoundError: No module named 'rasterio'`). No DEM; `--ground-elev 20` was used for search and score.
3. **ADS-B ingest cannot read the split tar.** `adsb-ingest` globs `trace_full_*` on disk only. I wrote a streaming pre-filter (`extract_bbox.py` / `extract_bbox_par.py` in the work dir) that copies unmodified traces touching the box padded by 0.5°. The first serial pass was very slow on the loaded machine (20k traces in about 25 min). It was killed, and a 3-worker version resumed from trace 20,000 (10.5 min).
4. **Runtime on a shared, memory-starved machine.**
   - Daytime tiles took up to about 8 h of wall clock: tile 15 ran 23:53 to 07:48, apparently stalled or the machine slept.
   - Each `score` took 32 min and then 66 min.
   - So these variants were **not obtained**: the silence-filter run (`--rec-duration 3600.18`), `--harmonics 1`, `--lock e1`, c ±2 %, a run with QNH or temperature, and any US-wide or wider-box mode (the project has no built-in US-wide mode; it caps at 3 M nodes and recommends tiling).
5. QNH (METAR) and air temperature were not fetched. Defaults were used: QNH 1013.25 and c = 343 m/s ± 4 %. Geometric altitude was used where present, with N = −32 m.
6. The ICAO type table was downloaded at run time from raw.githubusercontent.com (tar1090-db) by the pipeline itself. It worked, but the pipeline needs network access here. Some aircraft still show type `?` (for example rank-1 N849CA, class unknown).
7. Automatic detection status was `limited` (61 events, tonal recording). Passes had to be picked manually, and event B needed manual `--anchors`.

## Files

- Work dir `~/flyover-data/work/afg/`:
  - spectrogram, detection, traces and fits: `rec.spec.npz`, `rec.png`, `boxes.json`, `boxes.diag.json`, `eA.*`, `eB.*`, `eB2.*`, `zoom*.png`;
  - ADS-B: `adsb_traces/`, `tracks.npz`;
  - search: `tiles/` (per-tile `.npy`, `.stats.json`, `.log`), `cands_tiled.npy`;
  - score: `result.json` (+ `.rank{1,2,3}.*.png`, `.heatmap.png/.csv`), `result_frel012.json`;
  - logs: `*.log`;
  - grading-only script: `grade_check.py`.
- Helper scripts I wrote (data handling only, no pipeline patch): `extract_bbox.py`, `extract_bbox_par.py`, `run_tiles.sh`, `merge_tiles.py`, `grade_check.py`.

