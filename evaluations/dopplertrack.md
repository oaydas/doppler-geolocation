# Evaluation: mjshiggins/dopplertrack on the Oyster Bay recording

- Project: `mjshiggins/dopplertrack` v0.3.0 (MIT), clone at commit `2d899bb`, `~/flyover-data/repos/dopplertrack` (left unmodified; `git status --ignored` clean after every run).
- Work dir: `~/flyover-data/work/dopplertrack/` (venv, logs, every CSV/JSON quoted below).
- Clip: `audio\oyster_bay.webm` (SHA-256 6884324b…6692d verified; Opus, 48 kHz, **stereo**, 3600.2 s).
- ADS-B: the local adsb.lol archive `v2026.09.08-planes-readsb-prod-0` (`.tar.aa` + `.tar.ab`), read in place.
- Prior given to the tool: only the date 2026-09-08. The answer key was used only for grading (`grade.py`) and for one labelled diagnostic (the known-point check).

**Short version.** The README's own recipe reproduces exactly on real data, but only inside a region. Its two hand-windowed fits, run in the shared regional box, rank N22NY (PC-12) + N93CQ (King Air 350) first out of 294 flight pairs. The best 200 m lattice point is **32 m** from the truth, the implied recording start is **+0.3 s** from the key, and the verdict is ambiguous (p = 0.17) from two events, but **located (p = 0.00027)** once the faint third flyover is added as `--extra`. With the extra, the tool matches that flyover to N7681Y. A wider north-east box (815 pairs) gives the same answer: rank 1, 32 m, p = 0.26 from two events and located (p = 0.00077) with the extra. The fully automatic path (`detect` → `search`) does **not** locate the clip: the true pair ranks 13th at 466 m, and 107th with the detected extras. The continent-wide (CONUS) search, which is the project's headline mode, could **not be run on this machine**. Its 6.7 GB in-memory index does not fit in the RAM left over on this shared 15.4 GB box, and the code's fork-only process pool does not work on Windows; both are measured below.

---

## 1. What the project is and how it works

dopplertrack is an open, automatic version of colsto's Doppler-flyover geolocation. It takes the faint propeller blade-pass tones (60–400 Hz) in a recording, models the Doppler curve that every real ADS-B trajectory of the day would produce at every candidate ground point, and keeps the point and flight pair whose modelled curves sit on the measured ridges. Pipeline, with file references (all under `src/dopplertrack/`):

1. **Spectrogram** (`audio.py: load_audio, compute_spectrogram`; `pipeline.make_spectrogram`). ffmpeg decodes any container to **mono float32 at 4 kHz**, so no special input format is needed; stereo is downmixed by `-ac 1`. Then an 8192-point Hann STFT with a 0.25 s hop (0.49 Hz bins), keeping 40–450 Hz, in dB, whitened by subtracting a per-bin running median over 600 s blocks. The result is 840 bins × 14,393 frames for this clip.
2. **Event measurement** (`tracks.py`).
   - `fit_event`: grid search over an ideal straight-pass curve (`doppler.ideal_curve`: f0, v, d_cpa, t_cpa in emission time), then Nelder-Mead, inside a hand-chosen time/frequency window. The CLI default objective is plain brightness.
   - `detect_events`: the same grid search on 240 s windows every 120 s, using a sweep-weighted ridge-contrast objective (`sweep_weights`, `curve_contrast`). It merges local maxima 60 s apart, refines the best 2×top, and flags a `burst` (broadband loudness, e.g. trains).
3. **Day index** (`search.py: DayIndex.build`, `build_segments`; `adsb.py: parse_trace_bytes, AircraftTypes`). readsb `trace_full_*.json` files are parsed, and known jets are dropped using ICAO Doc 8643 engine class (unknown types are kept). Each airborne segment is resampled to 1 Hz in one Earth-centred ENU frame, plus one sample per flight per 10 s bucket for KD-trees.
4. **Pair join** (`search.pair_join`, `lag_range`). Two events heard Δt apart at fitted slant distances d1, d2 mean the two aircraft were within d1max + d2max of each other at emission times Δt + (d1 − d2)/c ± 6 s apart. This runs as a KD-tree sparse-distance join over the 10 s samples, gated by speed (±35 % of the fitted v, +10 % slack).
5. **Lens lattices** (`search._lens_one`, `cpa_to_points`, `_gates`). For each surviving pair, a 1 km coarse lattice is laid within d1max of flight 1's window, then 200 m where it passes loosened gates. Each point gets the exact CPA to both real trajectories (KD-tree nearest sample), with DEM elevation from AWS Terrarium tiles at zoom 9 (`terrain.py`). Gates: distance in 0.4–2.5× the fitted d, speed, and heard-gap ±6 s. The **silence filter** rejects a point if any other prop flight passed within 6 km with its CPA heard between the two events.
6. **Locked scoring** (`score.py: EventWindow.sweep_scores, locked_score, modelled_curve`; `doppler.curve_from_trajectory`). The modelled curve is f/f0 = c/(c + dr/dt), from the real trajectory with emission-time range rate. It is placed on the audio clock so that flight 1's heard CPA lands on event 1, swept over shifts of ±8 s (0.5 s steps) and f0 scales of 0.95–1.05. Event 2 uses the same shift. Score = mean whitened brightness along the curve over the whole fit window (uncovered parts count as 0), per harmonic, summed over the two events.
7. **Extra flyovers** (`search.rescore_with_extra`, `pick_flight`). For the top 200 pairs, each further event is matched at the pair's best point to the best-scoring flight within 12 km at the clock-implied time. It is then scored at every point of that pair with that point's shift, and the score becomes s1 + s2 + s3 + ….
8. **Refine** (`pipeline.refine`). A 50 m grid ±600 m around one result, with zoom-12 DEM and the same extras.
9. **Verdict** (`verdict.py`). From the best row per (icao1, icao2), pairs sharing a flight with the winner are excluded. The remaining "wrong" pairs form the null: an exponential tail is fitted above the k-th best (k = 5 % of the null, clipped to 15–100), with mean excess m, and p = exp(−gap/m), where gap = winner − best wrong pair. The result is located if p < 0.1, ambiguous if p < 0.5, otherwise no match.

The physics is standard (emission-time kinematics, propagation-delayed CPA, slant distance with DEM), and the code is compact (~2,100 lines). It has a synthetic test suite: **48 passed, 3 skipped (Oyster Bay opt-in), 2 xfailed on this machine, in 41 min** (README: about 3 min).

## 2. What I ran

Environment: Windows 11, Intel Core Ultra 7 155H (22 logical CPUs, shared with three other evaluation agents), 15.4 GB RAM, of which typically **0.6–1.3 GB was free** during these runs. Setup: `uv venv` (CPython 3.13.5) with the versions pinned by the repo's `uv.lock` (exported with `uv export --frozen`), then a non-editable `uv pip install --no-deps` of the clone. Threads: never more than about 4–6 of my processes at once (BLAS pinned to 1 thread by the CLI). The README's timings assume 16 threads on a Ryzen 5800X.

Wrappers I wrote (in the work dir; they call the package's own functions, and the package code is not changed):

- `fetch_local.py scan`: `dopplertrack fetch --archive` wants an *extracted* `traces/*/trace_full_*.json` tree, and the default mode re-downloads from GitHub. This wrapper streams the two local tar parts back to back into the package's own `fetch.iter_tar_traces`, so nothing is extracted or downloaded. It applies the same `AircraftTypes.is_prop` jet filter as `pipeline.fetch`, while streaming instead of afterwards, which gives the same set.
- `index_region.py`: loads the saved CONUS traces, reports the CONUS index size, and builds `DayIndex` for the traces touching a box. This is the equivalent of `fetch --bbox`.
- `run_detect.py`: `detect` with an explicit worker count (the CLI uses every core).
- `run_cli.py`: runs the real `dopplertrack.cli.main` after swapping `search._pool_map` at runtime for a **spawn**-context pool. The worker initializer reloads the day index from `--day` and receives the rest of the per-process state. This replaces the fork pool, which cannot run on Windows (see Blockers).
- `grade.py`: post-hoc grading against the key.

Commands (cwd = work dir; `DOPPLERTRACK_CACHE=work\cache`):

```
dopplertrack spectrogram ...\audio\oyster_bay.webm rec.npz                    # 91 s; also oyster_bay_48k_mono.wav -> rec_wav.npz (63 s)
dopplertrack fit rec.npz --window 2090 2200 --band 95 200 --harmonics 2 --out ev1.json   # README windows (chosen by eye by the author)
dopplertrack fit rec.npz --window 3020 3130 --band 95 195 --out ev2.json
dopplertrack fit rec.npz --window 1375 1465 --band 70 105 --harmonics 2 --out ev_faint.json   # experiments.md faint flyover
python run_detect.py rec.npz detected.json 60 300 10 2                           # = detect --band 60 300 --top 10, 2 workers: 4,380 s
python fetch_local.py scan <tar.aa> <tar.ab> --bbox 24 50 -125 -66 --traces traces_conus.npz    # 3,673 s, single process
python index_region.py traces_conus.npz day_box.npz 40.45 41.35 -74.35 -73.05     # shared regional box: 12 s
python index_region.py traces_conus.npz day_ne.npz 39.8 42.2 -76.0 -71.0           # wider box (about 7.6x the area): 30 s
python run_cli.py search rec.npz --events ev1.json ev2.json --day day_box.npz --bbox 40.45 41.35 -74.35 -73.05 \
    --harmonics 2 1 --cands cands_box.npz --extra ev_faint.json --extra-harmonics 2 --workers 4 --out res_box.csv
python run_cli.py refine rec.npz res_box.csv --events ev1.json ev2.json --day day_box.npz --harmonics 2 1 \
    --extra ev_faint.json --extra-harmonics 2 --out fine_box.csv                  # and without --extra -> fine_box_2ev.csv
python run_cli.py search rec.npz --events det1.json det2.json --day day_box.npz --bbox 40.45 41.35 -74.35 -73.05 \
    --harmonics 2 1 --extra det3 det4 det5 det6 det8 det9 det10 --workers 4 --out res_box_det.csv   # fully automatic
python run_cli.py search rec.npz --events ev1.json ev2.json --day day_ne.npz --bbox 39.8 42.2 -76.0 -71.0 \
    --harmonics 2 1 --extra ev_faint.json --extra-harmonics 2 --workers 4 --out res_ne.csv
python run_cli.py search ... --point 40.876466 -73.524951 --workers 1            # known-point diagnostic (uses the key)
```

The fully automatic run took detect's top two events in time order (CPA 2155.6 s and 3068.4 s) as event 1 and 2. Its extras were every other top-10 detection except rank 7 (burst 0.20 > 0.15, i.e. the README's `--max-burst 0.15`).

Measured stage times (4 spawn workers unless noted):

| stage | regional box (README events) | regional box (detect events) | wider NE box | README CONUS claim, 16 threads |
|---|---|---|---|---|
| day-archive read | 3,673 s for the whole day, 1 process (0.9 MB/s, CPU-bound JSON parsing) | — | — | 2.5 min streamed at 20 MB/s |
| index build | 12 s (956 traces, 8.66 M 1 Hz pts) | same | 30 s (2,428 traces, 15.7 M pts) | 30 s (35,427 traces, 149 M pts, 6.2 GB) |
| join | 43 s → 3,019 pairs | 39 s → 8,007 pairs | 55 s → 7,194 pairs | 10 s → 66,637 pairs |
| lens | 77 s → 36,180 pts on 298 pairs | 113 s → 22,508 pts on 463 pairs | 222 s → 131,451 pts on 869 pairs | 71 s → 2.48 M pts on 9,963 pairs |
| scoring | 457 s (12.6 ms/pt wall) | 345 s | 1,251 s (9.5 ms/pt wall) | 16 min (0.39 ms/pt wall) |
| `--extra` on top 200 pairs | 141 s (1 extra) | 201 s (7 extras) | 145 s (1 extra) | 1 s |
| total wall | 769 s | 752 s | 1,738 s | 18 min after the index |

Per point, scoring here is about 32× slower in wall time than the README's machine: about 8× from 16 threads versus 4 spawn workers, and the rest from per-core speed on a CPU contended by other agents (the synthetic test suite also ran about 13× slower than claimed).

## 3. Results on Oyster Bay

### 3a. Audio side (reproduces the docs)

| item | reproduced (this run) | committed / claimed |
|---|---|---|
| spectrogram | 840 bins × 14,393 frames | (not stated) |
| `fit` event 1 (2090–2200 s, h=2) | t_cpa 2155.959 s, f0 112.622 Hz, v 139.90 m/s, d 6,434 m | `oyster_bay_ev1.json`: 2155.959, 112.622, 139.89, 6,433 (Δd 0.08 m) |
| `fit` event 2 (3020–3130 s) | 3073.938 s, 132.403 Hz, 141.20 m/s, 5,921 m | `oyster_bay_ev2.json`: 3073.937, 132.405, 141.20, 5,920 (Δd 0.5 m) |
| `fit` faint event (1375–1465 s, h=2) | 1408.769 s, 80.77 Hz, 40.9 m/s, 747 m | `oyster_bay_ev_faint.json`: identical to < 0.01 |
| webm vs wav input | fits differ by ≤ 0.004 in t/f0/v and ≤ 0.4 m in d | — |
| `detect` top two | CPA 2155.6 s (score 15.72), 3068.4 s (10.00); 3rd 790.1 s (8.24) | README: 2155.6 (15.7), 3068.4 (10.0), 3rd scores 9.0. The committed `oyster_bay_detected.json` has the same top two but different ranks 3–10 (it was made by an older detect) |
| detect's event 2 fit | f0 140.1 Hz, v 79 m/s, d 1,587 m (versus `fit`'s 132.4 / 141 / 5,921) | issue #1: "f0 11 % above what the King Air's trajectory needs". Confirmed; the bias is in v and d too |
| detect rank 6 | CPA 1408.8 s: the faint N7681Y flyover, found automatically | (docs found it by hand) |

### 3b. ADS-B side

The local archive gave 48,464 traces touching CONUS, **35,427 after dropping known jets**, which is exactly the README's "flights that day, CONUS: 35,427". It also gave 121,926 airborne segments and **149.3 M 1 Hz points**, matching the README's "149 million". The shared box has 956 traces.

### 3c. Location results (graded after the run)

| run (blind; prior = date only) | pairs scored | true pair rank | best point of true pair → truth | implied recording start vs key | margin over runner-up | verdict (p) |
|---|---|---|---|---|---|---|
| **Regional box, README fits, 2 events** | 294 | **1** | **32 m** (40.876339, −73.524613) | **+0.3 s** (20:17:30.3) | 16.6 % (runner-up N234FX + C-GKQF, 53 km away) | ambiguous (**0.17**) |
| **Regional box, README fits, + faint extra** | 199 (top 200 rescored) | **1** | **32 m** | +0.3 s | 46.2 % | **located (0.00027)**; extra matched to **N7681Y (PA-30)**, s3 = 7.16 |
| refine 50 m around winner, 2 events | 600 grid pts | — | peak **70 m** (40.875890, −73.524613) | — | — | — |
| refine 50 m, + faint extra | 600 | — | peak **70 m**, same cell | — | — | — |
| Regional box, **fully automatic** (detect events), 2 events | 462 | **13** | 466 m | +3.1 s | winner N234FX + N168JG (BE36), 53 km away; 0.0 % margin | no match (1.0) |
| fully automatic + 7 detected extras | 200 | **107** | 466 m | +3.1 s | winner N2825B + N39HF, 30 km away | ambiguous (0.14), wrong pair |
| Wider NE box (39.8–42.2, −76 to −71), README fits, 2 events | 815 | **1** | **32 m** (same cell) | +0.3 s | 8.2 % (runner-up N433TW + N202TW, both PC-12, 70.7 km away; the README CONUS table has this exact pair at rank 3, score 26.114, matching 26.113 here) | ambiguous (**0.26**) |
| Wider NE box, + faint extra | 187 | **1** | **32 m** | +0.3 s | 30.3 % | **located (0.00077)**, extra again N7681Y |
| **CONUS (README primary mode)** | **not obtained** | — | — | — | — | — (see Blockers) |

Known-point diagnostic (uses the key, so it is not blind): `search --point 40.876466 −73.524951` with the README fits leaves exactly **one** pair, N22NY (a1dfeb, PC-12), heard CPA 20:53:25.8 UTC at 6.09 km, and N93CQ (ace391, B350) at 3.64 km, with score 27.89 and shift −0.5 s. This matches experiments.md (6.1 km, 3.6 km, 20:53:25, score 27.98; the small difference comes from DEM handling, since `--point` does not clamp elevation at 0 and gives −2.7 m). With detect's events the same check returns **zero** pairs, which reproduces the xfail in issue #1. The lattice search still found the true pair 466 m away because the gates pass there.

### 3d. Side by side with the README's claims

| claim (README / experiments.md) | value claimed | reproduced here | comment |
|---|---|---|---|
| flights that day, CONUS | 35,427 | **35,427** | exact |
| 1 Hz positions | 149 M | **149.3 M** | exact |
| rank of true pair, two events | 1 (of 9,669, CONUS) | **1 of 294** (regional box), **1 of 815** (NE box) | CONUS not run |
| rank with `--extra` | 1 | **1** (regional) | |
| best point from truth | 32 m | **32 m** (regional; same lattice point 40.876339, −73.524613; score 28.263 versus the committed 28.2636) | the lens lattice is anchored to flight 1's window, so the same cell appears in both |
| margin over runner-up | 24 % (with extra) / 6.2 % (two events, CONUS) | 46.2 % / 16.6 % (regional); 30.3 % / 8.2 % (NE) | the margin shrinks as the box grows, heading toward the CONUS claim |
| verdict, two events | ambiguous (0.23) | ambiguous (**0.17** regional, **0.26** NE) | consistent: two events never prove it |
| verdict with extra | README table: "located (0.001)"; experiments.md table: 0.0001 | located (**0.00027** regional, **0.00077** NE) | **docs disagree with each other**. Recomputing `verdict()` on the committed `oyster_bay_wide_extra_best_per_pair.csv` gives p = 9.5e-05, so 0.001 in the README is a typo for about 0.0001 |
| extra flyover's flight | N7681Y | **N7681Y** (aa61d2, PA-30) | exact |
| refined 50 m peak | 43 m (older grid search) | 70 m | |
| detect finds both flyovers as its top 2 | yes | **yes** | |
| detect's fits cannot replace `fit` (issue #1) | yes | **yes**: true pair rank 13 → 107 with extras | |
| wall time, 16 threads, after index | 18 min (CONUS) | not obtained (regional 13 min with 4 workers) | |

**Do the docs agree with the answer key?** Yes. experiments.md gives 40.876466, −73.524951, start 20:17:30 UTC, N22NY (PC-12) and N93CQ (King Air 350), identical to the key; `tests/test_oyster_bay.py` hard-codes the same TRUTH and icaos a1dfeb/ace391, which the trace metadata confirms are N22NY/PC12 and N93CQ/B350. The only discrepancy is the README's p = 0.001 against 0.0001 in experiments.md (see above). Note also that the README's "rank 1 / 32 m" is a CONUS result, while the 4.9 % / 123 m / 43 m numbers in experiments.md come from the older regional grid search.

## 4. Strengths, weaknesses, failure modes observed

Strengths
- **Exactly reproducible.** Fits match the committed JSON to well under 1 m in d; flight counts and the winning lattice point and score match the docs.
- **Real trajectories throughout.** Ranking uses emission-time Doppler from real ADS-B tracks; the ideal-curve fit only seeds gates. With the hand-windowed fits the recording start falls out to **0.3 s** and the location to 32 m (70 m on the refine grid).
- **The pair join with lens lattices scales**: 3,019 joined pairs became 298 pairs with candidates in about 2 minutes on 4 workers. The silence filter and the heard-gap lock are strong discriminators: at the true point exactly one pair survives.
- **The verdict is honest.** It said "ambiguous" for two correct events and "located" only once the independent third flyover agreed. The extra event independently picked the right third aircraft (N7681Y).
- **Clean data path.** Data comes straight from the adsb.lol archive, with free terrain tiles and Doc 8643 engine classes.

Weaknesses and failure modes
- **Fully automatic mode does not work on this clip** (issue #1 confirmed). detect's King Air fit is biased (v 79 versus 141 m/s, d 1.6 versus 5.9 km, f0 +6 %), so the true pair falls to rank 13 at 466 m. Adding all burst-free detections as extras buries it at rank 107, because each extra is matched to the brightest nearby flight at every wrong point. That inflates wrong pairs. The railcam write-up describes the same mechanism.
- **The best results depend on hand-chosen fit windows and bands** (2090–2200 s at 95–200 Hz, and so on). The windows are not answer-derived, but they are a human step.
- **Platform and resources.**
  - Fork-only pool (Windows-incompatible).
  - Non-atomic tile rename races on Windows.
  - All-cores `detect` with no `--workers` option.
  - A CONUS index held entirely in RAM (6.7 GB, plus the traces while building, plus one copy per worker without fork).
  - Single-process tar parsing at 0.9 MB/s here.
- **Margins are scale-dependent**: 16.6 % in a box versus 6.2 % claimed for CONUS. The p-value needs a large null to mean much: in the box, k = 15 of 291 wrong pairs.
- **Single-curve scoring.** It scores one harmonic set, with no harmonic-comb or ridge-continuity constraint, and radial velocity comes from differentiated positions (the docs' own railcam failure).
- **Gates seeded by the ideal fit** (±35 % v, 0.4–2.5× d) can drop the truth on non-straight or faint passes (documented for the faint pass; seen here for detect's event 2 at the exact point).

## 5. What a combined effort should take from this project

1. **The flight-pair join with lens lattices** (`search.pair_join`, `_lens_one`). This is the right way to drop the hand-drawn box: KD-tree join on 10 s samples gated by heard-gap and distance, then exact CPA only where both annuli overlap.
2. **Locked multi-event scoring on one clock** (`locked_score`, `rescore_with_extra`). The time shift is fitted once and every other event is placed by geometry, which yields the recording start time (±0.3 s here) as a by-product.
3. **The null-distribution verdict** (`verdict.py`). It is cheap, it uses the wrong pairs the search already scored, and on this clip it behaved correctly (two events ambiguous, three located). Keep the caveat that p < 0.1 is weak and that the extras need independent clocks.
4. **The silence filter and the emission-time / propagation-delay physics** (`doppler.curve_from_trajectory`, `_lens_one`'s silence step).
5. **The `--point` known-location check** as a regression test and debugging tool.
6. What to fix rather than copy:
   - Make event measurement trajectory-driven (detect's ideal-curve fits are not search-grade).
   - Add per-extra clock offsets and penalise "flight shopping" by extras.
   - Score the harmonic comb.
   - Use a spawn-safe or shared-memory pool and a memory-mapped or float32 day index so CONUS fits on a laptop.
   - Add a parallel tar reader.

## 6. BLOCKERS

1. **CONUS search not obtained (memory).** `index_region.py` on the 35,427 CONUS prop traces reports: `CONUS (all 35427 traces): ~121926 airborne segments, ~149.3 M 1 Hz points -> DayIndex ~6.7 GB in memory (plus the Segment views and the traces themselves while building)`. During the runs the machine showed `total GB: 15.4 free GB: 1; ... commit free GB: 7.3` (other agents running). `DayIndex.build` concatenates all segments (a second full copy) on top of the loaded traces. Without fork, each pool worker also needs its own copy of the index, about 6.7 GB per worker. I therefore did not attempt the CONUS build; a single-process attempt would have paged or failed and disrupted the sibling agents.
2. **CONUS search not obtained (time).** Measured scoring is 9.5–12.6 ms per candidate wall with 4 workers here (NE box and regional box). The README's 2,479,072 CONUS candidates would then take about **6.5–8.7 h** of scoring alone with 4 workers, and about 30 h+ with `--workers 1`, which is the only option without a working pool. The lens stage would add about 66,637 pairs × 15–30 ms ≈ 20–35 min. This is far beyond "a few hours" on this shared machine. Instead I ran the shared regional box and a wider (about 7.6× area) north-east box.
3. **Fork-only process pool.** Any `search`/`refine` with `--workers > 1` (and the default, which is all cores on non-macOS) fails on Windows. `search._pool_map` calls `multiprocessing.get_context("fork")`, and on Windows that raises `ValueError: cannot find context for 'fork'`. Worked around without editing the package: `run_cli.py` swaps in a spawn pool at runtime.
4. **Terrain cache race on Windows** (hit on the first regional run, which aborted after the join):
   `PermissionError: [WinError None] Access is denied: '...\cache\terrarium\9\150_192.png.25552.part' -> '...\cache\terrarium\9\150_192.png'`, raised from `terrain.Terrain._download`'s `os.replace` when two workers fetch the same tile. Worked around by prefetching all zoom-9 tiles for the region (padded about 0.5°) in one process before searching.
5. **`fetch --archive` expects an extracted tree** (`traces/*/trace_full_*.json`), and the default mode re-streams 4 GB from GitHub. Not a hard failure; worked around with `fetch_local.py`, which streams the local `.tar.aa` + `.tar.ab` through the package's own `iter_tar_traces`. It is slow here: 3,673 s for the whole day, single-process, CPU-bound.
6. **`detect` has no worker option.** The CLI uses `ProcessPoolExecutor(None)`, i.e. all 22 cores. I ran it through `run_detect.py` with 2 workers: 4,380 s.
7. **Network fetches made by the tool itself** (both succeeded; noted for reproducibility): the Doc 8643 CSV from opensky-network.org (cached in `work\cache`) and AWS Terrarium tiles at zoom 9 and 12.
