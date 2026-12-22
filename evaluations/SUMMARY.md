# Oyster Bay evaluation: summary of all four projects

Test clip: `audio/oyster_bay.webm`, colsto's 60-minute "Unknown location - raw audio", recorded 2026-09-08.
SHA-256 was checked against `audio/README.md`.
Flight data: the real adsb.lol archive for 2026-09-08 (`v2026.09.08-planes-readsb-prod-0`, 2 tar parts, 3.87 GB, 79,049 aircraft).
Nothing in this file is simulated. Every number comes from a run on the real clip and the real archive, and comes from
the per-project reports linked below. Numbers quoted from a project's own README are marked "claimed".

**Answer key** (used only to grade, never fed in): 40.876466, -73.524951. Recording start 20:17:30 UTC.
Event 1 = N22NY (Pilatus PC-12), event 2 = N93CQ (King Air 350). The key comes from colsto's video, as recorded in the
walkthrough branch and in dopplertrack's docs; the dopplertrack evaluator checked that the two agree.
At the true spot, ADS-B gives event 1 = 136.8 m/s at 6,117 m, and event 2 = 103.5 m/s at 3,647 m.

**Prior given to every project:** the date only. The two tools that require a box got the same one:
lat 40.45-41.35, lon -74.35 to -73.05 (about 100 x 110 km; it contains the answer but is not centred on it).

**Machine:** Windows 11, Core Ultra 7 155H, 15.4 GB RAM. Usually only 0.6-1.9 GB of RAM was free. The four
evaluations ran at the same time, and the PC slept from about 00:06 to 07:43. Wall times are therefore 10-30x the
README claims, and should be compared with each other rather than with the READMEs.

Per-project reports:
- [flyover-locate.md](flyover-locate.md)
- [dopplertrack.md](dopplertrack.md)
- [walkthrough-oyster-bay.md](walkthrough-oyster-bay.md)
- [audio-flyover-geolocation.md](audio-flyover-geolocation.md)

---

## 1. Results at a glance

| Project (run) | Search area | True pair rank | Error vs answer | Start-time error | Own verdict | Total time |
|---|---|---|---|---|---|---|
| **dopplertrack**: README fit windows, box, + faint 3rd fly-over | box | **1 / 199** | **32 m** | +0.3 s | **located, p = 0.00027** | ≈ 2.5 h (≈ 76 min without automatic detection) |
| dopplertrack: README windows, box, 2 events | box | 1 / 294 | 32 m | +0.3 s | ambiguous, p = 0.17 | (same run) |
| dopplertrack: fully automatic (`detect` events) | box | 13 / 462 | 466 m (wrong pair won) | +3.1 s | no match | (same run) |
| **Walkthrough**: real-audio curves (variant B, end to end) | **whole US** | **1 / 1,807, sole survivor** | **123 m** | -0.1 s | located (1 survivor) | ≈ 1.6 h on top of steps 1-2 |
| Walkthrough: real-audio curves (variant A, published pairs) | whole US | 1 / 1,640, sole survivor | 112 m | -0.3 s | located (1 survivor) | ≈ 1.6 h on top of steps 1-2 |
| Walkthrough: as published (stand-in curves) | whole US | 248 / 1,640 | 1,078 m (1 of 16 survivors) | +1.0 s | ambiguous | ≈ 2.1 h |
| **flyover-locate (flyloc)** | box | **1 / 107** | **354 m** | -2.4 / +2.9 s | none (score margin 5.00 vs 4.05) | ≈ 70 min |
| **audio-flyover-geolocation** | box | 4 / 73 (wrong pair N849CA + N63TP won) | **52.75 km (wrong)**; true pair's point 458 m | best: 8 h 20 min early; true pair +1.8 s | STRIP ONLY, 5 alternatives, margin 0.012 (Low/Unusable by its own rubric); truth not in its 228 m region | ≈ 5 h of compute (85 min lost to a crash) |
| audio-flyover-geolocation, re-run with `--f-rel 0.012` (its own suggestion) | box | 4 / 73 | 52.70 km (wrong); true pair 358 m | true pair +1.1 s | same | +66 min |

---

## 2. Inputs each project was given

| Project | Audio input | Search setup | Fly-over measurements used (time heard at closest approach, f0, speed v, distance d) | Human input needed |
|---|---|---|---|---|
| flyloc | 48 kHz mono WAV | box (extract box padded 0.12° per side) | **A:** 2155.70 s, 112.84 Hz, measured v 139.2 m/s, d 6,333 m; ranges given: v 115-165, d 3,000-10,000. **B:** 3076.31 s, 129.55 Hz, measured v 109.5 m/s, d 3,415 m; ranges given: v 80-130, d 1,200-5,500 | Evaluator picked both fly-overs from its own spectrograms, chose windows and bands, and set the speed/distance ranges (hard cut-offs) |
| dopplertrack | webm (decoded to 4 kHz mono internally) | box; also a wider north-east box | **ev1:** 2155.96 s, 112.62 Hz, v 139.9 m/s, d 6,434 m. **ev2:** 3073.94 s, 132.40 Hz, v **141.2** m/s, d **5,921** m (true: 103.5 m/s, 3,647 m). **faint extra:** 1408.77 s, 80.77 Hz | Fit windows and bands copied from its README (e.g. 2090-2200 s, 95-200 Hz). The automatic run used `detect`'s top two (2155.6 s, 3068.4 s) and failed |
| Walkthrough (published) | none: stand-in straight-line curves copied from dopplertrack's `docs/results/oyster_bay_ev*.json` | whole continental US | the dopplertrack ev1 / ev2 / faint values above | none beyond the stand-ins |
| Walkthrough (real audio) | 48 kHz WAV, traced with afg `trace` / `fit` | whole continental US | **ev1:** 2156.0 s, 112.6 Hz, v 141.3 m/s, d 6,513 m. **ev2 (anchored re-trace):** 3076.63 s, 129.3 Hz, v 105.3 m/s, d 3,064 m. **Hold-out:** faint event at 1410.2 s | One hand-anchored re-trace of ev2. Rules were pre-registered before scoring. The evaluator already knew the answer key |
| audio-flyover-geolocation | 48 kHz mono WAV | box. Constant 20 m ground height (no `rasterio`, so no terrain model). Geoid -32 m | **eA:** 2155.71 s, 112.86 Hz, v 140.7 m/s, d 6,442 m. **eB2 (anchored re-trace):** 3076.62 s, 129.39 Hz, v 105.8 m/s, d 3,128 m | Evaluator chose both curves by eye (as `SKILL.md` instructs) and re-traced B with hand anchors |

Every pipeline found the two fly-overs at about 2,156 s and 3,074-3,077 s, which is correct. The differences are in how
well fly-over 2's speed and distance are recovered. Its tail drops out after about 3,097 s, and traces there drift onto
a flat line near 110 Hz.

---

## 3. Outputs

| Project | What it outputs | Oyster Bay output |
|---|---|---|
| flyloc | Ranked list of (location, flight pair, score, per-event time shift), plus overlay plots | #1 at 40.87368, -73.52697: N22NY + N93CQ, score 5.000 (A 3.63, B 1.37). Runner-up 64.7 km away (score 4.046). No recording start printed; it was derived from the output |
| dopplertrack | Ranked pairs CSV, best lattice point, recording start, margin, null-distribution verdict (p) | 40.876339, -73.524613 (32 m off). Start 20:17:30.3. Extra fly-over matched to N7681Y (PA-30). Verdict located (p 0.00027) with the extra |
| Walkthrough | `ranked.json` (pairs by RMS Hz misfit), step-4 survivor list with hold-out result | Real audio: single survivor at 40.8760, -73.5263 (variant B), RMS 0.64 Hz vs 0.94 Hz for the runner-up |
| audio-flyover-geolocation | Location, error region (0.9 heat-map), recording start, verdict (`unique` / `AMBIGUOUS` / `DEGENERATE` / `STRIP ONLY` / `NO CONSISTENT SITE`) | Best: 40.6576, -74.0807 (N849CA + N63TP), score 18.76, verdict STRIP ONLY (tracks cross at 6°), 5 ambiguous alternatives, one of which is the truth. 30,202 unique candidates scored; true pair rank 4 |

---

## 4. Where the time went

### flyover-locate (flyloc): ≈ 70 min (4,229 s)
| Step | Time | Share |
|---|---|---|
| Extract box from the archive (4 workers) | 724 s | 17 % |
| Overview spectrograms + `measure` ×2 | ~1.5 min | 2 % |
| Stage A: grid x flight closest-approach table, 2,549 candidates | 371 s | 9 % |
| Stage B pass 1: score 107 pairs | 363 s | 9 % |
| **Refine, top 5 pairs only (4 workers)** | **2,679 s** | **63 %** |

The stock refine (default 300 pairs, single-threaded) was projected at about **14 h** and was stopped.

### dopplertrack: ≈ 2.5 h (8,925 s)
| Step | Time | Share |
|---|---|---|
| Spectrogram | 91 s | 1 % |
| **Automatic `detect` (2 workers)** | **4,380 s** | **49 %** |
| **Read the whole day's archive (1 process, 0.9 MB/s)** | **3,673 s** | **41 %** |
| Build regional index | 12 s | 0 % |
| Search in box: join 43 s, lens 77 s, scoring 457 s, extra 141 s | 769 s | 9 % |

The successful hand-windowed run does not need `detect`, so it takes about 76 min.
Claimed: 2.5 min archive read and 18 min US-wide search on 16 threads.

### Walkthrough, published (stand-in curves): ≈ 2.1 h (7,690 s)
| Step | Time | Share | Claimed |
|---|---|---|---|
| Step 1: extract US flights | 2,272 s | 30 % | 4 min |
| Step 2: flight-first pair search | 435 s (347 s of it resampling) | 6 % | 37 s |
| **Step 3: exact fit per pair (1 core, ~2.6 s/pair)** | **4,300 s** | **56 %** | 4.5 min |
| Step 4: quiet and hold-out checks | 683 s | 9 % | 1 min |

### Walkthrough, real audio (variant A, reusing steps 1-2): ≈ 1.6 h
| Step | Time | Share |
|---|---|---|
| afg spectrogram + 3 traces + 3 fits + ev2 re-trace | ~17 min | 18 % |
| **Step 3: exact fit (1,640 pairs)** | **4,168 s** | **72 %** |
| Step 4 | 551 s | 10 % |

Variant B also re-ran step 2 (522 s). Its step 3 shows 30,682 s of wall time, but the PC slept for most of it
(about 1 h of compute).

### audio-flyover-geolocation: ≈ 3.3 h (≈ 11,900 s), plus a 66 min re-run
| Step | Time | Share | Note |
|---|---|---|---|
| Spectrogram + detect | 242 s | 2 % | detect returned 61 events tiling the hour (no help) |
| Pull box traces from the tar (evaluator's own pre-filter; ingest only reads extracted files) | ~2,130 s | 18 % | |
| `adsb-ingest` | 387 s | 3 % | |
| **First `search` (whole day)** | **5,080 s, then crashed** | **43 %** | MemoryError allocating 1.40 GiB: wasted time |
| `search` re-run in 3 h time chunks (2 lanes) | ≈ 2,100 s of compute | 18 % | approximate: 2 chunks straddled the overnight sleep |
| `score` (30,202 candidates) | ≈ 1,920 s | 16 % | |
| Re-run of `score` with `--f-rel 0.012` | ≈ 3,960 s | (extra) | same wrong answer |

**Pattern:** in every project most of the time goes into one of two things. Either reading the 3.9 GB archive
(single-process JSON parsing), or the exact per-pair or per-cell fit/refine (single-threaded). The pair search itself
is cheap: 7 min for the whole US in the walkthrough, and 13 min in the box for dopplertrack.

---

## 5. Overall scoring

The rubric below is my judgement, not a measurement. It combines the measured results above, 0-5 per criterion.
Each project is graded on its best configuration, with its failures shown in the notes.

| Criterion | dopplertrack | Walkthrough (real audio) | flyloc | audio-flyover-geolocation |
|---|---|---|---|---|
| Location accuracy (≤50 m = 5, ≤150 = 4, ≤400 = 3, ≤1 km = 2) | 5 (32 m) | 4 (112-123 m) | 3 (354 m) | 0 (52.8 km, wrong pair) |
| Right aircraft (rank 1 = 5, top 10 = 3) | 5 | 5 | 5 | 3 (rank 4) |
| Automation (works with no hand input = 5) | 2 (automatic mode fails; needs README windows) | 3 (one hand anchor; evaluator not blind) | 1 (everything hand-picked) | 2 (curves picked by eye, one anchored) |
| Search scope shown here (US-wide = 5, box = 2) | 2 (US-wide blocked by RAM) | 5 | 2 (box required) | 2 (box required) |
| Honest confidence (calibrated = 5) | 5 (null-distribution p-value) | 4 (survivor count, pre-registered hold-out) | 1 (margin only) | 3 (flagged itself Low/Unusable and listed the truth as an alternative, but truth outside its error region) |
| Runtime on this PC (< 1 h = 5, < 2 h = 4, < 3 h = 3, > 3 h = 1) | 3 | 3 | 4 | 1 |
| **Total / 30** | **22** | **24** | **16** | **11** |

Notes:
- The walkthrough is not standalone. It uses flyloc's track code and afg's tracer and fitter, so its score partly
  credits those two.
- dopplertrack's ev2 fit is badly off (141 m/s at 5.9 km against the true 103.5 m/s at 3.6 km), yet it still ranks
  the true pair first. Its scoring reads the spectrogram along the modelled curve instead of trusting the fit.

---

## 6. Blockers (all runs)

1. **The PC slept overnight** (about 00:06-07:43). This paused the afg search and score and the walkthrough variant B,
   and made their wall times meaningless. Fixed for now with an app keep-awake hold.
2. **RAM.** Only 0.6-1.9 GB of the 15.4 GB was free.
   - dopplertrack US-wide needs about 6.7 GB, so it was **not run**. Its projected scoring time is 6.5-8.7 h on 4 workers.
   - afg `search` crashed: `numpy._core._exceptions._ArrayMemoryError: Unable to allocate 1.40 GiB for an array with shape (62442829, 3)`.
   - Walkthrough step 3: `_ArrayMemoryError: Unable to allocate 3.57 GiB ... (479525400,)` when run alongside other jobs.
3. **Windows incompatibilities** (worked around outside the repos):
   - dopplertrack's pool is fork-only: `ValueError: cannot find context for 'fork'`.
   - dopplertrack has a terrain-tile rename race: `PermissionError: [WinError None] Access is denied: ...150_192.png.25552.part -> ...150_192.png`.
   - Walkthrough `step1_extract.py` has no `__main__` guard, so it hits `BrokenProcessPool`.
4. **Uncontrolled parallelism:**
   - flyloc `extract` and walkthrough step 1 default to 21 processes.
   - dopplertrack `detect` uses every core.
   - flyloc's refine is single-threaded and projected at about 14 h.
5. **Missing pieces:**
   - `rasterio` is not installed, so afg used a constant 20 m ground height.
   - afg `adsb-ingest` cannot read the split tar directly.
   - dopplertrack `fetch --archive` needs an extracted tree.
6. **Blindness caveats:**
   - flyloc's `cli.py` docstring contains this clip's event values (the evaluator says it measured independently).
   - The walkthrough evaluator knew the answer key while it hand-anchored ev2.
   - dopplertrack's best run reuses its README's hand-chosen windows.

---

## 7. Second batch: six more tools, whole continental US from the date only (in progress)

The test is stricter than for the first batch:
- No search box and no region hint, only the date 2026-09-08.
- Every tool reads the same unmodified traces of the 48,496 aircraft seen over the continental US that day.
- A regional-box run is allowed only afterwards, labelled as secondary.
- Heavy steps were limited to two at a time, because this laptop had only 1-2 GB of RAM free.

| Tool | What it is | Status | Result on Oyster Bay | Report |
|---|---|---|---|---|
| **echolocate** (codyps, Rust/Wasm) | Grid search with a "coherent" ridge tracker | done | **Failed US-wide.** It needs 94.9 M grid cells against a 100k cap; tiling covered 0.14 % of the US in 70 min, and the truth tile was never reached. Projected ~450 CPU-days. The repo ships this clip's flight data. | [echolocate.md](echolocate.md) |
| **DOPPLERGEIST** (1337isnot1337, Python, source-available) | Automatic discovery, then a national tiled search | done | **No location in any run.** Automatic US-wide stopped before searching (both true fly-overs failed its event check). Hand-assisted US-wide covered 22.5 % in 57 min. The regional box reached ~31 % in 57 min. Busy areas alone would take ~58 h. The repo was developed on this clip. | [dopplergeist.md](dopplergeist.md) |
| **flyover-scrub** (lizTheDeveloper, Python, MIT) | Countermeasure that removes Doppler tones, plus an attack scorer | done | **Attack:** the US-wide wrapper missed (~1,100 km; its coarse gate dropped the true pair), and the corrected run got no slot. Given the answer, the scorer fits the true pair at 112 m. **Defence:** scrubbing removes the evidence (119 ridges become 1), at about -9.4 dB in 60-500 Hz. **Codecs:** AAC 64k, Opus 32k and MP3 128k leave the curves traceable. | [flyover-scrub.md](flyover-scrub.md) |
| **hermes plugin** (mojomast, Python, MIT) | Agent plugin: tone detector, then a regional locate with an evaluation harness | not finished (US-wide tiles) | Its test set does not include Oyster Bay, so this is a blind test. The draft so far says whole-US tiling does not fit the time budget. The run was not finished, so there are no US-wide numbers. | [hermes-doppler.md](hermes-doppler.md) (draft) |
| **dopplerprint** (Hexay, Rust, MIT, optional CUDA) | Fits each fly-over's Doppler curve, looks up the ADS-B flights at that time, and searches the ground for the point that heard all of them; outputs a likelihood heat map. Its README says it works when the start time is known within minutes and the area within a few km, US only. Best performer in the AircraftWitness study (4 of 24 new places within 1 km; 8 % within 1 km on GPS-timed clips). | not finished (US-wide locate, CPU only: no NVIDIA GPU here) | Built from source (38.5 min); fly-over discovery on the real clip done. No result was recorded. | none |
| **AircraftWitness** (nyu-kr) | Benchmark dataset (11,647 labelled recordings in v1), scorer, and a reference locator built on an older dopplerprint | not finished (US-wide cell search) | Front end kept 49 candidate passes (spectrogram 7 s, re-trace 77 s). No result was recorded. | none |

**Pattern:** every grid- or tile-based tool breaks down at whole-US scale, from cell caps, CPU-days of search, or event checks that reject real fly-overs. The only approach that has located this clip from the whole US is flight-pair-first (the walkthrough pipeline). Automatic tracking of fly-over 2's faint tail remains the common weak point.
