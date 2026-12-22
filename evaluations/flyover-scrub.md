# flyover-scrub on Oyster Bay (whole continental US, date only)

Evaluator: flyover-scrub agent, batch 2. Work dir: `~/flyover-data/work/flyover-scrub/`.
Repo: https://github.com/lizTheDeveloper/flyover-scrub, commit `ebeda9fa19d04035a90e20981cc40b1305e60cec` (2026-11-10),
cloned with `--depth 1` to `~/flyover-data/repos/flyover-scrub`. Licence: **MIT**, so running and evaluating it is allowed.

**Bottom line.**
- **Attack:** the tool has no locator, so I wrapped its trace-fit scorer in a three-stage whole-CONUS search. The one complete
  US-wide run lost the true pair at my coarse stage-1 gate (the gate was my wrapper's fault, not the tool's). Its top pick was
  N846UA + C-FCQD near Chicago, about 1,100 km off. The corrected re-run never got a heavy-job slot (more than 3 h queued), so
  the true pair rank on a whole-US run is **not obtained**.
- **Oracle check (grading only):** given the true pair and the true spot, the tool's own joint fit is 13.8 cents. Its best fit
  lands 112 m from the key with 0 s start error. The best false pair it scored was 38.7 cents.
- **Defence:** the scrubber removes both Doppler curves completely. Ridge detection goes from 119 ridges to 1 over the hour,
  and the oracle fit becomes chance-like (108.7 cents). The cost is about 9 dB of level lost in 60-500 Hz on this clip.
- **Codecs:** AAC 64k, Opus 32k and MP3 128k leave the curves fully traceable. In the oracle fit they give 112 m, 180 m and
  112 m.

I saw the answer key in the shared brief before I measured anything, because the brief contains it. I did not use it as input,
and I chose the event windows from the tool's own `detect_ridges` output and a spectrogram I read by hand. Even so, that
choice may have been biased by knowing the key. The repo ships no Oyster Bay data (`grep -ri oyster` found nothing).

---

## 1. What it is and how it works

flyover-scrub is mainly a **countermeasure**: it removes aircraft Doppler lines from audio and video. It also ships two
attack implementations so that the defence can be measured.

- `src/flyover_scrub/physics.py`: the Doppler factor uses emission-time geometry, `received_doppler()`. It also has
  `smooth_track()`, which fits a smoothing spline to ADS-B positions, and `make_track()`, which builds synthetic straight
  tracks.
- `src/flyover_scrub/attack.py`: the "reference attack scorer", a brightness scorer. It builds a whitened 1 s-window
  spectrogram, sums the whitened energy under the modelled curve over 3 harmonics, and sweeps f0 and the clock offset
  (±4 s). With several tracks the offset is locked between them. `locate()` runs a coarse grid then a fine grid in a
  10 x 10 km box around a given centre.
- `src/flyover_scrub/trace.py`: the trace-and-fit replication of colsto's method. The README says it is the stronger of the
  two on real clips.
  - `trace_ridge()` follows one line in a whitened 2 s-window spectrogram, inside a hand-given t/f band.
  - `fit_candidates()` solves f0 in closed form and scores the RMS residual in cents over a ±8 s offset sweep.
  - `locate_trace()` runs a 200 m coarse grid then a 25 m fine grid in a box.
  - `reversal_ratio()` is a chance check that fits the time-reversed ridge.
- `src/flyover_scrub/audit.py`: `flyover-audit`. It **requires the true location** and attacks in a box around it, by design
  ("not a tool for locating recordings you did not make"). There is no bulk or historical ADS-B download.
- `src/flyover_scrub/scrub.py`: the defence. Each STFT bin in 20-2000 Hz (0.25 s window) is handled as follows:
  - Background bins below 12 dB over the local floor are re-synthesised as random-phase noise.
  - Long, slowly gliding ridges (`ridge_db` 4 dB, ≥1.5 s) are replaced with floor-level noise.
  - Other foreground is kept.

  It also has `detect_ridges()`, a reporting detector for ridges ≥20 s long, ≥8 dB, with ≥1% glide.
- `src/flyover_scrub/enf.py`: a mains-hum (ENF) detector.
- `research/`: the replication write-up, `scripts/ladder.sh` (the codec ladder, which calls `trace_attack_research.py`), and
  `data/codec_ladder_attack.csv`.

**No search beyond a 10 km box exists.** Every attack entry point, in `audit.py`, `run_poc.py` and
`trace_attack_research.py`, centres the box on the true GPS fix (`run_poc` adds a random offset of up to ±2 km). It needs the
recording start time, ±8 s. So whole-US search from the date only is outside the tool's design. I built the wrapper below
around the tool's own functions.

## 2. Inputs and exactly what I ran

**Audio.** I resampled `oyster_bay_48k_mono.wav` to 16 kHz float with ffmpeg, which is the tool's own analysis rate. Output:
`aud/orig16k.wav`.

**Blind event finding.** `detect.py` ran the tool's `detect_ridges()` and an overview `whitened_spectrogram()`. It used
300 s chunks with 60 s overlap, because the tool holds the full STFT in RAM.
- Result: 119 ridges over the hour, in `out_orig_ridges.json` and `overview_orig.png`.
- My rule for aircraft-like events was falling, ≥13 dB, ≥40 s and ≤-3% glide. Four clusters passed: ~485-529 s, ~2089-2205 s,
  ~2697-2746 s and ~2945-3030 s.
- Zoomed spectrograms (`zoom_events.png`, `zoom_BD.png`) show two clean S-shaped Doppler curves: **B** (2090-2236 s,
  177 → 84 Hz) and **D** (3036-3122 s, 174 → 103 Hz).
- The other two were faint or staircase-shaped. With the tool's tracer, A gave 38 frames and an unconstrained fit (best
  200 m/s, any D). C was not used.

**Hand input (trace boxes).** The tool's `trace_ridge` follows from the strongest point. It jumped onto steady lines that the
curves cross (the first attempt on B traced 138 → 119 Hz). So I traced each curve in several hand-read boxes and concatenated
them, using `min_strength=1.5` instead of the default 2.5. This is the manual input the tool expects (`--trace T_LO,T_HI,F_LO,F_HI`).
- B: 4 boxes, which gave 456 frames.
- D: 6 boxes, which gave 181 frames.
- Boxes are in `events_orig_in.json` and `events_orig_D.json`; the traces are in `ridges_orig.png`.

**Straight-pass prefit (my wrapper, using the tool's scorer).** `events.py` and `valley.py` run `fit_candidates()` against a
straight, level `make_track()` pass. They sweep speed v in 1 m/s steps and use a golden-section search over the closest slant
range D.

| Event | Best fit | Speeds within 1.5x of the best cost |
|---|---|---|
| B | 5.9 cents at v = 141 m/s, D = 6,487 m | 136-147 m/s |
| D | 21.7 cents at v = 114 m/s, D = 3,858 m | 92-183 m/s (a much noisier fit) |

**Whole-CONUS search (my wrapper).** I wrote `stage1.py` / `stage1v.py`, `pair2.py` (or `stage3.py`'s pairing) and
`stage3.py`.

1. **Stage 1, screen.** Every aircraft in `adsb_conus/traces` (48,496 files, 42,608 with airborne data) is sampled every 15 s
   over its whole day: 24.9 M samples. Each sample is a hypothesis: "the emission closest approach happened here, at slant D,
   on the left or right side". Its cost is the straight-pass cost at the aircraft's ADS-B ground speed. Its start time is
   T0 = t_c − TC(v, D), which must fall on 2026-09-08 UTC. There is no box or region prior.
2. **Stage 2, pairing.** A B hypothesis and a D hypothesis from different aircraft pair up when their start times agree within
   25 s and their positions within 3.5 km. Pairs are ranked by normalised screen cost.
3. **Stage 3, tool scoring.** For the top K aircraft pairs, both real tracks are smoothed with `smooth_track` in local ENU.
   Both ridges are scored with `fit_candidates()` (offsets ±12 s) on the tool's `grid()`: a 250 m coarse grid over ±3 km, then
   50 m refinement around the 8 best cells. The joint score is the frame-weighted RMS of the two residuals in cents, and the
   two best clock offsets must agree within 1.5 s (a shared clock).

Run 1 used a coarse (v, D) grid gate: 51 speeds x 41 log-spaced D. Its cap was 1.5 x min or min + 3 cents, applied at fixed
D values.

## 3. Results on Oyster Bay

### 3a. Attack, whole CONUS from the date only (run 1: the one complete run)

- **Stage 1:** whole CONUS, 48,496 trace files, 24.9 M 15-s samples. Event B kept 278,178 hypotheses on 14,056 aircraft.
  Event D kept 423,663 pair-compatible hypotheses on 11,545 aircraft.
- **Stage 2:** 197,146 compatible hypothesis pairs, giving 32,330 aircraft pairs.
- **Stage 3:** I tool-scored the top 10 pairs. The top pick was **N846UA (A319) + C-FCQD (A320) at 42.129, -88.044** (near
  Chicago). Its joint fit was 38.7 cents (B 40.8, D 32.6). That is about 1,100 km from the key.
- **True pair rank: not ranked.** N22NY and N93CQ never formed a compatible pair. N22NY was screened out at its true time,
  and N93CQ appears only in an unrelated pair, at stage-2 rank 4,638.
- **Cause (found while grading): my gate, not the tool.** The straight-pass cost surface is a narrow valley along v/D. A grid
  with 12% D steps under-samples it. At N22NY's true ground speed of 136.8 m/s, the interpolated cost at the fixed D values
  was about 20 cents, above the 9.5-cent cap, although the valley minimum at that speed is about 8.5 cents (`ev_orig_B_valley.npz`).
- **Start-time error and location error of run 1:** effectively unbounded, because it picked the wrong aircraft. The
  verdict for run 1 is a fail.

**Run 2 (corrected valley gate, `stage1v.py`): not obtained.** Its changes were:
- gate on the fine valley C*(v), D*(v);
- ±5 m/s slack between ground speed and Doppler speed, for wind;
- cap at 2 x min or min + 5 cents;
- stage 3 on the top 100 pairs.

On a 300-file sample it keeps about 2.8 M B and 8.1 M D rows CONUS-wide (projected). The pipeline (`run_pipeline.sh`) waited
more than 3 h for a heavy-job slot without getting one; see Blockers. A full stage-1 pass took 23-24 min per event pass in
run 1 (4 workers).

### 3b. Oracle and grading diagnostic (key used as input, NOT a blind result)

I ran `stage3.tool_score` with the true pair, seeded at the key position and start time. The ±3 km grid refines around the
seed. This shows what the tool's scorer can do once the right pair is in hand.

| Audio | B cents (N22NY) | D cents (N93CQ) | Joint | Best spot vs key | Start error |
|---|---|---|---|---|---|
| original | 10.2 | 20.2 | **13.8** | **112 m** | 0.0 s |
| AAC 64k | 10.4 | 19.7 | 13.8 | 112 m | 0.0 s |
| Opus 32k | 10.2 | 29.1 | 18.1 | 180 m | 0.8 s |
| MP3 128k | 10.2 | 18.7 | 13.1 | 112 m | 0.0 s |
| scrubbed (default) | 134.7 | 58.0 | **108.7** | 283 m* | 0.8 s* |

Notes on the table:
- \* After scrubbing, the fit is chance-level noise. The grid was centred on the truth, so the "error" there is meaningless.
- For comparison, the 10 best blind false pairs from run 1 scored 38.7-145.9 cents with the same scorer. With that gap, the
  true pair would likely rank first if a gate kept it. I did not measure this on a whole-US run.
- Fitted f0: B 112.75 Hz and D 125.3 Hz. These are the closed-form source pitches for the traced harmonic.
- Straight-pass speeds: B ≈ 141 m/s and D ≈ 114 m/s, against ADS-B ground speeds of 136.8 and 103.5 m/s at the true spot.

**Truth inside the error region?** The tool reports no error region. Its only uncertainty output is `reversal_ratio` or the
audit verdict, which needs the true location.

**Regional-box secondary run:** not run, because of the time lost to slot waits.

### 3c. Defence (scrubber)

**Default settings** (`ScrubConfig(seed=0)`, as the CLI uses):
- The CLI could not run on the full clip. Measured: 464 MB extra RAM per 30 s at 48 kHz, so about 56 GB and about 90 min
  projected for the hour.
- So I applied the tool's `scrub()` in 60 s chunks with 4 s crossfades at 16 kHz (`scrub_chunked.py`).
- Run time 707 s. Ridges flagged: 5,085. In-band bins replaced: **99.5%**.

**Same blind attack, step 1:** `detect_ridges` on the scrubbed hour finds **1 ridge** (max 10.1 dB), against 119 originally.
None passes the event rule, so the blind attack has **no events and no location**.

**Attacker who knows where the curves were** (same boxes, same tracer):
- B traces 84 frames (noise) with a best straight fit of 42.7 cents; originally 6.4.
- D traces 63 frames with a best straight fit of 56.1 cents; originally 21.8.
- The oracle fit of the true pair rises from 13.8 to 108.7 cents. **The true pair and location are no longer found.**

**Strongest setting reachable** (library only; the CLI exposes only `--band`, `--keep-hum` and `--seed`): band 10-4000 Hz,
`foreground_db` 20, `ridge_db` 3, `ridge_min_s` 1. I ran it on 340 s and 300 s windows around B and D. The traced ridges are
noise (52.6 and 54.5 cents). It also removes 2-4 kHz energy (about -6 dB).

**Measured damage** (Welch band power, scrubbed vs original):

| Band | Default, whole hour | Default, B / D windows | Strong, B / D windows |
|---|---|---|---|
| 20-60 Hz | -9.3 dB | -12.7 / -8.1 | -13.7 / -9.8 |
| **60-500 Hz** | **-9.4 dB** | -8.8 / -9.6 | -9.1 / -10.8 |
| 500-2000 Hz | -5.2 dB | -6.0 / -4.2 | -6.8 / -7.1 |
| 2-8 kHz | 0.0 dB | 0.0 | -5.9 (2-4 kHz) / 0.0 (4-8 kHz) |

That is much larger than the README's claim of about 1 dB of tonal balance in 120 Hz-2 kHz. On this outdoor clip the
low-threshold ridge detector floors most of the low band. Spectrograms before and after: `spec_before_after_scrub_default.png`.
The lines vanish completely. The ENF detector output was not checked.

### 3d. Codec robustness

**The repo's claim** (`research/README.md` §2, `data/codec_ladder_attack.csv`, `scripts/ladder.sh`):
- **Clips:** two of the author's own iPhone clips (a Cessna selfie and a car/R44 clip).
- **Chains:** 17 per clip, 34 runs:
  - reference
  - AAC 128k (Apple and ffmpeg), AAC 64k, AAC 32k
  - HE-AAC 48k (Apple), HE-AAC 64k (ffmpeg, "Instagram-like")
  - Opus 128k, 32k, 16k voip, 8k voip
  - MP3 64k
  - AMR-NB 12.2k
  - G.722
  - high-pass 100 / 200 Hz, then AAC 128k
  - loudnorm -14 LUFS
  - dynaudnorm AGC
- **Method:** each chain encodes and decodes the clip to 48 kHz mono. Then `trace_attack_research.py` runs the blind
  trace-fit over every aircraft within 20 km, in a 10 km box around the truth (offset ±2 km), with offsets ±8 s.
- **"Right aircraft" in 32/34:** the two failures were car-clip AAC 32k and AMR-NB. Location errors were 61 m-1.7 km.
- **Line strength:** 0 to -2.5 dB, measured by `linesnr.py`.

These are claims; I did not re-run them on the author's clips.

**My real runs on Oyster Bay.**
- **Chains:** the exact ffmpeg options from `ladder.sh`, `aac_ffmpeg_64k` (`-c:a aac -b:a 64k`) and `opus_32k`
  (`-c:a libopus -b:a 32k`). For `mp3_128k` I used `libmp3lame -b:a 128k`; ladder.sh itself has only MP3 64k.
- **Ladder script:** I did not run ladder.sh as-is. It needs `.meta` files with the true GPS and box-around-truth flight logs.
  Instead I encoded with its chain options and re-ran the same tracing and scoring.

| Chain | B frames / straight fit | D frames / straight fit | Oracle joint (table 3b) |
|---|---|---|---|
| original | 456 / 6.4 c, v 140-145 | 181 / 21.8 c | 13.8 c, 112 m |
| AAC 64k | 448 / 6.4 c, v 140-145 | 181 / 21.5 c | 13.8 c, 112 m |
| Opus 32k | 484 / 6.8 c, v 135-145 | 209 / 28.8 c | 18.1 c, 180 m |
| MP3 128k | 457 / 6.3 c, v 140-145 | 179 / 20.5 c | 13.1 c, 112 m |

So the codecs do not hide the evidence: the traced curves and the joint fit are essentially unchanged. A whole-US blind run on
the codec audio was not obtained; it is the same slot blocker. Since the ridges match the original's, it would inherit run 1's
gating outcome.

## 4. Time breakdown (wall clock, slot waits excluded)

| Step | Wall time | Share |
|---|---|---|
| Read brief, clone, read code, venv | ~11 min | 6% |
| Resample (ffmpeg) | 20 s | 0.2% |
| Blind ridge detection, original (`detect_ridges` + overview, chunked) | 1,924 s | 18% |
| Spectrogram reading + box tracing + straight fits (3 iterations) | ~400 s compute + ~10 min manual | 10% |
| Valley fit (B and D in parallel) | 126 s | 1% |
| Stage 1, run 1, whole CONUS (B pass + D pass, 4 workers) | 2,805 s | 27% |
| (failed slow D attempt, an `np.isin` bug) | 518 s | 5% |
| Stage 2 pairing + stage 3 (top 10) | 125 s | 1% |
| Scrub, default, chunked, whole hour | 707 s | 7% |
| Detection on scrubbed hour | 1,366 s | 13% |
| Codec encode/decode (3 chains) | 836 s | 8% |
| Tracing on scrubbed + 3 codec files | ~770 s | 7% |
| Window scrubs (default and strong), damage, oracle checks | ~270 s | 3% |
| **Total** | **~10,600 s ≈ 2.9 h** | 100% |

Slot waits, not counted above:
- run 1: 24 min
- default scrub: 13 min
- run 2: more than 3 h with no slot (still blocked at write-up).

## 5. Strengths, weaknesses, failure modes, manual input

**Strengths**
- The emission-time physics are correct.
- The trace-fit is simple, fast and discriminating. The true pair fits at 13.8 cents, against 38.7 cents or worse for the
  best false pairs.
- Closed-form f0 means no pitch tuning.
- The research write-up is honest about its limits.
- The scrubber is very effective against this attack: both curves are gone and the matched-filter evidence drops to chance.

**Weaknesses and failure modes**
- **Not a locator.** It needs the true location or a 10 km box, the start time to within ±8 s, and the user's own ADS-B log.
  Whole-US search needs an external hypothesis generator. I built one, and my first gate lost the answer.
- **The tracer is fragile.** It starts at the strongest point and follows ±0.6 Hz per frame, so it jumps onto steady lines
  that a curve crosses. It needs several hand boxes per curve. D still fits at only about 20 cents.
- **No wind.** It uses ADS-B ground speed. For D, the Doppler-implied speed (≈114 m/s) is not the ground speed (103.5 m/s).
- **Memory and CPU.** It holds the whole STFT in memory. The scrub CLI is infeasible on a 1 h file here (≈56 GB projected),
  and `detect_ridges` takes ~32 min per hour of audio.
- **Damage.** The scrubber removed about 9 dB in 60-500 Hz and about 5 dB in 0.5-2 kHz on this clip. The verdict thresholds
  and calibration come from a handful of synthetic cases.

**Manual input needed**
- choosing events from the spectrogram;
- 10 trace boxes;
- a lower tracer strength threshold.

## 6. What a combined effort should take from it

- Use `fit_candidates` (closed-form f0 with an RMS-cents residual, emission-time model) as a **final scorer** for shortlisted
  aircraft pairs. Lock the two clocks.
- Use the reversal-ratio chance check.
- Screen with the straight-pass **valley** (v/D degeneracy), not a coarse grid. Allow wind slack between ground speed and
  Doppler speed.
- Use the scrubber as a red-team baseline. Every locator in the combined effort should be shown to fail on
  `aud/scrub_default16k.wav`.
- Codec results: AAC, Opus and MP3 at normal bitrates do not hide the curves, so robustness need not be a priority.

## 7. BLOCKERS

1. **Heavy-job slot starvation.** The corrected whole-CONUS run (`run_pipeline.sh orig ev_orig.json 100`) waited from
   12:05 to after 15:37 for a slot. The holders were `hermes-doppler: tiles_conus` (slot1, since 12:22) and dopplergeist
   (slot2, held continuously since 14:06). No result was obtained. True pair rank on a whole-US run is **not obtained**.
2. **The scrub CLI is infeasible on the full clip.** Measured: 30 s at 48 kHz gives a peak RSS of 583 MB (464 MB extra) and
   takes 43.6 s. The projection for 3,600 s is about 56 GB, against about 1.8 GB free. Workaround: chunked library `scrub()`
   (60 s chunks, 4 s crossfade), so level correction is per chunk rather than whole-file.
3. **The tool has no wide-area or date-only search.** `audit` exits without a location: "no GPS tag in file; pass --at
   LAT,LON (where you actually were)". The research scripts read the truth from `.meta`. I built the wrapper described above.
4. **`ladder.sh` cannot run as shipped.** It expects `aud/<clip>.wav` plus a `.meta` with ISO6709 GPS, and box flight logs.
   I used its chain definitions instead.
5. **Run-1 D pass:** first attempt killed after 518 s with almost no progress. Cause: an `np.isin` against 7.5 M keys on
   every block, which was my bug. I fixed it with `searchsorted`.

Artefacts are in the work dir. The scrubbed audio is `aud/scrub_default16k.wav`, with `aud/win_*_{default,strong}.wav`
alongside.
