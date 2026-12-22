# echolocate on the Oyster Bay clip (whole-US, date-only test)

Repo: https://github.com/codyps/echolocate, commit `6f73d98dc466614e4e444043afebb36e9970255d` (2026-11-03), cloned with `--depth 1` to `~/flyover-data/repos/echolocate`. Work dir: `~/flyover-data/work/echolocate/`. Licence: MIT (code). Running and evaluating it is allowed. The data shipped with the repo keeps its own licences (adsb.lol is ODbL).

**Bottom line:** echolocate could not search the continental US from the date alone, and it could not search the shared regional box either. Its hard package and search limits and its per-cell cost block both. In 70 minutes, with 3 workers on seeded-random 1°×1° tiles, it fully covered **0.14 %** of the CONUS box (2 of 1,534 tiles, one of them without any aircraft) and covered another 0.009 % partly. Its only candidates were single-event matches **1,109 km** from the truth. The tile containing the truth is number 1,387 of 1,534 in the fixed order, so it was never reached. The true pair (N22NY + N93CQ) was not ranked. Location error, start-time error and rank are therefore "not obtained".

**Prior exposure (honesty note):** the brief showed me the answer key before I started. The repo itself is built around this recording. `corpus/ground-truth/colsto/` is the creator's 1-hour "Unknown location – raw audio" (filmed 9/8/26, Oyster Bay). The repo also ships `data/flight-packs/oyster-bay-2026-09-08.json`, `corpus/news-tracks/2026-09-08/` and colsto configs (`data/location-validation/colsto/*.json`), which hold a local-day time window and an observer height of −30 m. The README result "4.45 km → 326 m" was obtained on this clip. Per `docs/ALGORITHM_IMPROVEMENT.md` it used a 1,080 s excerpt (35:00–53:00) and a hand-selected **36-aircraft** package. I used none of these files or values as input. My observer height was the default 0 m, my time window was the UTC day, and my audio was the full hour.

## 1. What it is and how it works

It is a Rust workspace (`crates/echo-core` and `crates/echo-cli`), with the same core also built to Wasm for the web UI. The steps:

1. **Decode** (`echo-core/src/audio.rs::decode`) using Symphonia: WAV, FLAC, MP3, AAC or Vorbis, but **no Opus**. Hard limits are 64 MiB of input, 32 M decoded samples and `max_audio_s` ≤ 3600. It analyses the channel with the most energy and never mixes channels.
2. **Spectrogram** (`spectrogram_control`): decimates to the next power of two above 2.6×`max_hz`, then a Hann STFT. Hard cap of 8 M pixels.
3. **Automatic event proposals**:
   - Legacy mode: greedy peak following (`audio.rs::discover`). An event needs ≥8 s duration, ≥2 Hz drop and a mostly falling ridge.
   - Coherent mode (`ridge.rs`): a second-order dynamic-programming ridge tracker that runs in overlapping 96 s blocks and frequency bands.
   - At most 16 events. The CPA clock proposal is the steepest smoothed frequency drop.
4. **Flight package** (`echo-cli/src/ingest.rs::readsb`): readsb traces filtered to bounds plus a 50 km margin, geometric altitude only, stale points dropped. There is **no aircraft-type or jet filter**. Package limits are **≤10,000 flight segments and ≤2,000,000 points** (`model.rs::DataPackage::validate`).
5. **Search** (`search.rs::locate_control`):
   - A regular lattice: default 400 m spacing, at most 100,000 cells per run.
   - For every cell, CPA clock proposals come from every track within `max_range_m` (20 km), ±20 s in 2 s steps, kept if they fall inside the time prior.
   - Joint scoring: every event against every track, under one shared recording start. Each event/flight pair gets an analytic constant-tone fit with retarded-time Doppler. Its residual is compared with a stationary-tone null (legacy) or a robust linear-chirp null (coherent), inside a beam of size 8.
   - Then up to 2 levels of half-spacing refinement around the 8 best basins.
   - Coherent mode first fits single anchors and keeps 16 clocks per cell. Its separate hard budget is 16×`max_hypotheses`, at most 32 M.
   - Statuses include `ambiguous` and `search_incomplete`.
6. **Output**: up to 10 candidates and an uncalibrated heat map. Scores are explicitly "not probability".

## 2. Inputs and exactly what I ran

**Audio.** `oyster_bay.webm` is Opus, which the tool rejects (exact error in §7). The 48 kHz mono WAV would be cut off by the 32 M-sample cap. I used
`ffmpeg -i oyster_bay_48k_mono.wav -ac 1 -ar 8000 -sample_fmt s16 oyster_bay_8k_mono.wav`. That file is 57.6 MB and 3600.18 s long; the tool analysed 3600.0 s.

**Prior.** UTC day 2026-09-08 only: `time_prior.windows = [1788825600, 1788912000]`. No box. Observer height 0 m (default).

**Discovery** (one run each, no package; the events were then reused by `search-events`):
- `disc_default.config.json`: defaults + `max_audio_s 3600`, `hop_s 1.0`.
- `disc_coherent.config.json`: the repo's `data/coherent.config.json` (coherent ridges, robust shape, 16 events, σ 2 Hz, 35–1000 Hz) + `max_audio_s 3600`, `hop_s 1.0`.
- I had to raise `hop_s` from 0.5 to 1.0: at 0.5 s, the full hour at 35–1000 Hz exceeds the 8 M-pixel cap.
- Command: `echo-locate analyze oyster_bay_8k_mono.wav --config <cfg> --output disc_<mode>.json`

**Whole-CONUS attempt.**
- Native run: `search-events disc_<mode>.json --package <pkg> --search-config s_conus400.json`, with bounds −125,24,−66,50. Error: 94,892,904 coarse cells needed.
- A whole-CONUS package cannot be built because of the 10k-segment and 2M-point caps. Measured on 1/256 of the CONUS extract (hex dir `00`): 380 segments and 205,792 points imported in 5.8 s, 50 MB peak. That projects to about 97k segments and about 53 M points; the prebin pass below measured exactly **53,193,121** usable points. A single package would be about 27× over the point cap and about 10× over the flight cap.
- Coarse whole-CONUS run (20 km grid, 37,957 cells) on just the 1/256 sample: still unfinished after 318 s wall / 251 CPU-s. I stopped it because I had no slot.

**Tiling (cheapest honest whole-US route).**
- CONUS split into 26×59 = 1,534 tiles of 1°×1°, in a random order seeded with 20260908 (`scripts/prebin.py`).
- One read-only pass over all 48,496 CONUS traces (1,614 s, 3 processes, run in a slot). It counted the usable points per tile and **hard-linked** to the first 16 tiles every trace file that touches tile + 50 km. No trace content was changed. The tool's own importer then does all filtering.
- `scripts/run_tiles.py 3 3600 coherent,default`, 3 workers and a 60 min budget plus 10 min grace. Per tile:
  - `import-traces <tiledir> --bounds=<tile> --start-unix-s 1788825600 --end-unix-s 1788912000`
  - then `search-events` with `{"bounds":tile,"max_cells":100000,"max_hypotheses":2000000}`, the maximum the tool allows. Grid 400 m, 2 refinement levels.

**Regional box (secondary).** `import-traces work\afg\adsb_traces --bounds=-74.35,40.45,-73.05,41.35`, whole day. It **failed**: the package exceeds two million points.

**Dense-area timing probe** (not centred on the answer): a central-NJ package (bounds −74.8,40.0,−74.3,40.4, whole day: 7,561 segments, 1,545,681 points, 248 MB JSON, import took 1,027 s). I searched a 0.05°×0.05° patch (9 cells at 2 km) with each mode.

## 3. Results on Oyster Bay

**Events proposed automatically** (times are clip seconds; "center" is the tool's CPA proposal). Key, used only for grading: N22NY ~2156 s, N93CQ ~3076 s, faint N7681Y ~1409 s.

| mode | events | nearest to N22NY (2156) | nearest to N93CQ (3076) | N7681Y (1409) |
|---|---|---|---|---|
| default (legacy) | 6: centres 171, 545, 744, **2138**, 2807, 3218 | #3, 2086–2172 s, centre 2138, 165.9→105.4 Hz | none (3218 is a different ridge) | none |
| coherent | 16 (cap reached): 271, 342, 593, 701, 1198, 1289, **1357**, 1533, 1935, **2089**, 2476, 2532, 2696, 2901, 3008, **3085** | #9, 2017–2112 s, centre 2089: ends before the CPA, so it is the approach only | #15, 3073–3168 s, centre 3085, 133.2→89.8 Hz | maybe #6 (1345–1440) |

- f0, speed and distance per event: **not obtained**. The tool does not estimate them per event. It only fits a tone per (event, flight) match.
- Legacy mode found N22NY's pass and missed N93CQ.
- Coherent mode found N93CQ's pass and only the approach part of N22NY's. It also filled all 16 slots, mostly with clutter from the full hour.

**Search coverage and results.** Rates are s/cell as measured; the machine was shared with 5 other evaluations.

| tile | segments | mode | cells done / total | status | wall s | top candidate |
|---|---|---|---|---|---|---|
| lat29 lon−121 | 0 (no traces) | – | (67,797) | nothing to search | 0 | – |
| lat29 lon−108 | 24 | coherent | 67,797 / 67,797 | no_match | 9 | – |
| lat29 lon−108 | 24 | default | 67,797 / 67,797 | no_match | 3 | – |
| lat35 lon−105 | 1,285 | coherent | 1,535 / ~63k | search_incomplete (32 M anchor budget) | 418 | none |
| lat35 lon−105 | 1,285 | default | ? | killed at deadline | 3,666 | – |
| lat44 lon−115 | 508 | coherent | 1,809 / ~55k | search_incomplete | 1,906 | none |
| lat44 lon−115 | 508 | default | ? | killed at deadline | 2,247 | – |
| lat46 lon−86 | 424 | coherent | 4,870 / ~54k | search_incomplete | 2,225 | 46.066, −85.284, score 1.58, **1 event** (#12 ↔ aae145): **1,109 km off**, start −27,399 s |
| lat46 lon−86 | 424 | default | 852 / ~54k | search_incomplete (2 M hypotheses) | 1,904 | 46.013, −85.372, score −4.05, 1 event: 1,112 km off |

- **Coverage:** 2 of 1,534 tiles complete, 135,594 of 94.07 M lattice cells = **0.144 %**. Coherent partial cells add 8,214 = 0.009 %.
- **Regional box:** not searchable (import error).
- **True pair rank, best location error, start-time error, truth inside an error region:** all **not obtained**. The tool reports no error region, and no candidate matched 2 events.

**Measured cost and projection to the whole US.**
- Coherent mode, the three moderate tiles: 0.27, 1.05 and 0.46 s/cell. Each 1° tile needs about 12–36 separate runs, because the 32 M anchor budget runs out after 1.5k–4.9k cells.
- Dense NE (NJ probe):
  - Coherent: anchor budget (default, 1.6 M) used up after **5 cells in 226 s**, peak RAM **1.73 GB**.
  - Legacy: **9 cells unfinished after 2,703 CPU-s** (3,523 s wall, stopped). That is more than 300 s per cell.
- Rough projection: 1,290 non-empty tiles × ~60k cells × ~0.5 s/cell ≈ 3.9×10⁷ CPU-s ≈ 450 CPU-days. That is about 110 days on 4 workers, before the dense NE corridor where the cost is 10–100× higher.
- The regional box alone at 400 m is about 68.5k cells × ~45 s/cell (coherent, NJ rate) ≈ 36 CPU-days, if it could be packaged at all.

## 4. Time breakdown (wall)

| step | wall s | % |
|---|---|---|
| Clone, licence, read code and configs (from clock times) | ~600 | 6.6 |
| `cargo build --release` (slot) | 506 | 5.6 |
| Audio resample (not separately timed, <1 min) + discovery (default 30, coherent 103) | 133 | 1.5 |
| CONUS feasibility measurements (sample import 5.8, 20 km CONUS sample 318, small searches 63, error captures) | ~397 | 4.4 |
| NJ dense-tile import for timing | 1,027 | 11.3 |
| Prebin pass over 48,496 CONUS traces (slot) | 1,614 | 17.8 |
| Tile sweep: 60 min budget + grace (slot) | 4,200 | 46.3 |
| Report | ~600 | 6.6 |
| **Total** | **~9,077 (2.5 h)** | 100 |

- These ran in parallel and are not added to the total: NJ timing runs (legacy 3,523 s, coherent 226 s) and the regional import attempt (239 s, failed).
- Slot waits, not counted: 0 s for the build, 1,994 s for the second slot (~1,117 s of it idle).

## 5. Strengths, weaknesses, failure modes

**Strengths**
- Very careful engineering: emission-time Doppler, wind, no bridging of track gaps, geometric heights only, explicit budgets and statuses, scores clearly labelled uncalibrated.
- Event discovery is fully automatic and fast: 30 s and 103 s for an hour of audio.
- Coherent mode recovered the weak N93CQ pass that legacy mode missed.
- Legacy mode caught N22NY.
- Native CLI, single binary, built cleanly on Windows.

**Weaknesses and failure modes**
1. It is designed for a small box. Hard caps of 10k segments, 2M points, 100k cells and 32 M anchor fits make even the regional NY box impossible with a whole-day prior.
2. Cost per cell grows with track density times the number of clock proposals. With a day-wide prior, every track within 20 km adds 21 clocks per event.
3. It evaluates cells from the south-west corner in row-major order and stops when the budget runs out. Most of a tile is never scored, and the tool reports this as `search_incomplete`.
4. Single-event matches with about 1 Hz RMS appear wherever aircraft fly, for example the 1,109 km false candidate. Without a second event matching, the score cannot separate places.
5. It does not read Opus. Its sample, pixel and duration caps forced resampling to 8 kHz and `hop_s` = 1.0 for the full hour.
6. It has no jet or aircraft-type filter.
7. The 16-event cap fills up with clutter on long recordings.
8. Importing is slow because it parses JSON for every file: about 17 min for 4.6k traces under load.
9. RAM spiked to 1.7 GB on a dense package.

**Manual input needed:** none for discovery. A usable search needs a hand-chosen small box and package, which is what the repo's own 326 m result used (36 pre-selected aircraft).

## 6. What a combined effort should take from it

- The coherent second-order ridge tracker with overlapping time and frequency bands, for weak passes.
- The robust linear-chirp null, which stops smooth clutter from looking like a Doppler curve.
- The emission-time CPA clock seeding, without adding the acoustic delay twice.
- The strict ADS-B hygiene: geometric height only, no bridging of gaps.
- Explicit search-incomplete and ambiguous statuses.
- Do **not** reuse its search driver for US-wide work. A combined tool needs:
  - spatial indexing of tracks per cell,
  - a per-event candidate-aircraft step first: match ridge shape to each trajectory's CPA geometry, then only search near those trajectories,
  - and no fixed raster over the whole country.

## 7. BLOCKERS (exact text)

- Opus input: `Error: Unsupported audio: end of stream` (`analyze .../audio/oyster_bay.webm`).
- Full hour at the preset hop 0.5 s: `Error: Spectrogram exceeds eight million pixels; shorten audio, increase hop_s, or narrow the band`. Worked around with hop 1.0.
- Whole-CONUS search: `Error: Search needs 94892904 coarse cells; increase grid_spacing_m or max_cells (currently 2500)`. The cap is 100,000 even after raising `max_cells`.
- Whole-CONUS package: limited by `Package exceeds 10,000 flight limit; split into tiles` and `Package exceeds two million points` (`model.rs`). CONUS holds about 53.2 M usable points (measured). I did not run it: projected at about 25 min and several GB of RAM, then rejected.
- Regional box (−74.35,40.45,−73.05,41.35, whole day): `Error: Package exceeds two million points`.
- Per-tile search budget: `search_incomplete` with `anchor_fits_evaluated 32000000` (the maximum) after 1.5k–4.9k of ~55–63k cells per 1° tile. In legacy mode, `hypotheses_evaluated 2000000` after 852 cells.
- Machine time: the remaining whole-US coverage is projected at about 450 CPU-days. The tile containing the truth was not reached.
