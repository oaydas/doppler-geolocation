# Oyster Bay, step by step, on the real audio

This folder runs the `afg` pipeline ([`audio-flyover-geolocation/`](../../audio-flyover-geolocation/)) on the
original challenge recording ([`audio/oyster_bay.webm`](../../audio/)), one stage at a time. Each stage is
checked against the answer, compared with three other open implementations, and fixed where it fails. The
answer is known, so every change can be measured instead of judged by eye.

Status (2026-11-28): steps 1–3 (spectrogram, detection, trace and fit) are below. Step 4, the search over
every flight in the US, is in [`us/`](us/): the top answer is the true pair, 110 m from the answer with the
clock 0.4 s off, confirmed by the held-out third fly-over. It is not a blind test; see that page.

## The recording and the answer

| | |
|---|---|
| Audio | 60 min, Opus 48 kHz stereo, colsto's "Unknown location - raw audio" (2026-09-08) |
| Recording t = 0 | 20:17:30 UTC (agrees with dopplertrack's result to < 1 s) |
| Answer | 40.876466, −73.524951, Oyster Bay, NY (given in the video) |
| ADS-B | adsb.lol `v2026.09.08-planes-readsb-prod-0`, two release assets (2.0 + 1.9 GB). Streamed in 6.4 min, keeping the 1,232 aircraft that crossed 40.4–41.3 N, 74.4–72.6 W between 19:30 and 22:00 UTC |

The true aircraft, from their ADS-B tracks with afg's emission-time model at the answer. f0 is the fundamental
that puts the modelled curve on the ridge.

| Pass | Aircraft | Heard closest | Slant range | Speed | Altitude | f0 |
|---|---|---|---|---|---|---|
| E1 | N22NY, Pilatus PC-12 (`a1dfeb`) | 2155.7 s | 6.07 km | 136.8 m/s | 5,524 m | 113.8 Hz |
| E2 | N93CQ, King Air 350 (`ace391`) | 3078.6 s | 3.63 km | 104.0 m/s | 1,059 m | 125.6 Hz |
| E3 | N7681Y, Piper PA-30 (`aa61d2`) | 1407.9 s | 8.19 km | 71.0 m/s | 739 m | 84.0 Hz |

E3 is the faint third fly-over. The steep 95 → 77 Hz drop at ~1400 s is N7681Y **turning** 8 km away, not a
straight pass 750 m away, which is what a straight-line fit makes of it. Its distance can never come from a
straight-line fit; only its timing is usable.

The three traces are in [`adsb/`](adsb/) (adsb.lol data, [ODbL 1.0](https://opendatacommons.org/licenses/odbl/1-0/);
attribution: adsb.lol contributors).

## How a change is measured: `truth_check.py`

[`truth_check.py`](truth_check.py) lays each true aircraft's modelled curve on a spectrogram. It fits only f0
and a ±4 s clock shift. It then compares the brightness along that curve with the same curve shape placed at
300 random wrong times and fundamentals. A wrong placement that beats the truth is exactly the failure
that makes the scorer pick a wrong place. The placements are fixed per run, so two spectrograms are compared
on the same ones.

## Step 1: spectrogram

**What the code does** ([`afg/audio.py`](../../audio-flyover-geolocation/skills/en/audio-flyover-geolocation/scripts/afg/audio.py)):
- `stft_power`: Hann STFT at 4 kHz, 1 s window, 0.2 s hop, 0.24 Hz bins, 18–600 Hz.
- `whiten`: dB minus each bin's 120 s block median, then minus each frame's median across the whole band.
- `gate_transients`: blanks frames where too many bins are lit (speech, knocks).

The hour takes 54 s.

**What it shows here.** The aircraft are there, but so is a harbour full of other tones:
- boat engines whose tone holds a pitch for 10–60 s, then steps to the next;
- a pump cycling between 65 and 75 Hz every ~50 s;
- broadband bursts that leave full-height stripes.

The steps are too short for the 120 s background to remove, and each step down looks like a falling
"fly-over".

**What the other repos do:**

| | Window / bins | Background | Per frame | Steady tones |
|---|---|---|---|---|
| afg (here) | 1 s / 0.24 Hz | 120 s blocks | whole-band median | kept |
| [dopplertrack](https://github.com/mjshiggins/dopplertrack) | 2.05 s / 0.49 Hz, 40–450 Hz | 600 s blocks; again per fit window | none | kept; detection scores the curve minus sidebands at ±4 %, weighted to the sweep |
| [doppler-locate](https://github.com/digitalis-p/doppler-locate) | 1 s, 4 kHz | whole-recording median | median over ±15 Hz | removed: each bin minus its 20 s running median, positive part (`line_s`) |
| [adoppler](https://github.com/Espaye/aircraft-doppler) | 0.74 s, ~11 kHz | ~40 s blocks | median over ±20 Hz | kept |

doppler-locate's notes on this same recording say steady tones on and off at 107, 160 and 241 Hz pulled
wrong candidates, which is why it removes them before scoring.

**What was added** (both opt-in, so the default spectrogram is byte-identical to before):
- **Steady-tone view**, `--steady 20` on `plot`, `detect`, `trace` and `score`: each bin minus the positive part
  of its 20 s running median. A tone holding one bin for more than ~10 s goes; a Doppler sweep crosses a bin in
  seconds and stays.
- **Local noise floor**, `spectrogram --local-hz 20`: each frame's floor is the median over ±20 Hz instead of
  the whole band, so bursts leave no stripes and are no longer blanked as speech.

**Result** (`truth_check.py` on the default spectrogram, plain vs `--steady 20`):

| Pass | plain: z | plain: wrong placements that beat the truth | `--steady 20`: z | beat the truth |
|---|---|---|---|---|
| E1 N22NY | 25.7 | 0 of 300 | **36.0** | 0 |
| E2 N93CQ | 7.6 | **2** | **8.6** | 0 |
| E3 N7681Y | 3.1 | **4** | **6.6** | 0 |

![The true aircraft's modelled curves (cyan) on the plain spectrogram (left) and the steady-tone view (right)](truth_curves.png)

The local floor alone barely moved these numbers (z 25.2 / 7.5 / 3.0, still beaten 2 and 4 times).

**Why neither is the default yet.** Applied everywhere, the steady view breaks two things:
- A close pass in a short clip loses its flat approach and departure, which are steady tones too. That is a
  failing unit test, and `audit` checks short clips.
- Seed 23's ±30 s single-event blind test fails.

The local floor alone also failed one blind test (seed 11, ±30 s, event 2). With both off, all 41 old tests,
the 9 new ones and all six blind seeds reproduce the README's numbers exactly.

## Step 2: detection

**What the code does** (`detect_events`): in 60 s windows, it finds the brightest monotone falling ridge. It
then flags windows whose ridge stands out from the hour's median (here, from a noise model, because the hour
is tonal throughout). Hits are chained and split at gaps and turning points.

| | Boxes | Rank of E1 / E2 | Rank of E3 (faint turn) |
|---|---|---|---|
| default | 61 | 1 / 2, plus a 75 s box on the boat staircase over E2's approach | 38 |
| `detect --steady 20` | 51 | 1 / 2 | 27 |
| `spectrogram --local-hz 20` + `detect --steady 20` | 37 | 1 / 2 | 21 |

dopplertrack's `detect` puts E1 and E2 first as well. doppler-locate found 8 fly-overs in this hour, 4 of them
in ADS-B.

**What is still wrong.** The detector accepts *any* falling ridge, so pump dips and engine steps still make
boxes. Both other detectors look for the Doppler *shape* instead:
- dopplertrack grid-searches ideal straight-pass curves and scores the curve minus its sidebands.
- doppler-locate cross-correlates a bank of curve templates on a log-frequency axis, groups harmonics, and keeps
  detections whose fit residual is ≤ 1 % of the frequency (real passes ≤ 0.5 %, junk ≥ 1.2 %).

That is the next change to make here.

## Step 3: trace and fit

`trace` follows the ridge in a box; `fit` fits a straight constant-speed pass (speed v, closest distance d, CPA
time, f0).

| | v (m/s) | d (km) | CPA heard (s) | f0 (Hz) |
|---|---|---|---|---|
| E1 truth | 136.8 | 6.07 | 2155.7 | 113.8 |
| E1 fit, default | 139.8 | 6.32 | 2155.5 | 113.0 |
| E1 fit, `trace --steady 20` | 139.6 | 6.30 | 2155.5 | 113.0 |
| E2 truth | 104.0 | 3.63 | 3078.6 | 125.6 |
| E2 fit, default | 91.8 | **2.15** | 3072.6 | 134.0 |
| E2 fit, `trace --steady 20` | **104.3** | **3.00** | 3074.2 | 132.0 |

E1 is clean either way. On E2, a boat tone sat on the approach and pulled the trace off: removing steady tones
fixes the speed and halves the distance error. What is left is the King Air descending and slowing, which a
straight line cannot model. doppler-locate's notes say the same: "the fit says 134.4 Hz, the true-geometry
model needs ~126 Hz". So the fits should only seed wide search gates; the score must use the real tracks.

## Step 4: search and score every flight in the US

See [`us/README.md`](us/README.md). In short:
- 3,190 flight pairs fit the two fly-overs' geometry; 1,204 pass the quiet check.
- `afg`'s scorer, run on 90,477 spots, puts the true pair first (110 m, clock +0.4 s), but only 1 % ahead of
  a pair in Florida.
- Of the top 15, only the true spot has a plane at the held-out third fly-over.

## Reproduce

From the repository root (`work/` is ignored scratch space; the spectrogram file is ~300 MB):

```bash
AFG=audio-flyover-geolocation/skills/en/audio-flyover-geolocation/scripts/afg_cli.py
mkdir -p work
python $AFG spectrogram audio/oyster_bay.webm --out work/oyster_bay
python $AFG detect work/oyster_bay.spec.npz --steady 20 --out work/boxes.json
python $AFG trace work/oyster_bay.spec.npz --steady 20 --t0 2990 --t1 3180 --fmin 90 --fmax 200 --out work/e2.csv
python $AFG fit work/e2.csv --out work/e2.json --name E2
python walkthrough/oyster_bay/truth_check.py work/oyster_bay.spec.npz work/oyster_bay.spec.npz --steady 0 20
```

The spectrogram takes ~1 min, the steady view ~20 s and `truth_check.py` ~1 min per spectrogram, on one core.
