# Blind test protocol

A blind test is a recording whose answer nobody running the pipeline has seen. The rule: the pipeline is frozen before
the test, the verdict is saved before anyone looks at the answer, and any later fix is a new version that needs new
recordings. This page was written for the first one, in November 2026. The largest test so far is ten recordings on
version 3.2.1; version 3.3 has not had one.

## Who knows what

- A separate agent chose the recording: a public, licensed, outdoor recording made in the continental US
  in 2023 or later, at a precisely known spot. It stripped the file's metadata and wrote the answer key
  (location, start time, source) to a sealed file.
- The person running the pipeline is given only the audio, its UTC date and its length.
- The sealed key is opened after the verdict below is committed.


## What runs

1. `pick_events.py AUDIO --name blind1 --date YYYY-MM-DD`: spectrograms, detection, and the two search
   fly-overs plus hold-outs by the fixed rule in its docstring.
2. `step1_extract.py` to `step5_holdout.py` with `RECORDING=recordings/blind1`, settings as in `common.py`.
3. Step 5's verdict (`located` / `ambiguous` / `not located`), its finalists, spots and recording start times
   are committed before grading.

## Dev results on Oyster Bay (the only recording the settings were tuned on)

| Version | Verdict | Truth |
|---|---|---|
| Fly-overs traced by hand, hold-out E3 only | located | 110 m from the answer, clock 0.4 s off |
| Fully automatic (`recordings/oyster_bay_auto`) | ambiguous: 2 finalists | one finalist is the truth (120 m, clock 0 s); the other is 1,373 km away |

On the audio alone the true pair and a wrong pair 1,700 km away are within 1 %. The hold-out fly-overs decide,
and with four automatic hold-outs one wrong candidate also matched by chance.

Settings tuned after seeing Oyster Bay results (so Oyster Bay is not a blind result):
- jets left out of the quiet check;
- pitch sweep ±8 %;
- hold-outs judged by timing only;
- `pick_events.py` trying 25 detections;
- the verdict rule in `step5_holdout.py`.

(That list is the blind-1 state. Since v2, a hold-out with a fit is judged by its traced curve, not by timing
alone; see `step5_holdout.py`.)

## v3 and v3.1 (after TS01; dev, not blind)

TS01 (test suite) was run blind on v2 ("not located") and then graded, so v3 and v3.1 were written with its answer
known. Measuring them needs clips that were not used to tune them.

- **v3**: hold-out checks allow one engine-pitch step (up to 25 %) at closest approach when ADS-B shows a power change
  (a climb-rate change, or a fitted speed too high for the plane). Multi-pair search: several pairs of fly-overs are
  searched, each holding out the rest (`recordings/<name>/S<k>/`; run.sh loops them). The picker refuses fly-overs
  beyond 10 km, needs matching time and speed for "same pass", and tries touching boxes merged (kept only if they
  fit better). The fine pass covers 100 pairs, and 25 finalists per search are checked.
- **v3.1**: extra searches only with 5 or more fly-overs. A search built on a fly-over that the primary finalists
  confirm only with a pitch step is dropped. Answers are ranked by p_luck (the chance of their evidence by luck over
  their own hold-outs), with E[others] on that scale. Answers found by several searches combine their confirmations.
  The pitch step no longer widens a constant pitch beyond ±8 %. Luck shifts that land on another fly-over are skipped.
- **Clock option (v3.1)**: when the start time is known, `START_UTC=YYYY-MM-DDTHH:MM:SS[.s] CLOCK_TOL=3 ./run.sh ...`
  (picker `--start-utc`, config `clock`). Step 2 keeps only pairs heard at the given moments; step 5 keeps only
  finalists whose start is within the tolerance + 4 s.

TS01 on v3.1 (dev): without a clock, ambiguous (the true pair is one of 4 tied finalists); with the true start
time ±3 s, located 110 m from the site, clock +2.0 s (10 flight pairs instead of 9,503).

When publishing results of a test clip, coordinates are not the only leak: the true pair's identifiers plus the
absolute start time locate the site through public ADS-B, and graded distances next to logged finalist coordinates
allow trilateration. Keep those out of committed files.
