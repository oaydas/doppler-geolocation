# The pipeline

Given a recording and its date, find where it was made by searching every flight over the lower 48 states that day.
This page describes version 3.3, what the code does today. The reason behind each rule, version by version, is in
[`docs/history/PIPELINE_v3.2.1.md`](../../../docs/history/PIPELINE_v3.2.1.md).

You normally don't call anything here yourself: [`./locate`](../../../README.md) at the top of the repository runs it.

## What is measured

A propeller plane hums at a steady pitch. Coming towards you it sounds higher, going away it sounds lower, so on a
spectrogram one pass draws a falling curve. The curve gives three things:

- **when** the plane was closest: the middle of the fall;
- **how steep** the fall is: speed² ÷ distance, so close or fast planes fall sharply;
- the plane's own **pitch**.

Two curves fix a place. Somewhere, one real plane passed a spot making the first curve, and so many seconds later
another passed the same spot making the second. Almost nowhere in the country fits both. Any other fly-over in the
recording is kept out of the search and used to check the answer.

## The steps

| Step | What it does |
| --- | --- |
| `pick_events.py` | Finds the fly-overs: draws the spectrogram, detects falling curves, traces and fits them, keeps the plausible ones (30 to 150 m/s, 150 m to 10 km away). The two strongest are searched, the rest are hold-outs. With five or more, up to six different pairs are searched. |
| `step1_extract.py` | Downloads the day's flight archive once and keeps every position over the US. |
| `step2_pairs.py` | Finds every pair of propeller flights that could have made the two curves, and the spot where the microphone would have been. The time between them must match within 12 s and the steepness must fit at that spot. |
| `step3_quiet.py` | Drops a spot when a propeller plane passed within 3 km (a helicopter within 2.5 km) while the recording is quiet: it would have been heard. |
| `step4_score.py` | The sound test. For a grid of spots around each pair it works out the exact curves a microphone there would hear, turns and climbs included, and measures how bright the spectrogram is along them. The best 100 pairs are refined. |
| `step5_holdout.py` | The check. At each of the best spots, is there a real plane that explains each hold-out? It works out how likely that is by luck, and gives the verdict. |

## The verdict

| Verdict | Meaning |
| --- | --- |
| **located** | One place stands alone, and fewer than 0.05 other places would be expected to do as well by luck (1 chance in 20). |
| **ambiguous** | Several places explain the recording equally well, or the best one could be luck. The candidates are listed. |
| **not located** | Nothing fits, there are fewer than two usable fly-overs, or the search would be too large. |

`outcome.py` turns the verdict into the one line `./locate` prints last (`RESULT: ...`) and writes it to
`outcome.json`.

## When the start time is known

| Start given | What is searched |
| --- | --- |
| none | the whole day (called mode A in the logs) |
| right to within an hour, exact times included | only flights that fit that start (mode C). Afterwards the start itself is compared with other start times, and the run says so when it isn't supported. When the other fly-overs can't settle the place (what they find is no better than luck), its sound is compared with the whole day's pairs of flights (`whole_day.py`): a match that luck would reach less than 1 time in 20 is located |
| off by more than an hour | that stretch of the day, searched as in mode A |

A start is given through `./locate --start ... --tol ...` or an input file. The file can also list other possible starts,
for example one hour off when daylight saving time is in doubt:

```json
{"audio": "park.flac", "date": "2024-04-06", "start_utc": "2024-04-06T15:42:50Z", "tol_s": 60,
 "alternatives": [{"offset_s": 3600, "why": "daylight saving time"}]}
```

`modes.py` holds the rules. An older way to use a single fly-over with an exact start, mode K, is switched off:
[`PARKED_MODE_K.md`](PARKED_MODE_K.md).

## The run limit

A run is planned for 25 minutes at most on an ordinary 4-core computer, not counting the download. There is no timer.
Before each heavy step, `limit.py` counts the work (pairs of flight positions, pairs of flights, spots) and turns the
count into predicted seconds with the costs in `settings.py`. A search that would pass the limit is not started:

- if it is the first search, the run ends as "not located: too many flights to search";
- if it is a later one, that search and the ones after it are left out, and the result line says so.

Because the decision comes from counts, a recording gets the same answer on every computer, fast or slow. The
predictions are kept in `limit.json`.

## Files

Everything a run makes goes to the data folder (`$WALK_DATA`, else `$FLYOVER_DATA`, else `~/flyover-data` with
`./locate`):

| Path | What it is |
| --- | --- |
| `adsb/<day>/` | the day's archive (2 to 4 GB) and its US extract, shared by every recording of that day |
| `terrain/`, `tiles/` | ground heights and map pictures, kept for later runs |
| `recordings/NAME/` | the picked fly-overs and the run's `config.json` |
| `us/NAME/` | each step's output, `holdout.json` with the verdict, `outcome.json`, and `S2/` to `S6/` for later searches |
| `us/NAME/C-<hash>/` | the same for a given start time |
| `us/NAME/report/slides/index.html` | the run as a slide deck, from every flight to the answer |
| `us/NAME/report/trace/index.html` | every step with its equations, code and numbers |
| `NAME.<step>.log`, `NAME.timing.tsv` | logs, and the seconds each step took |

Finished steps are skipped when a run is started again. A folder made by another version of the pipeline is refused,
so a result never mixes versions. Don't publish the reports of someone else's recording: a right answer is where they
were.

## Running it by hand

```bash
WALK_DATA=/path/with/space ./run.sh NAME path/to/audio YYYY-MM-DD                         # one recording
RECORDING=recordings/oyster_bay WALK_DATA=/path/with/space python step2_pairs.py          # one step
```

- `STEP4_WORKERS=N` sets the scoring threads (4 by default). It never changes a result.
- `STEP2_MODE=reference` and `STEP4_MODE=reference` use the slow original code, to check the compiled versions
  (`fastpairs.py`, `fastscore.py`).
- `QUIET_MODE=heard` turns on an experimental quiet check: [`QUIET.md`](QUIET.md).
- Every other setting is in `settings.py`, with its source. Change them between tests, never during one.

## The worked example: Oyster Bay

`recordings/oyster_bay/` holds colsto's recording with its two fly-overs traced by hand. The answer is public, and
some settings were chosen after seeing it, so it shows how the method works and doesn't prove that it does.

| | |
| --- | --- |
| Aircraft over the US that day | 46,314 |
| Pairs of flights that could have made both curves | 4,299 |
| Left after the quiet check | 3,044 |
| Best by sound | a wrong pair, ahead of the true one by 1% |
| Places that also explain the faint third fly-over | 2: the true one and one 134 km away, so "ambiguous" |
| The true one's distance from the microphone | 110 m, with the start 0.4 s off |

The results of the automatic runs, with and without the start time, are in the [main README](../../../README.md).

## Working on the pipeline

- Tests: `python -m pytest walkthrough/oyster_bay/us/tests` from the repository root. They use made-up data and need no
  downloads.
- Tools that run the development clips before and after a change: [`dev/README.md`](dev/README.md).
- Rules for a blind test: [`BLIND.md`](BLIND.md).
