# Aircraft Doppler geolocation

Work out where a recording was made from the planes heard in it.

**[See how it works on the website.](https://oaydas.github.io/doppler-geolocation/)**

A propeller plane's pitch falls as it passes. How and when it falls depends on where you stand, and public flight data
says where every plane was. This program takes a sound file and its date, finds the fly-overs, and searches every flight
over the lower 48 US states that day for the one place that fits.

The idea comes from colsto's video
[*I discovered a sound that leaks your exact location*](https://www.youtube.com/watch?v=UytYrhYLOKI), which came without
code. This is our own implementation.

## Run it

Install [uv](https://docs.astral.sh/uv/getting-started/installation/) and aria2 (`sudo apt install aria2`,
`brew install aria2` or `winget install aria2.aria2`). Then, from this folder:

```bash
./locate recording.flac 2024-04-06
```

That is all it needs: the sound file and its date in UTC. uv installs the Python packages and ffmpeg on the first run.
On Windows, use Ubuntu under WSL, or run `uv run --script locate ...` from Git Bash.

If you know when the recording started, say so. `--tol` is how many seconds the time may be off (15 if you leave it
out); a rough time is fine:

```bash
./locate recording.flac 2024-04-06 --start 2024-04-06T15:42:50 --tol 15
./locate recording.flac 2024-04-06 --start 2024-04-06T15:00:00 --tol 1800
```

`./locate --help` lists the rest, such as putting it all in one input file.

## What you get back

The last line is the answer, always one of three:

```
RESULT: located: 40.87535, -73.52479, recording started 2026-09-08 20:17:30 UTC (the flights at the given start time match the sound, which luck would do about 1 time in 145)
RESULT: ambiguous: 2 places fit equally well: ...
RESULT: not located: too many flights to search (...)
```

- **Located:** one place stands alone, and luck should do as well less than 1 time in 20. When the reason says "by sound
  alone", no third fly-over could check it and there is no such estimate: treat it as a guess.
- **Ambiguous:** several places explain the sound equally well, or the best one could be luck. You get its best guess.
- **Not located:** nothing fits, the recording has fewer than two usable fly-overs, or the search would take too long.

The run also makes a slide deck that goes from every flight in the country to the answer. Its path is printed at the
end; everything is kept in `~/flyover-data` (change it with `--data`).

## How long it takes

A run is planned to take 25 minutes at most on an ordinary 4-core computer, often less. The first run for a date also
downloads that day's flights, 2 to 4 GB. There is no timer: the program counts the work before each heavy step and doesn't start a
search that would go past the limit, so a recording gets the same answer on a fast computer and a slow one.

Plan for 8 GB of free memory and 12 GB of free disk for each date.

## What it needs from a recording

- At least two propeller planes, clear enough to trace. Jets roar without a steady tone and don't help.
- Low frequencies: it listens between 18 and 600 Hz.
- The right UTC date, inside the lower 48 states, with planes that broadcast their position.
- Longer is better. Our tests use 40 to 60 minutes.

## How well it works

**In a blind test it found the right place for 1 recording out of 10.** The ten were 40 minutes each, from volunteers of
Eclipse Soundscapes. It got the sound and the date. The answers were kept out of the work on the program until every run
was saved.

| Result, ten blind recordings | How many | Checked against the true place |
| --- | --- | --- |
| Located | 2 | 1 right, about 400 m off; 1 wrong, about 70 km off (a match by sound alone) |
| Ambiguous | 4 | none of the places offered was right |
| Not located | 4 | one of them because the search would take too long |

These recordings were used while building it, so they are examples and not tests:

| Recording | It was given | Result |
| --- | --- | --- |
| Oyster Bay, colsto's hour of sound | date, start time to 15 s | **located, 130 m from the microphone** |
| Oyster Bay | date, start time to 30 minutes | ambiguous; its best guess is wrong, in Texas |
| Oyster Bay | date only | ambiguous; its best guess is wrong, 53 km away |
| Oyster Bay, fly-overs traced by hand | date only | ambiguous: two places, one of them right (110 m) |
| Five 40-minute recordings used while building it | date, start time to 15 s | 1 located, and right; 3 ambiguous, with the right best guess for 2; 1 not located |
| The same five | date only | 2 ambiguous, one with the right place among its four; 3 not located, one of them because the search would take too long |

An exact start time helped in these examples, but hasn't been tested blind. The rule that makes Oyster Bay "located" was
made after seeing its answer. With only the date, expect no answer, or a wrong one, far more often than a right one.
Whatever it says, even "located", a result is a lead and not proof.

## How it works

1. **Find the fly-overs** in the spectrogram and measure each falling curve.
2. **Pair the flights:** which two real planes could have made two of those curves, and where would the microphone be?
3. **Check the quiet minutes:** drop a place if a plane passed close by and isn't heard.
4. **Compare the sound:** work out the exact curves for each place left and see how well the recording follows them.
5. **Check with the other fly-overs,** which the search never saw, and count how likely the match is by luck.

The [pipeline's README](walkthrough/oyster_bay/us/README.md) has the details.

## What is in this repository

| Folder | What it is |
| --- | --- |
| [`walkthrough/oyster_bay/us/`](walkthrough/oyster_bay/us/) | the pipeline `./locate` runs |
| [`walkthrough/oyster_bay/`](walkthrough/oyster_bay/) | the sound analysis explained step by step on the Oyster Bay recording |
| [`audio-flyover-geolocation/`](audio-flyover-geolocation/), [`flyover-locate/`](flyover-locate/) | the two packages it is built on: sound, and flight data and maps |
| [`site/`](site/) | the project's website |
| [`evaluations/`](evaluations/) | how other open projects did on the same recording: start with the [summary](evaluations/SUMMARY.md) |
| [`viz/`](viz/) | flight tracks and results as layers for QGIS, Google Earth and the browser |
| [`docs/history/`](docs/history/) | old plans and notes |


## Working on the code

```bash
python scripts/bootstrap.py                                   # a .venv with every package, and which apps are missing
python -m pytest walkthrough/oyster_bay/us/tests              # no downloads needed
ruff check .
```


## Please use it well

This is for research, for teaching how sound gives away a place, and for checking your own recordings before you post
them. Don't use it to find or follow people without their consent.

## Licence and credits

The code is under the [MIT licence](LICENSE). [`CREDITS.md`](CREDITS.md) lists everyone whose work, recordings and data
it uses, and their terms. If you publish a result, credit [adsb.lol](https://www.adsb.lol/docs/open-data/historical/) for
the flight data (ODbL 1.0).
