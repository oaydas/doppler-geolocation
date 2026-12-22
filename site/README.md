# The website

A static page: `index.html`, `style.css`, `app.js` and the files in `data/`. No build step and no libraries. Open it
through any web server, because it loads its data files:

```bash
python -m http.server --directory site
```

[`pages.yml`](../.github/workflows/pages.yml) puts it on GitHub Pages, <https://oaydas.github.io/doppler-geolocation/>,
when a change to it reaches `main` of the public repository.

Its pictures come from one real run on the Oyster Bay recording, made by two scripts:

| Script | Makes | Needs |
| --- | --- | --- |
| [`tools/local.py`](tools/local.py) | `data/local.json` (two flight paths, the traced pitch, the coast), `data/hour.webp` (the spectrogram), `data/us.json` (state outlines) | the recording's spectrogram and two npm map packages named in the script |
| [`tools/day.py`](tools/day.py) | `data/tracks.webp` (every flight that day as one density picture), `data/day.json` (what each step left) | a finished run of steps 1 to 5 on `recordings/oyster_bay` |

Data credits are at the bottom of the page and in [`CREDITS.md`](../CREDITS.md). When a new run changes a number, update
the text in `index.html` too: the counts in the first list are read from `day.json`, the results section is written by
hand.
