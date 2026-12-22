# Maps: flights and results in QGIS, Google Earth and the browser

These tools draw any day's flights and any tool's results. `./locate` doesn't need them: it makes its own slide deck.

Install what you want to use: QGIS 3.34 or newer (`winget install OSGeo.QGIS_LTR`, `brew install --cask qgis` or
[qgis.org](https://qgis.org/download/)), Google Earth Pro 7.3 (`winget install Google.EarthPro` or
`brew install --cask google-earth-pro`), Audacity 3 for spectrograms. `python scripts/bootstrap.py --install-apps`
installs them all on Windows and macOS. Run everything from the repository's top folder:

```bash
python scripts/bootstrap.py                      # a .venv with the packages; activate it as it says
python scripts/fetch_data.py all oyster_bay      # the clip, aircraft types, the day's flights (about 4 GB) and an extract
```

**1. Export layers** from the flight data and any results you have:
```bash
python viz/export_layers.py --out ~/flyover-data/viz/oyster_bay \
    --traces ~/flyover-data/adsb_us/2026-09-08/traces \
    --result flyloc=path/to/flyloc_run.json --result afg=path/to/result.json \
    --clip oyster_bay --kml
```
- `--traces` without `--bbox` draws every non-jet flight over the US. Add `--bbox LAT0,LON0,LAT1,LON1` for one region,
  or `--classes all` to include jets.
- `--result NAME=PATH` can be repeated. The result format is auto-detected: audio-flyover-geolocation `result.json`,
  flyloc `locate` JSON, dopplertrack CSV, walkthrough `ranked.json`, or any CSV/JSON with `lat`, `lon`.
- `--clip oyster_bay` adds the answer key as a layer that starts **hidden**. It is for grading only.
- `--watch 5` keeps running and rewrites the result layers whenever a result file changes. QGIS reloads them and
  Google Earth re-reads them, so you can watch a search converge.

Add `--classes all` to include jets, `--events events.json` (fly-over speed ranges measured from the audio) to
enable the speed step of the narrowing, and `--web` for the browser viewer.

**2. Open them:**
```bash
python scripts/open_map.py ~/flyover-data/viz/oyster_bay --web     # browser viewer (no install needed)
python scripts/open_map.py ~/flyover-data/viz/oyster_bay           # QGIS
python scripts/open_map.py ~/flyover-data/viz/oyster_bay --earth   # Google Earth Pro
python scripts/open_map.py ~/flyover-data/viz/oyster_bay --both
```

**Browser viewer** ([viz/web/index.html](web/index.html), deck.gl on Esri imagery):
- every aircraft that day, animated on a time slider, by class (props, helicopters, unknown, jets)
- the aircraft the answers used, all candidates, each tool's best answer
- the answer key, behind a checkbox
- a **Narrowing down** panel: how each tool cut the day's aircraft down to its answer, from
  [evaluations/funnels_oyster_bay.json](../evaluations/funnels_oyster_bay.json)
- results reload every 5 s
- tilt the view (right-drag) to see altitude

**QGIS narrowing layers.** The **Narrowing down** group holds the same track file five times, each with a
stricter filter and its line count in the legend:
1. all aircraft
2. not jets
3. speed fits a measured fly-over
4. in some tool's candidate list
5. used by a best answer

Tick them one by one to watch the field shrink. Right-click a layer, then *Filter…*, to change a step or add your
own. The fields you can filter on are `class`, `type`, `gs_med_mps`, `max_alt_m`, `t_start`, `t_end`, `ev_fit`,
`cand_tools` and `best_tools`.

**QGIS** ([viz/qgis_load.py](qgis_load.py)) shows:
- Esri World Imagery, with an OpenStreetMap layer you can switch on
- flight tracks coloured by class: prop magenta, helicopter orange, unknown green, jet grey
- the aircraft each answer used
- every candidate, coloured by tool
- each tool's best answer, labelled with its error once the answer key is shown

The candidate layers auto-refresh. This is the same kind of view colsto shows in his video.

**Google Earth Pro** shows:
- the matched aircraft as 3D, time-stamped tracks; drag the time slider to watch them pass
- sight lines from each answer to the aircraft at closest approach
- the other flights near the answers
- the answer key, in a folder that starts unchecked

Open `google_earth_live.kml`: it re-reads the data every few seconds.

**Spectrograms:**
- **Audacity.** Open the WAV and set the track to *Spectrogram* (or *Multi-view*). In *Spectrogram Settings* choose
  linear scale, 0-600 Hz and window size 16384-32768.
- **From the command line**, with audio-flyover-geolocation:
  `afg_cli.py spectrogram WAV --out rec`, then `afg_cli.py plot rec.spec.npz --t0 .. --t1 .. --fmin .. --fmax .. --out x.png`.
- **VS Code**, with the Audio Preview extension, gives a quick look inside the editor.

## Data and terms

Basemaps are Esri World Imagery (Esri's terms, attribution required) and OpenStreetMap (ODbL). Google Earth Pro is under
Google's terms. The rest is in [`CREDITS.md`](../CREDITS.md).
