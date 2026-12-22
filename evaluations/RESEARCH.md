# Deep research: aircraft-Doppler geolocation, papers and related methods

Produced by the `deep-research` workflow on 2026-11-28.
- Search: 5 search angles, 23 sources fetched, 100 claims extracted.
- Verification: 25 claims checked by 3 independent votes each; 22 confirmed, 3 refuted. Budget limits meant the
  other 75 claims were never checked, so they are not reported here.
- Synthesis: the confirmed claims were merged into the 7 findings below.

Everything below comes from the cited sources. The "Implication" lines are my reading of how each finding relates
to the four evaluations in [SUMMARY.md](SUMMARY.md).

## Executive summary

- **The physics is settled.** One microphone can recover a propeller aircraft's speed, closest-approach distance,
  closest-approach time and rest tone. The method fits a constant-velocity Doppler model to the blade-pass tone's
  time-frequency ridge. Source: the DSTO papers by Ferguson, Quinn and Lo, 1992-2014, peer-reviewed.
- **Real-world success is low, and flight data is the bottleneck.** A pre-registered Nov 2026 study
  (AircraftWitness) placed clear-pass clips within 1 km only 6-8 % of the time on GPS-timed recordings. On random
  public recordings the tools located at most 2 of 1,600. Most misses came from having no matching archived flight,
  not from a bad Doppler fit.
- **Oyster Bay is a favourable case.** It has two clear, close propeller passes, both in ADS-B, plus a third faint one.
  That is why all four projects could find the right aircraft.

## Findings

### 1. The core method: blade-pass tone, single microphone (confidence high, vote 3-0)
- **Method.**
  - Track the blade-pass line: shaft rate times the number of blades.
  - Estimate its instantaneous frequency over short windows (STFT or Wigner-Ville).
  - Fit a straight-line, constant-speed, constant-altitude model, which gives speed, closest distance and rest frequency.
- **Validation.** Ferguson & Quinn 1994 checked this against onboard records on 18 turboprop transits
  (150-250 kt, 250-1,500 ft).
- **Harmonics.** Piston engines add firing-frequency tones, and a harmonic can be stronger than the fundamental.
- **Accuracy.** None of the verified abstracts give accuracy figures.
- **Implication.**
  - Search across harmonics instead of assuming the fundamental (afg and the walkthrough already stack harmonics).
  - Score against the curved ADS-B track itself instead of trusting a straight-line fit. This is what let dopplertrack
    rank the true pair first despite a badly wrong ev2 fit.
- Sources:
  - Ferguson & Quinn 1994, *JASA* 96(2):821-827, [doi:10.1121/1.410320](https://doi.org/10.1121/1.410320)
  - Ferguson & Lo 2000, *JASA* 108(4):1763-1771, [doi:10.1121/1.1286150](https://doi.org/10.1121/1.1286150)
  - Lo & Ferguson 2014, *IEEE J. Oceanic Eng.* 39(4):607-619, [doi:10.1109/JOE.2013.2285740](https://doi.org/10.1109/JOE.2013.2285740)

### 2. Accuracy against ADS-B, and the propagation-delay bias (confidence medium, vote 3-0)
- **Accuracy.** A full nonlinear fit that models sound travel time matches ADS-B within about 3 % in speed and 12 % in height.
  - That figure comes from **only 8 steady passes** out of 40 phone recordings, 0.3-5.7 km away.
  - The fit does worse when the aircraft changes speed or height.
- **Delay bias.** Leaving out the travel time puts closest approach late by about Rmin/c (Rmin = closest slant distance,
  c = speed of sound).
  - That is about 1 s at 0.3 km and about 17 s at 5.7 km, which means hundreds of metres along the track.
  - With the delay modelled, acoustic and ADS-B closest-approach times agree within 1-2 s.
- **Study limits.** The ridges were traced by hand and noisy recordings were excluded.
- **Implication.**
  - All four projects model the delay; that should stay non-negotiable.
  - A 3-10 % speed tolerance is realistic. flyloc's hard speed/distance cut-offs and the walkthrough's ±25 % window
    sit on either side of it, and both caused trouble in our runs.
- Sources:
  - Pathak, Rakestraw & Singh, [arXiv:2611.12033](https://arxiv.org/pdf/2611.12033) (Nov 2026 preprint)
  - Drozdov et al. 2020, *Moscow Univ. Phys. Bull.* 75:459-464, [doi:10.3103/S0027134920050082](https://doi.org/10.3103/S0027134920050082) (abstract only)

### 3. Real-world hit rates are low (confidence medium, vote 3-0)
- **Pre-registered test at 24 new places.**
  - The best of three locators placed clear-pass clips within 1 km at 4 places, where chance predicts 0.57
    (p = 0.0065 after correcting for picking the best).
  - It placed **none** when the clock was wrong or the audio swapped.
- **360 GPS-timed clips from the Australian Acoustic Observatory.** Only 6 % (reference locator) and 8 %
  (dopplerprint) were placed within 1 km.
- **Why it misses.** For 241 of the 360, no matching archived flight was found.
- **1,600 random public recordings.** At most 2 were placed.
- **Every hit.** Each had a propeller aircraft or helicopter within 10 km.
- **Implication.**
  - Coverage, not fit precision, is the main failure.
  - Build null controls into regression tests: time shift, swapped audio, and a box that doesn't contain the answer.
    dopplertrack's p-value verdict and moved-box check already do this; make it standard.
  - This also tempers the camera-regression plan: most real clips will legitimately return "not located".
- Source: Atallah, "AircraftWitness: How Often Aircraft Can Locate Recordings", [arXiv:2611.08791](https://arxiv.org/pdf/2611.08791)
  (Nov 2026 preprint). It also names other locators, **dopplerprint** and **Unheard**, that we have not evaluated.

### 4. Atmosphere and engine error sources (confidence medium, vote 3-0)
- **Sound speed.** Fixing sound speed at 340 m/s without a temperature correction gives about 1.7 % error per 10 K.
  Speed and distance scale linearly with sound speed.
- **Wind and RPM.**
  - Wind is usually not modelled, so the fitted speed is compared with ADS-B ground speed.
  - Engine or propeller RPM changes break the constant-tone assumption.
- **Refraction.** Upward refraction (upwind, or under a temperature lapse) caused a shadow zone about 1 km from a
  helicopter at 40 m. Beyond it, 100-200 Hz energy fell well below spherical-spreading predictions, and the effect
  depended on direction.
- **Implication.**
  - Feed in local temperature and wind, for example from METAR. None of our runs did; afg and flyloc used a default
    343 m/s.
  - Let the rest frequency drift slowly.
  - Expect one side of a pass to drop out, and weight ridge points by signal-to-noise. This is plausibly the cause of
    the ev2 tail dropout after about 3,097 s seen by every pipeline, but that link was not tested.
- Sources:
  - arXiv:2611.12033 §5
  - Brienzo (MIT Lincoln Lab), NASA NTRS [N91-16697](https://ntrs.nasa.gov/api/citations/19910007384/downloads/19910007384.pdf)

### 5. ADS-B barometric altitude is not true height (confidence medium, vote 3-0)
- **The study.** Only 8.7 % of barometric-vs-geometric deviations were under 245 ft. That is from the abstract only,
  and the sample was probably high-altitude airliners.
- **Size of the correction.** About 27 ft per hPa of pressure (QNH) offset, plus about 4 % per 10 °C off standard
  temperature.
- **Implication.**
  - Prefer GNSS geometric altitude, corrected from the WGS84 ellipsoid to sea level and then terrain.
  - Otherwise correct baro altitude with QNH.
  - afg defaults to geometric altitude (QNH left at 1013.25). The walkthrough and dopplertrack use terrain tiles.
    Keep both habits.
- Source: Syd Ali & Taib 2019, *J. Navigation* 72(5):1140-1158, [doi:10.1017/S0373463319000201](https://doi.org/10.1017/S0373463319000201)

### 6. Mains hum (ENF) fixes time, not location (confidence high, vote 3-0; one sub-claim 2-1)
- **What ENF is.** Electrical network frequency: the mains hum around 50/60 Hz drifts in the same pattern across a
  whole grid.
- **What it gives.**
  - It identifies the grid: 77-82 % correct for audio, against about 96 % for direct power recordings, on the SP Cup 2016 data.
  - Within a grid, matching against concurrent reference recordings narrowed one city pair to about 24 miles.
  - It needs audible hum, so outdoor or battery-powered recordings may have none.
- **Implication.** Use ENF to check or recover the recording timestamp. That matters for choosing ADS-B tracks, and
  it would help with live-camera clips whose clocks were off by ±10 s. Use it as a coarse prior or cross-check, not
  as a locator.
- Sources:
  - Garg, UMD PhD 2013, [drum.lib.umd.edu/handle/1903/14790](https://drum.lib.umd.edu/handle/1903/14790)
  - Chowdhury & Sarkar, [arXiv:1912.09428](https://arxiv.org/abs/1912.09428)
  - Garg, Hajj-Ahmad & Wu, [arXiv:2105.00668](https://arxiv.org/abs/2105.00668)
  - Hajj-Ahmad, Garg & Wu, ICASSP 2013
  - Ngharamike et al. 2025, *Sci. Rep.* 15:19614, [doi:10.1038/s41598-025-89184-w](https://doi.org/10.1038/s41598-025-89184-w)

### 7. OpenSky history is long but gated (confidence high, vote 3-0)
- **Coverage.** The Trino `state_vectors_data4` table has data since 2013 and `flights_data4` since 2016.
  Early coverage is sparse and mostly European, and low-altitude GA is often missing.
- **Access.** Free access is for university, government and aviation-authority research. Everyone else needs a licence.
- **Implication.** adsb.lol stays the practical source, and a hobby or commercial pipeline may not qualify for OpenSky.
  Merging sources could reduce coverage gaps, but that is an open question, below.
- Source: [OpenSky Trino docs](https://openskynetwork.github.io/opensky-api/trino.html)

## Refuted in voting (unconfirmed as stated, not disproven)
- "ENF cannot narrow location below grid scale": 0-3. Finding 6 shows coarse within-grid ranging is possible.
- "Ground-reflection multipath is a significant error source" (from the Drozdov abstract): 1-2.
- "A Fast Field Program model driven by measured sound-speed profiles reliably predicts audibility": 1-2.

## Not covered: no verified claims
The research found sources on these but verified no claims, so draw no conclusions from this report:
- adsb.lol, ADS-B Exchange and FlightAware coverage and licensing (pages were fetched, claims not verified)
- MLAT, non-ADS-B aircraft, and the FAA's privacy (PIA) ICAO addresses
- How codecs (Opus, AAC, MP3) affect narrow tones. This matters: the Oyster Bay clip itself is Opus from YouTube.
- Thunder or lightning geolocation
- Critiques of colsto's method, and countermeasures

**Leads worth a look (fetched, not verified):**
- [github.com/cbonitz/doppler-experiments](https://github.com/cbonitz/doppler-experiments)
- [github.com/lizTheDeveloper/flyover-scrub](https://github.com/lizTheDeveloper/flyover-scrub) (by its name, likely a countermeasure tool)
- dopplerprint and Unheard (from AircraftWitness)
- [Schneier](https://www.schneier.com/blog/archives/2026/11/pinpointing-location-of-videos-from-background-airplane-sounds.html)
  and [Simon Willison](https://simonwillison.net/2026/Nov/3/a-sound-that-leaks-your-exact-location/) on the method
- [FAA ADS-B privacy page](https://www.faa.gov/air_traffic/technology/equipadsb/privacy)

## Open questions from the research
1. How much do lossy codecs at phone and social-media bitrates distort blade-pass tones and closest-approach estimates?
2. How much of the "no matching flight" failure is coverage (low GA, non-equipped aircraft, privacy addresses,
   MLAT-only) versus the choice of archive? Does merging adsb.lol, ADS-B Exchange and OpenSky raise hit rates?
3. What error does a temperature- and wind-corrected retarded-time fit against curved ADS-B tracks achieve on
   **unselected** recordings? Can ground-reflection interference be used for height?
4. Which countermeasures actually defeat the method, and can they be detected?

## Caveats
- The two most relevant modern results (AircraftWitness and Pathak et al.) are Nov 2026 arXiv preprints, not
  peer-reviewed, with small samples.
- Drozdov 2020 and Syd Ali & Taib 2019 were read from abstracts only.
- The refraction evidence is a single conference paper from about 1990.
- Only 25 of 100 extracted claims were verified, because of the workflow's budget.
