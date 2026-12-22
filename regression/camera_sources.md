# Public fixed cameras with audio as regression recordings: feasibility survey

Survey date: 2026-11-28 02:30–03:05 UTC (evening of 2026-11-27 in North America).
Question: can we get real audio, with a known location and a trustworthy UTC clock, from public fixed-location live cameras? We would use it as regression input for the propeller-aircraft Doppler geolocation pipelines in this repo.

Everything here was observed with `ffprobe`/`ffmpeg` 8.1.1 and `yt-dlp` 2026.11.23. Anything not checked is marked as such. No audio was synthesized. Audio files live only under `~/flyover-data/cam_audio/` and are not in git.

## TL;DR

1. **Agency traffic cameras (God's Eye View's camera layer) have no audio.** 0 of 28 reachable streams had an audio track: DelDOT 8/8, Statens vegvesen 8/8, Caltrans 4/8 (the other 4 returned 404), TfL JamCam clips 8/8. All are H.264 video only. Most other packs serve JPEG stills, which cannot carry audio, and Taiwan serves MJPEG, which can't either. **This route is dead for audio.**
2. **YouTube live streams always have an audio track, but often it is digital silence.** 14/14 candidates had an AAC 44.1 kHz stereo track. In 60 s recordings, though, 4 of 5 "harbour/airport" streams were **all-zero samples** (volumedetect -91 dB). These were Oxnard airport KOXR, Friday Harbor, Trinidad Harbor and Waukegan Harbor. An `ffprobe` "has audio" check is therefore **not** sufficient; a level check is required.
3. **Streams with real ambient sound exist, but most of the best-sounding ones forbid recording.** These include all Virtual Railfan railcams, StreamTime LIVE (Lake Hood seaplane base, Keokuk lock), LIVE Trains (Essex MT) and Friends of Big Bear Valley. With usable terms and real sound we have **Duluth Harbor Cam** (2 streams, personal-use short clips permitted) and **Lorain Port & Finance Authority** (2 streams, no stated restriction, but the audio is clipped).
4. **Timing is the hard blocker.** YouTube HLS segments carry `EXT-X-PROGRAM-DATE-TIME`, but against a common, NTP-checked wall clock the stamps differed **per stream by about −9.5 s to +9.6 s**. Absolute UTC on these clips is uncertain to roughly ±10 s unless each stream is calibrated. The Doppler pipelines need about 1 s or better.
5. **YouTube's Terms of Service** restrict downloading streams without YouTube's or the rights holder's permission. This applies to every YouTube source here and is a decision for the user before any longer recordings (see BLOCKERS).

---

## 1. Camera index from God's Eye View (gods-eye-view, MIT)

Cloned with `--depth 1` to `~/flyover-data/repos/gods-eye-view` (commit `6e9aad0e`, 2026-11-27). Read `DATA_SOURCES.md` and `server/providers/cctv/{constants,sources,taiwan,quebec}.js`. The app was not run. "GEV uses" is the feed type the app registers; "Catalog also has" lists video links the agency publishes that GEV ignores.

| # | Source | Region | Camera-list endpoint | lat/lon | Stream type (GEV uses → catalog also has) | Key | Terms (as recorded by GEV) | Audio checked? |
|---|---|---|---|---|---|---|---|---|
| 1 | City of Austin Open Data | Austin TX | `data.austintexas.gov/api/views/b4k4-adkb/rows.json` | yes | JPEG still | no | City of Austin Open Data ToU | n/a (stills) |
| 2 | TxDOT ITS | Texas (25 districts) | `its.txdot.gov/its/DistrictIts/GetCctvStatusListByDistrict?districtCode=` | yes | JPEG (base64 in JSON) | no | "Public TxDOT traffic camera data" | n/a |
| 3 | **Caltrans** | California | `cwwp2.dot.ca.gov/data/dN/cctv/cctvStatusDNN.json` | yes | JPEG → **HLS** `streamingVideoURL` (`wzmedia.dot.ca.gov/.../playlist.m3u8`) for 464 of 1,049 cams in D3+D4 | no | "Public Caltrans traffic camera data" | **yes** |
| 4 | **TfL JamCams** | London | `api.tfl.gov.uk/Place/Type/JamCam` | yes | JPEG → **MP4** clip `videoUrl` (889/889) | optional app key | "Powered by TfL Open Data" (attribution required) | **yes** |
| 5 | Ontario 511 | Ontario | `511on.ca/api/v2/get/cameras` | yes | JPEG | **developer key** | OGL – Ontario | n/a |
| 6 | Fintraffic Digitraffic | Finland | `tie.digitraffic.fi/api/weathercam/v1/stations` | yes | JPEG | no (Digitraffic-User header) | CC BY 4.0 | n/a |
| 7 | DriveBC | British Columbia | `www.drivebc.ca/api/webcams/` | yes | JPEG | no | OGL – BC | n/a |
| 8 | City of Ottawa | Ottawa | `traffic.ottawa.ca/map/service/camera` | yes | JPEG | **certificate** for frames | registered access | n/a |
| 9 | Taiwan Freeway / Highway Bureau | Taiwan | `tisvcloud.freeway.gov.tw/history/motc20/CCTV.xml`, `thbapp.thb.gov.tw/opendata/` | yes | still / **MJPEG** | no | OGDL Taiwan v1.0 | MJPEG has no audio channel; not probed |
| 10 | Oregon TripCheck (world pack) | Oregon | bundled `config/cctv_sources.world-image-cameras.json` | yes | JPEG | no | ODOT allows use with credit | n/a |
| 11 | MLIT river cameras (world pack) | Japan | same bundled file | yes | JPEG | no | MLIT site terms | n/a |
| 12 | Tallinn ristmikud | Tallinn | bundled `config/cctv_sources.tallinn.json` | yes | JPEG | no | City of Tallinn | n/a |
| 13 | Transpordiamet Tarktee | Estonia | `tarktee.transpordiamet.ee/api/v1/datex/roadCameraLocations` | yes | JPEG | no | public | n/a |
| 14 | Warendorf Marktplatz | Germany | bundled `config/cctv_sources.warendorf.json` | yes | JPEG | no | municipal | n/a |
| 15 | Live Traffic NSW | NSW, Australia | `data.livetraffic.com/cameras/traffic-cam.json` | yes | JPEG | no | CC BY 4.0 | n/a |
| 16 | Open Calgary | Calgary | `data.calgary.ca/resource/k7p9-kppz.json` | yes | JPEG | no | City of Calgary open data | n/a |
| 17 | Servei Català de Trànsit | Catalonia | `www.gencat.cat/transit/opendata/cameres.xml` | yes | JPEG/GIF | no | open data | n/a |
| 18 | Vegagerðin (IRCA) | Iceland | `gagnaveita.vegagerdin.is/api/vefmyndavelar2014_1` | yes | JPEG | no | CC BY 4.0 | n/a |
| 19 | Hong Kong TD | Hong Kong | `static.data.gov.hk/td/traffic-snapshot-images/code/Traffic_Camera_Locations_En.xml` | yes | JPEG | no | DATA.GOV.HK terms | n/a |
| 20 | **Statens vegvesen** | Norway | `ogckart-sn1.atlas.vegvesen.no/ogc/features/v1/collections/datex_3_1:CctvSimple/items` | yes | **HLS** (145 of 923 cams) + JPEG | no | NLOD 2.0 (attribution) | **yes** |
| 21 | Autostrada del Brennero A22 | Italy | `tourism.api.opendatahub.com/v1/WebcamInfo?source=a22` | yes | JPEG | no | Open Data Hub | n/a |
| 22 | **DelDOT** | Delaware | `tmc.deldot.gov/json/videocamera.json` | yes | **HLS** `video.deldot.gov/live/*/playlist.m3u8` (363 of 374 cams active) | no | "public availability is not a blanket redistribution license; confirm DelDOT terms" | **yes** |
| 23 | King County DOT | King County WA | ArcGIS `TRAFFICCAMERA_POINT_2029` FeatureServer | yes | JPEG | no | KCGIS terms | n/a |
| 24 | Toronto RESCU | Toronto | `opendata.toronto.ca/.../tmcearthcameras.json` | yes | JPEG | no | Open Government Licence – Toronto | n/a |
| 25 | WSDOT Travel Center | Washington | `data.wsdot.wa.gov/travelcenter/Cameras.json` | yes (EPSG:3857) | JPEG | no | travel-info disclaimer, "low volume" | n/a |
| 26 | Lithuania eismoinfo | Lithuania | in `lithuania.js` (not read in detail) | yes | JPEG | — | not read | n/a |
| 27 | **Québec 511 (MTQ)** | Québec | bundled `public/quebec-cameras.json` (CC BY 4.0 locations) | yes | link only → 5 s **MP4** clip (`quebec511.info/Carte/Fenetres/camera.ashx?id=&format=mp4`, opt-in) | no | GEV: "Québec 511's terms for embedding its clips … unconfirmed" | tried: **403** (see Blockers) |

**Excluded (terms forbid this use without written permission/agreement; not probed):**

| Source | Reason (from GEV `DATA_SOURCES.md`) |
|---|---|
| FL511 (Florida DOT) | "individual personal use only; any other use needs FDOT's express written consent" |
| Houston TranStar | disclaimer prohibits copying/distribution and external framing "without TxDOT's prior written permission" |
| NYC DOT TMC | "requires developers to sign a data-sharing agreement" |

## 2. Audio check on agency video streams (metadata only)

Method: random sample of 8 cameras per source with a video URL (seed 7), then `ffprobe -show_entries stream=codec_type,codec_name,...` on the stream URL. Catalogs were downloaded 2026-11-28 ~02:35 UTC. Raw results are in `flyover-data\cam_audio\probe_dot.tsv`.

| Source | Cameras with video in catalog | Probed | Reachable | **With audio** | Streams seen |
|---|---|---|---|---|---|
| DelDOT HLS | 363 / 374 | 8 | 8 | **0** | `h264 video` + `timed_id3 data` |
| Statens vegvesen HLS | 145 / 923 | 8 | 8 | **0** | `h264 video` |
| Caltrans HLS (D3+D4) | 464 / 1,049 | 8 | 4 | **0** | `h264 video` + `timed_id3 data`; 4 returned `404 Not Found` |
| TfL JamCam MP4 | 889 / 889 | 8 | 8 | **0** | `h264 video` |
| Québec 511 MP4 | 680 (MTQ) | 4 | 0 | n/a | `403 Forbidden` |
| JPEG/MJPEG packs (all others) | — | 0 | — | n/a | format has no audio |

Conclusion: transport-agency cameras are silent by design, so this route can't supply audio.

## 3. Second pool: public live streams meant to be heard

Candidates were found with YouTube's live filter via `yt-dlp` (venv at `~/flyover-data/tools/ytdlp-venv`, not the global Python). The steps per stream:

1. `yt-dlp -g -f 233/234/bestaudio` to get the audio-only HLS rendition.
2. `ffprobe` to confirm the track.
3. A 10 s `ffmpeg -af volumedetect -f null -` **level check that writes nothing to disk.**

Terms were read from each video description, plus Virtual Railfan's linked policy page. Pins are OSM Nominatim geocodes of the landmark the description names, or the Google Maps link the description gives.

Notes on the columns:
- **Level** is `mean / max` dB from the 10 s check. A reading of −91/−91 is volumedetect's floor, i.e. all-zero samples.
- **Pin confidence:** *High* means the description names the building or gives a map pin, so the error is ≲150 m. *Med* means a named landmark whose exact mount isn't known, ≲1 km. *Low* means town level.

| YouTube id | Stream | Channel | Track | Level 10 s | Pin (lat, lon) & confidence | Terms in description | Status |
|---|---|---|---|---|---|---|---|
| `HPS48TMmNag` | Duluth Canal Cam | Duluth Harbor Cam | AAC 44.1k st | (60 s rec) −45.3 / −25.3 | 46.77983, −92.09252: Lake Superior Maritime Visitor Center roof, named in desc. **High** | "short video clips for personal use only are permitted"; commercial recording needs consent | **usable (personal/research)** |
| `a-ADUhRp0yk` | South Pier Lighthouse Cam | Duluth Harbor Cam | AAC | −48.0 / −35.3 | 46.78007, −92.08770: Duluth South Breakwater Outer Light. **Med** (mount not stated) | same as above | **usable (personal/research)** |
| `1MVB3fgg7kg` | Port Lorain Lake Erie cam "WITH AUDIO" | Lorain Port & Finance Authority | AAC | −14.9 / −1.1 | Lorain harbour, ~41.48, −82.19. **Low–Med** (desc says Port Lorain, no mount) | none stated | usable, **clipped** |
| `AinDIqEXEu4` | Lorain Lighthouse Cam with Audio | Lorain Port & Finance Authority / Visitors Bureau | AAC | −8.2 / 0.0 | 41.48105, −82.19526: Lorain Harbor Light (the camera overlooks it, mount unknown). **Med** | none stated | usable terms, **badly clipped** |
| `MfqAgiqY4-0` | Oxnard Airport KOXR weather cam | Axis Air FBO | AAC | **silent** (60 s rec −91) | 34.20009, −119.20789: KOXR (FBO on field). **Med** | none stated | silent track |
| `pr2p_uvmXh8` | Port of Friday Harbor | Port of Friday Harbor | AAC | **silent** | 48.53798, −123.01567: Port of Friday Harbor. **Med** | none stated | silent track |
| `aa_6w790XKg` | Trinidad Harbor | Trinidad Rancheria | AAC | **silent** | 41.05561, −124.14718: Trinidad Pier. **Med** | none stated | silent track |
| `idY4GyCj5Jk` | Waukegan Harbor | MTS | AAC | **silent** | 42.36336, −87.82368: Waukegan Harbor. **Low** (no desc) | none stated | silent track |
| `EbVlhVeD3jA`, `05WivhRmKq4`, `sThx7mQM3Uc` | Duluth Bayfront / Harbor / Two Harbors boat launch | Duluth Harbor Cam | AAC | silent | — | as Duluth | silent track |
| `F8gs3_dMQw8` | Parry Sound Town Docks (floatplane base town) | Ardco Security | AAC | −90.3 / −69.5 (near-silent) | — | not read | near-silent |
| `wSBp4zkIXwo`, `NCzKkn0wD30`, `cWmaav9cZ5k`, `O-eSEvygfmI`, `o4fKtgPVpoU`, `_g9PXvCGbNY` | L'Anse marina, UW Lake Washington, Sinclair Inlet, Barefoot Marina, Dornan's (Grand Teton), Val d'Isère | various | AAC | all silent | — | not read | silent track |
| `J7ZrIDvqlic` | Brooks Falls, Katmai (explore.org) | explore.org | AAC | −32.1 / −18.4 | — | not read | skipped: solar-powered, "live whenever we have enough sun", so at night in November the audio may not be live |
| `61pi8UjLOlo` | Lake Hood Seaplane Base (world's busiest seaplane base) | StreamTime LIVE | AAC | −27.5 / −16.6 | 61.18403, −149.97192 (Lake Hood SPB; host = Alaska Aviation Museum). **Med** | "DUPLICATION … STRICTLY PROHIBITED WITHOUT PERMISSION … available for licensing" | **excluded by terms** (sample deleted) |
| `GXsEbZaj0bU` | Mississippi Lock 19, Keokuk IA | StreamTime LIVE | AAC | −36.2 / −22.4 | — | same StreamTime notice | excluded by terms |
| `X-ir2KfXMX0` | La Plata MO railcam (fixed east) | Virtual Railfan | AAC | −24.0 / −8.4 | 40.02915, −92.49387 (Amtrak station map link in desc). **High** | VR policy: recording "strictly prohibited without prior consent" | **excluded by terms** (sample deleted) |
| `23tmCNeFh7A`, `2blgPhEGUy0`, `jRvnO7D-FpA`, `p9CJkmVgxp0` | Kearney NE, Spokane WA, Princeton IN, Cheyenne WY railcams | Virtual Railfan | AAC | −46.6 / −49.5 / −39.3 / −30.5 mean | Kearney 40.69638, −99.08193; Spokane 47.65518, −117.42420 (map links in desc). **High** | as above | excluded by terms |
| `AspLvGaVG-4` | Essex MT railcam (Izaak Walton Inn, Marias Pass) | LIVE Trains | AAC | −28.1 / −8.5 | Izaak Walton Inn (Nominatim found no match; not pinned) | "cannot be copied, hosted or streamed elsewhere without explicit permission" | **excluded by terms** (sample deleted) |
| `B4-L2nfGcuE` | Big Bear bald eagle nest | Friends of Big Bear Valley | AAC | −30.8 / −18.4 | nest location intentionally vague. **Low** | "Any public use … requires prior approval" | excluded by terms |

Big-airport plane-spotting streams (LAX, LGA, SFO, Heathrow, etc.) were deliberately not considered. They are jet-dominated and usually overlay ATC audio.

## 4. Sample clips (60 s each)

Recorder: `~/flyover-data/tools/hls_audio_record.py`. It starts at the live edge of the audio-only HLS rendition (itag 233, AAC 44.1 kHz stereo, 5 s segments) and logs for every segment:
- media sequence number
- `EXT-X-PROGRAM-DATE-TIME`, carried forward by `EXTINF`
- discontinuity flag and discontinuity sequence
- bytes
- wall-clock fetch time from the system clock

It re-resolves the URL and logs `sequence_gap` / `playlist_error` events if anything drops. Outputs per clip:
- `<id>.ts`: raw segments
- `<id>.m4a`: stream copy, the master clip
- `<id>.wav`: 16 kHz mono, for analysis
- `<id>.seglog.json`
- `<id>.spec.png`: 0–500 Hz spectrogram, 8192-pt FFT at 16 kHz, from `tools\spectrogram.py`

System clock check at 03:02 UTC: `w32tm /stripchart` offset +0.29…+0.30 s against both time.windows.com and time.nist.gov.

All 8 clips: 12 segments, 60.0 s, **no sequence gaps, no discontinuities, no re-resolves** during the 60 s.

| Clip | Wall start (UTC, before URL resolve) | First segment PDT | PDT − fetch skew (s)* | sha256 (m4a) | What the spectrogram shows |
|---|---|---|---|---|---|
| `HPS48TMmNag` Duluth Canal | 2026-11-28T02:49:24.187Z | 02:49:27.902 | +1.4 … +2.9 | `829345d3…bc7df` | Real ambient sound, RMS −45 dBFS. Broadband rumble < 40 Hz (wind/traffic). Harmonic stacks (~125/250/375 Hz) slowly rising over 5–10 s, probably road vehicles. Steady line ≈315 Hz. Background ≈ −55 dB/bin at 200–500 Hz. **Prop tones plausible if loud.** |
| `a-ADUhRp0yk` Duluth South Pier | 2026-11-28T02:59:24.895Z | 02:59:41.098 | −9.5 … −7.9 | `5b2d0dd9…245a5` | Real ambient sound, RMS −44 dBFS. Many gently curving tones 100–300 Hz lasting 3–10 s. Steady hum line ≈136 Hz. Broadband transient at ~18 s. **Source of the curving tones not identified: worth checking against ADS-B.** |
| `1MVB3fgg7kg` Port Lorain | 2026-11-28T02:59:24.910Z | 02:59:30.274 | −0.8 … +2.4 | `e9e53bdf…ae9feb49` | Wind-dominated: energy < 60 Hz with impulsive broadband gusts, **clips to full scale**. Mains-hum line ≈ 60 Hz. Quiet above 100 Hz between gusts. |
| `AinDIqEXEu4` Lorain Lighthouse | 2026-11-28T02:59:24.584Z | 02:59:36.568 | −5.4 … −4.1 | `c6efe0da…50995989` | Very loud (RMS −8 dBFS), **clipped**. Sustained bands 120–175 Hz and 300–340 Hz with vertical striations. I could not tell from the plot whether it is wind on the mic, surf or added music; a human should listen. Unusable for faint tones as-is. |
| `MfqAgiqY4-0` Oxnard KOXR | 2026-11-28T02:47:42.954Z | 02:47:47.806 | +1.0 … +4.7 | `ce89d1d8…5a80532f` | **All-zero samples** (−91 dB). Blank spectrogram. |
| `pr2p_uvmXh8` Friday Harbor | 2026-11-28T02:47:42.786Z | 02:47:41.265 | +8.2 … +9.6 | `ec526aa5…bc53684` | **All-zero samples** |
| `aa_6w790XKg` Trinidad Harbor | 2026-11-28T02:49:23.694Z | 02:49:30.536 | −0.4 … +0.7 | `89cb2d5d…a23b5a1d` | **All-zero samples** |
| `idY4GyCj5Jk` Waukegan Harbor | 2026-11-28T02:49:24.066Z | 02:49:27.578 | +1.2 … +2.5 | `ab05bb55…85feb23` | **All-zero samples** |

\* `fetched_utc − (PDT + EXTINF)`: how long after the PDT-stamped segment end our client received it. A **negative** value means the segment reached us *before* its stamped end time, so that stream's PDT clock runs ahead of real UTC. The spread across streams recorded at the same moment on the same NTP-synced machine is about 19 s. **PDT is not a common UTC reference.**

Full hashes, of both `.ts` and `.m4a`, are in each `*.seglog.json`. Samples deleted because of terms: Lake Hood, La Plata, Essex MT. Level measurements for those were kept; the audio was not.

## 5. Draft clip manifest format

One JSON object per clip (JSON Lines file, e.g. `regression/camera_clips.jsonl`; audio stays outside git):

```json
{
  "clip_id": "duluth-canal-20261128T024927Z",
  "audio_path": "~/flyover-data/cam_audio/HPS48TMmNag.m4a",
  "sha256": "829345d3400049519c32891da7b076c5b65ab2ee5c5a8184e5fab83439fbc7df",
  "codec": "aac 44100 Hz stereo (YouTube itag 233), stream copy",
  "source": {
    "kind": "youtube_live",
    "url": "https://www.youtube.com/watch?v=HPS48TMmNag",
    "operator": "Duluth Harbor Cam",
    "terms_excerpt": "Photos and short video clips for personal use only are permitted.",
    "terms_checked_utc": "2026-11-28T02:55Z"
  },
  "location": {
    "lat": 46.77983, "lon": -92.09252, "alt_m": null,
    "method": "Nominatim geocode of building named in stream description (Lake Superior Maritime Visitor Center, 600 S Lake Ave); camera is on its roof",
    "confidence": "high",
    "radius_m": 150
  },
  "timing": {
    "wall_clock_start_utc": "2026-11-28T02:49:24.187Z",
    "first_segment_pdt_utc": "2026-11-28T02:49:27.902Z",
    "pdt_vs_fetch_skew_s": [1.4, 2.9],
    "host_ntp_offset_s": 0.30,
    "utc_reference": "first_segment_pdt_utc",
    "utc_uncertainty_s": 10.0,
    "calibration": null
  },
  "duration_s": 60.0,
  "segments": {"count": 12, "seq_first": null, "gaps": [], "discontinuities": 0, "reconnects": 0,
               "log": "HPS48TMmNag.seglog.json"},
  "audio_quality": {"silent": false, "rms_dbfs": -45.3, "clipped": false,
                    "notes": "wind/traffic rumble <40 Hz; vehicle harmonics; 315 Hz line"},
  "ground_truth": {"adsb_source": "adsb.lol daily archive 2026-11-28", "expected_aircraft": [], "checked": false}
}
```

Rules this format encodes:
- Every gap or reconnect lands in `segments.gaps`, with sequence numbers and the PDT on either side. This exists because of the railcam failure mode where a 107 s drop broke timing.
- `utc_uncertainty_s` stays large until a `calibration` entry exists, for example "aircraft N123 closest approach per ADS-B at T, observed at clip time t, offset = …".
- `audio_quality.silent` is computed from samples (`volumedetect`), never assumed from the presence of a track.

## 6. Recommendations

1. **Short term (no permissions needed): Duluth Harbor Cam, Canal Cam `HPS48TMmNag` and South Pier `a-ADUhRp0yk`.** Both have real, unclipped ambient audio at about −45 dBFS RMS. Canal Cam has a high-confidence pin. Sky Harbor Airport (DYT, a GA and seaplane field on Park Point, 46.7225, −92.0437) is about 7 km SE, and Duluth International (DLH) has GA and military traffic. Their terms allow short personal-use clips only, so treat any hour-long or published use as needing DHC's consent.
2. **Feasibility check before investing more: compare today's two Duluth clips against the adsb.lol archive for 2026-11-28**, available after the day closes, for 02:49–02:51 and 02:59–03:01 UTC. If a prop aircraft passed near Canal Park, its Doppler curve tells us whether the audio is good enough. It also gives a calibration of that stream's PDT offset.
3. **Best acoustic sites are permission-gated.** Lake Hood Seaplane Base (StreamTime, about 190 flights/day, live audio −27 dB) and the Virtual Railfan rural railcams (La Plata MO has a high-confidence map pin and clean audio) are the strongest candidates. Both channels explicitly offer licensing or consent. Asking them is worth it, but that is the user's decision and an outward-facing message, so I sent nothing.
4. **Lorain Port Authority streams:** fine on terms, but both clip. Usable only if a gain change is requested from the operator; not recommended as is.
5. **Avoid assuming audio from metadata.** Every YouTube stream has an AAC track; many are silent filler. Always run the 10 s level check first.
6. **The gold-standard alternative is to own the microphone.** A self-recorded clip with a GPS-disciplined clock at a known location avoids every timing and terms blocker below. Public camera audio is a supplement, not a replacement.

---

## BLOCKERS

Exact error text or quotes are reproduced as observed.

1. **Agency traffic cameras have no audio.** ffprobe on 28 reachable DelDOT, Vegvesen, Caltrans and TfL streams listed only `h264,video` (and `timed_id3,data`). No `audio` stream in any of them.
2. **Caltrans HLS partially offline.** 4 of 8 sampled cameras returned:
   `https://wzmedia.dot.ca.gov/D4/S880_at_Paseo_Grande_OC.stream/playlist.m3u8: Server returned 404 Not Found` (likewise `W580_Upper_Deck_Pier_16`, `D3/5_Elk_Grove_OC_SAC5_SB`, `D4/N101_at_Ignacio_Bl`).
3. **Québec 511 clips refuse non-browser clients:**
   `https://www.quebec511.info/Carte/Fenetres/camera.ashx?id=4103&format=mp4: Server returned 403 Forbidden (access denied)` (same for ids 4000, 3626, 4028). Not worked around. GEV also notes the embedding terms are unconfirmed.
4. **Silent audio tracks on YouTube.** KOXR, Friday Harbor, Trinidad, Waukegan, Duluth Bayfront/Harbor/Two Harbors, L'Anse, UW Lake Washington, Sinclair Inlet, Barefoot Marina, Dornan's and Val d'Isère all returned `mean_volume: -91.0 dB max_volume: -91.0 dB` (all-zero samples) despite having an `aac,audio,44100,2` track.
5. **Recording prohibited by stream terms** (quotes from video descriptions or linked policy):
   - Virtual Railfan: "Recording, duplication, distribution or re-streaming Virtual Railfan, Inc. content is strictly prohibited without prior consent of Virtual Railfan." (virtualrailfan.com/recording)
   - StreamTime LIVE: "DUPLICATION OF OUR FOOTAGE IS STRICTLY PROHIBITED WITHOUT PERMISSION."
   - LIVE Trains: "Footage cannot be copied, hosted or streamed else where without the explicit permission from Live Trains Entertainment LLC unless it falls under Fair Use laws"
   - Friends of Big Bear Valley: "Any public use of the live video or screen captures, requires prior approval"
   - Duluth Harbor Cam (permissive but limited): "Photos and short video clips for personal use only are permitted." Commercial recording or re-streaming needs consent.
6. **YouTube Terms of Service.** These prohibit accessing or downloading content by means other than YouTube's own player unless YouTube or the rights holder permits it. This covers every YouTube source here, including the Duluth and Lorain clips. The 60 s samples were made because the task asked for them. **Whether to do longer captures needs the user's decision**, ideally backed by written consent from the stream operator.
7. **Timing: PDT is not a common UTC.** Measured `fetched_utc − (PDT + EXTINF)` per stream:
   - Friday Harbor +8.2…+9.6 s
   - KOXR +1.0…+4.7 s
   - Duluth Canal +1.4…+2.9 s
   - Waukegan +1.2…+2.5 s
   - Port Lorain −0.8…+2.4 s
   - Trinidad −0.4…+0.7 s
   - Lorain Lighthouse −5.4…−4.1 s
   - Duluth South Pier −9.5…−7.9 s

   Host clock was +0.29…+0.30 s versus time.windows.com and time.nist.gov. Negative values are physically impossible against true UTC, so those encoders' PDT clocks run ahead. Without per-stream calibration, absolute time is only good to about ±10 s, and the camera-to-YouTube capture latency is unknown. Discontinuity sequence counters (e.g. KOXR 4596, Duluth Canal 23170) show these encoders reconnect often over their lifetime. None did during our 60 s windows, but long recordings must log them (the recorder does).
8. **Clipping on Lorain streams:** `max_volume: 0.0 dB` and `peak_abs 1.0` on both. Weak tones near clipped wind gusts will be unreliable.
9. **Not checked:**
   - audio of any MJPEG or still source (impossible by format)
   - Ottawa and Ontario 511 (need a certificate or key; stills anyway)
   - explore.org's terms and whether Brooks Falls was live at the time
   - Lithuania terms
   - Parry Sound terms
   - whether the Duluth curving tones are aircraft (needs the 2026-11-28 ADS-B archive)
   - listening by ear (I can't); characterisations are from spectrograms only
