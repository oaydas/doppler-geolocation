"""v3.2 PR-5f: the pass test, modes K and C only (KC_PASS_TEST=pass). One measurement for every pass the flight
archive predicts at a finalist: PR-1b's heard test (quiet_heard.py, "is YOUR tone in the recording?") and v4's traffic
check (step 6 on origin/timestampaudioclipeval, step6_traffic.py: log_spectrogram, profile, power_change, the
own-stretch mask) combined, and priced by an exchangeable rank instead of a z bar or a fitted tail.

A finalist is a spot and a clock. The ADS-B archive says which non-jet aircraft passed within PT_REACH of that spot
during the recording, when each was heard closest and what Doppler curve each drew there. Each such pass is tested:

  1. The map (build_map). afg's detection spectrogram in the picker's view (steady tones over PT_STEADY_S removed,
     afg audio.steady_view; the recording's .local.spec.npz when it exists, as step 6), on log-frequency rows
     (PT_LOG_STEP) from the F0 band's low end times the slowest Doppler ratio to twice the band's top times the
     fastest (PT_F0_BAND, PT_V: rows above the spectrogram's top are zero, so a 2nd harmonic there adds nothing), and
     on PT_HOP time columns (the mean of the frames in each). Cells are clipped to 0 .. the recording's own PT_SAT_Q
     quantile: a curve's brightness then says how much of it carries a ridge, not how loud a piece of it is. A column
     with a gated frame (speech, a knock: afg's transient gate) is unusable and reads 0. After the end the map is
     padded with unusable columns as long as the longest curve, so a curve near the end (or, round the circle, near
     the start) reads unusable frames instead of wrapping onto the other end.
  2. The curve (pass_curve). From the plane's ADS-B track (the heard mode's tracks, densified to 1 s; quiet_heard's
     densify, velocity and doppler_factor: afg's emission-time model) the pitch ratio a microphone at the spot hears,
     over +-half around closest approach: half = sqrt(3) d / v, clipped to PT_HALF. Within that the plane is within
     twice its closest distance d, its tone at most 6 dB down by spherical spreading (the clip limits are step 6's,
     a choice). The ratio is read at PT_N_SAMPLE points (step 6's 41, a choice).
  3. The statistic (profile). The rest pitch f0 is unknown, so every f0 row of the band is tried at once: on log rows
     the curve f0 x ratio(t) is one shape moved up or down. S_j = the best f0's mean map value along the curve, its 2nd
     harmonic averaged in where it lies inside the spectrogram, with the curve's closest approach at column j; every
     column j at once (step 6's vectorised profile). NaN where fewer than PT_COVER of the points fall on usable
     frames. When the plane's ADS-B shows a power change across the pass (step 6's power_change: the energy rate
     dh/dt + (V/g) dV/dt differs by >= STEP_GATE_VZ between the PT_GATE_S before and after closest approach, step 5's
     threshold and stretch; PT_GATE_MIN samples each side, step 6's), the two halves may take pitches up to STEP_MAX
     apart (step 5's largest step).
  4. The rank (rank_test). The clock is good to +-w columns (w = the finalist's slack: in K the window's tau, in C step
     3's 6 s, as kt_evidence gives it to the heard test; at least one column), so S'_j = the largest S within
     |k - j| <= w: the SAME filter at every placement. A placement is valid when S'_j is finite and its closest
     approach lies inside [0, rec_len) and outside the finalist's own stretches (5). q_rank = #{valid j: S'_j >=
     S'_pred} / #valid, the predicted placement included.
     Why it is a p-value. Under a wrong spot or a wrong clock the predicted placement has nothing to do with this
     recording's audio: it is where ADS-B and the wrong hypothesis put the plane, and every rule above treats it
     exactly as every other placement (one filter, one mask, one validity rule). If it falls uniformly among the valid
     placements (a uniformly random wrong clock gives exactly that), P(q_rank <= x) = floor(x n) / n <= x, ties only
     lowering it. No guard, no tail fit and no z bar is needed. The plane's own tone at other times, other planes'
     tones and the recording's clutter can only raise the other placements, so they make q_rank larger (conservative
     for a found pass). It is not a p-value for a wrong spot whose traffic is tied to the true one (an echo: the same
     plane seen from a spot near the true one); that is evidence for something near the truth, not luck. Nor is it
     one for a pass of the finalist's own search airframes: those are left out, every pass of them (5a).
  5. The own search planes and stretches. The finalist's own search fly-overs chose it, so their audio is not new
     evidence. (a) Every pass of an own search airframe (spec "own_rows": in K the finalist's matched plane, in C its
     pair's two planes; kt_evidence.own_search_rows) is skipped before testing, "own search plane", wherever its
     closest approach lies. Step 6's rule and reason (step6_traffic.py): their tracks and the clock were fitted
     together to the traced fly-overs, so any other pass of those aircraft (another lap of a circling plane) sits
     where that same fit put it, tied to the predicted placement; under a wrong finalist it is not placed uniformly
     against the audio, so the rank argument of 4 does not cover it. (b) Each own event's stretch (t_rec +- its
     half_span_s, the spec's evs as kt_evidence gives them) is unusable for this finalist, identically at every
     placement (step 6's lesson: a mask that applies at the predicted placement only made the predicted placement
     special). A pass laid over a stretch is read on its clear part at every placement. A placement whose closest
     approach falls inside an own stretch is not valid, at every placement alike, so a pass heard closest inside one
     is not tested: anything heard along with the own fly-overs.
  6. Found: q_rank <= PT_ALPHA = 1 / (len(K_SHIFTS) + 1) (a found pass must be as unlikely by luck as the best a
     detection hold-out can be), i.e. its rank is at most m = floor(PT_ALPHA n) among the n valid placements. Its luck
     rate is exact: q = the share of the n valid placements that would pass the same rule (each ranked among the same
     n), which is floor(PT_ALPHA n) / n without ties and less with them, so kt_evidence's binary hold-out model (lucky
     with chance q, worth ln 1/q) stays exactly valid. A pass where no placement could pass (q = 0: fewer than 53
     valid placements, or every bright stretch wider than m placements) can be neither found nor lucky: it is
     skipped, which is the same as a hold-out with q = 0.
     The clock filter makes a found pass's rank at least 2w + 1: the placements within +-w of its brightest one all
     read that brightness. A tone can be found only while 2w + 1 <= m, i.e. with at least 53 (2w + 1) valid
     placements: 9 columns (w = 4, tau 3 s) need 6.4 min of valid placements at 0.8 s, 39 (tau 15 s) 27.6 min.
     An open limit (V3.2.md f1): a +-w clock makes 2w + 1 placements equally right, so a recording holds only about
     n / (2w + 1) distinguishable placements and 1/53 needs 53 of them. Testing only a residue class (j = j0 mod
     2w + 1) removes the ties but divides n by 2w + 1 as well: the same 53 (2w + 1) is needed.
  7. Silence (silence_test). A pass within its class's QUIET_R (step 3's hearing radius) that is not found is "unheard"
     only if a tone could have been found there. A test tone is drawn into a COPY of the finalist's map along the
     pass's curve at the predicted placement, for each f0 of the heard test's inject_f0 list (existing, a choice),
     power-summed in dB with what the cell holds, on usable columns only, and only where it survives steady-tone
     removal (quiet_heard.tone_survives: the map has had steady tones removed, and a real tone that flat would be
     erased too). S is computed again at every placement on the copy (cheap, and then no argument about which
     placements the tone reaches is needed), and the same rank rule decides. Unheard when the tone is found for a
     majority of the f0s tried, else masked (quiet_heard's rule: an f0 whose curve leaves the map's rows is not tried,
     one that survives on no usable column is tried and not found). The tone's level is L_tone, the brightness on
     the same map of the faintest fly-over the picker kept in this recording (tone_level: the mean map value along
     its traced points, fundamental and 2nd harmonic, each read as the best of +-PT_TONE_SLACK_ROWS rows): "a pass as
     loud as the faintest one this pipeline itself detected here", in place of the heard test's dev-tuned 8 dB.
     Without a kept trace there is no level: masked. "unheard" only downgrades located (kt_evidence's rule,
     PLAN_v3.2 PR-1b).
  8. test_spot: every pass (quiet_heard.range_minima: every local range minimum, track ends included) of every
     non-jet airframe in the heard mode's tracks within PT_REACH whose closest approach is heard inside the recording,
     with the verdicts found | not found | unheard | masked | skipped (the own search planes among them), in
     kt_evidence.heard_holdouts' schema (with each curve's half and w_s, for combine's chaining), and each
     tested pass's S' with its valid placements, so the offset scan can read the statistic at shifted clocks
     (found_at).

What it does not do (known limits): no ring of site offsets (the heard test tries 16 spots up to 1 km around a C
pair's point and takes the best; here a spot error moves and bends the curve: a cost in power for "found", and a
true plane heard from a finalist a few hundred metres off the true spot can read "unheard", so in pass mode an
answer's "unheard" is its representative's only, not any member's (kt_evidence.evaluate); a ring only for the
silence decision was tried and dropped: at 1/53 per offset, 16 offsets excused about a quarter of the silent planes
by luck, 8 of 32 on the synthetic noise world); the test tone's level ignores the pass's distance (L_tone is laid flat
along any pass within QUIET_R: generous for a far pass, only ever a downgrade; V3.2.md call f8); the clock filter's
plateau (6: a found pass needs 53 (2w + 1) valid placements; V3.2.md call f1, an open limit); the
map's columns are 0.8 s, so the predicted placement is rounded by up to 0.4 s; the saturation quantile was chosen by
v4 on its development clips (PT_SAT_Q, flagged); duplicate tracks of one airframe are each tested and merged by
kt_evidence's combine (one airframe within HOLD_TOL counts once).

No I/O at import; numpy, afg and quiet_heard only; functions and dataclasses, no module state.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

import quiet_heard as qh

from afg import audio
from afg.geo import geodetic_to_ecef

import settings as S

FOUND, NOT_FOUND, UNHEARD, MASKED, SKIPPED = "found", "not found", "unheard", "masked", "skipped"
BALL_MARGIN = 100.0              # m beyond the reach in the sample search (step3_quiet / kt_evidence BALL_MARGIN)
G_ACC = 9.81                     # m/s^2: the energy rate's dV/dt term (physics)


@dataclass(frozen=True)
class PassSettings:
    """Everything the pass test reads, from settings.py (PT_*), the heard test's existing choices and step 5's limits.
    slack_s is C's clock slack when a spec gives none (quiet_heard.Settings' 6 s, step 3's); inject_f0 the heard test's
    test-tone pitches."""
    steady_s: float = S.PT_STEADY_S
    log_step: float = S.PT_LOG_STEP
    hop: float = S.PT_HOP
    sat_q: float = S.PT_SAT_Q
    sat_every: int = S.PT_SAT_EVERY
    f0_band: tuple = S.PT_F0_BAND
    v: tuple = S.PT_V
    half: tuple = S.PT_HALF
    n_sample: int = S.PT_N_SAMPLE
    cover: float = S.PT_COVER
    gate_s: float = S.PT_GATE_S
    gate_min: int = S.PT_GATE_MIN
    gate_vz: float = S.STEP_GATE_VZ
    step_max: float = S.STEP_MAX
    reach: float = S.PT_REACH
    alpha: float = S.PT_ALPHA
    tone_slack_rows: int = S.PT_TONE_SLACK_ROWS
    slack_s: float = qh.Settings.slack_s
    inject_f0: tuple = qh.Settings.inject_f0
    geoid_n: float = S.GEOID_N
    c: float = S.C


@dataclass
class PassMap:
    """The recording's map (build_map). WL[row, column]: map value, 0 .. sat, unusable columns 0; columns 0 .. nr - 1
    are the recording, nr .. nr + pad - 1 the padding after its end (unusable)."""
    WL: np.ndarray
    usable: np.ndarray
    lnr: float                   # ln(1 + log_step): rows are f_lo x exp(lnr k)
    f_lo: float
    n_real: int                  # rows inside the spectrogram (the rest are zero)
    hop: float
    t0: float                    # recording second of column 0
    sat: float
    nr: int
    pad: int
    steady_s: float
    b0: int                      # row of the F0 band's low end
    n0: int                      # rows of rest pitch tried
    path: str = ""

    def rows(self, f):
        """Nearest map row of each pitch f (Hz)."""
        return np.round(np.log(np.asarray(f, float) / self.f_lo) / self.lnr).astype(int)

    def cols(self, t_rec):
        """Nearest map column of each recording time (s)."""
        return np.round((np.asarray(t_rec, float) - self.t0) / self.hop).astype(int)


@dataclass
class Curve:
    """One pass at one spot: sample offsets ck (columns from closest approach) with their pitch ratio, the dense curve
    (every column of +-half, for the test tone), the predicted column j0 and what the log needs."""
    ck: np.ndarray
    ratio: np.ndarray
    n_points: int                # points asked for (off-track ones count as unusable)
    dense_ck: np.ndarray
    dense_ratio: np.ndarray
    j0: int
    heard: float                 # recording second the closest approach is heard
    d: float
    v: float
    half: float
    split: bool                  # the power-change gate opened


# ---- 1. the map -------------------------------------------------------------------------------------------------

def local_spec(path):
    """The recording's .local.spec.npz beside path when it exists (step 6's choice of spectrogram), else path."""
    path = Path(path)
    loc = path.with_name(path.name.replace(".spec.npz", ".local.spec.npz"))
    return loc if loc != path and loc.exists() else path


def build_map(spec_path, st=None):
    """The PassMap of a spectrogram file (afg's npz: f, t, W, gated): its .local.spec.npz when there is one."""
    use = local_spec(spec_path)
    pm = map_from_spec(audio.load_spec(use), st)
    pm.path = str(use)
    return pm


def map_from_spec(spec, st=None):
    """The PassMap of a loaded spectrogram (the header's step 1): steady view, log rows, PT_HOP columns, clipped to
    0 .. the recording's own PT_SAT_Q quantile, gated columns unusable, padded after the end by the longest curve."""
    st = st or PassSettings()
    spec = audio.steady_view(spec, st.steady_s)
    f, t, W = np.asarray(spec["f"], float), np.asarray(spec["t"], float), np.asarray(spec["W"], np.float32)
    r_lo, r_hi = 1.0 / (1.0 + st.v[1] / st.c), 1.0 / (1.0 - st.v[1] / st.c)    # the fastest pass's two ratios
    f_lo = st.f0_band[0] * r_lo
    f_top = 2.0 * st.f0_band[1] * r_hi
    band = (f >= f_lo) & (f <= f_top)
    sat = float(np.percentile(W[band][:, ::st.sat_every], 100.0 * st.sat_q)) if band.any() else 0.0
    W = np.clip(W, 0.0, max(sat, 0.0))
    hop = float(t[1] - t[0])
    dec = max(1, int(round(st.hop / hop)))
    nt = W.shape[1] // dec
    W = W[:, :nt * dec].reshape(W.shape[0], nt, dec).mean(axis=2)
    gated = np.asarray(spec.get("gated", np.zeros(t.size, bool)), bool)
    usable = ~gated[:nt * dec].reshape(nt, dec).any(axis=1)
    lnr = float(np.log1p(st.log_step))
    n_rows = int(np.ceil(np.log(f_top / f_lo) / lnr)) + 2
    n_real = min(n_rows, int(np.floor(np.log(f[-1] / f_lo) / lnr)) + 1) if f[-1] > f_lo else 0
    fl = f_lo * np.exp(lnr * np.arange(n_real))
    x = (fl - f[0]) / (f[1] - f[0])
    i0 = np.clip(np.floor(x).astype(int), 0, len(f) - 2)
    w = np.clip(x - i0, 0.0, 1.0)[:, None].astype(np.float32)
    pad = int(np.ceil(st.half[1] / (hop * dec))) + 1
    WL = np.zeros((n_rows, nt + pad), np.float32)
    WL[:n_real, :nt] = W[i0] * (1 - w) + W[i0 + 1] * w
    usable = np.concatenate([usable, np.zeros(pad, bool)])
    WL[:, ~usable] = 0.0
    b0 = int(round(np.log(st.f0_band[0] / f_lo) / lnr))
    n0 = int(round(np.log(st.f0_band[1] / f_lo) / lnr)) - b0 + 1
    return PassMap(WL=WL, usable=usable, lnr=lnr, f_lo=float(f_lo), n_real=int(n_real), hop=hop * dec,
                   t0=float(t[0]) + hop * (dec - 1) / 2, sat=sat, nr=int(nt), pad=pad, steady_s=float(st.steady_s),
                   b0=b0, n0=n0)


def own_mask(pm, evs):
    """Per column: inside an own search fly-over's stretch (t_rec +- half_span_s, half_span_s 60 s when absent as in
    step 6 and kt_evidence). evs: [{t_rec, half_span_s}]."""
    tj = pm.t0 + pm.hop * np.arange(pm.WL.shape[1])
    m = np.zeros(tj.size, bool)
    for e in evs or ():
        hs = float(e.get("half_span_s", 60.0))
        m |= (tj >= float(e["t_rec"]) - hs) & (tj <= float(e["t_rec"]) + hs)
    return m


@dataclass
class FinalistMap:
    """One finalist's view of the map: its own stretches unusable (WL2: the masked map laid twice side by side, so a
    rolled range of columns is a plain slice), and which placements are valid before S' is known."""
    WL2: np.ndarray
    us2: np.ndarray
    usable: np.ndarray
    own: np.ndarray              # per column: the closest approach there would sit in an own stretch
    cand: np.ndarray             # per column: a placement that may be valid (inside the recording, outside own)


def finalist_map(pm, evs, rec_len=None):
    """The header's step 5 for one finalist: its own stretches are unusable frames at every placement alike, and a
    placement whose closest approach lies in one, or outside [0, rec_len), is never valid."""
    own = own_mask(pm, evs)
    us = pm.usable & ~own
    WL = pm.WL.copy()
    WL[:, ~us] = 0.0
    nt = WL.shape[1]
    tj = pm.t0 + pm.hop * np.arange(nt)
    rec_len = pm.t0 + pm.hop * pm.nr if rec_len is None else float(rec_len)
    cand = (np.arange(nt) < pm.nr) & (tj >= 0.0) & (tj < rec_len) & ~own
    return FinalistMap(WL2=np.concatenate([WL, WL], axis=1), us2=np.concatenate([us, us]).astype(np.float32),
                       usable=us, own=own, cand=cand)


# ---- 2. the curve -----------------------------------------------------------------------------------------------

def power_change(t, V, up, te, st):
    """Did the engine power change across closest approach (step 6's power_change)? The specific energy rate dh/dt +
    (V/g) dV/dt differs by >= gate_vz (STEP_GATE_VZ, step 5's climb-rate threshold) between the gate_s (step 5's
    GATE_S) before and after te; each side needs gate_min samples."""
    t = np.asarray(t, float)
    bef, aft = (t >= te - st.gate_s) & (t < te), (t > te) & (t <= te + st.gate_s)
    if bef.sum() < st.gate_min or aft.sum() < st.gate_min:
        return False
    vz, sp = V @ up, np.linalg.norm(V, axis=1)
    if not (np.isfinite(vz[bef | aft]).all() and np.isfinite(sp[bef | aft]).all()):
        return False

    def rate(m):
        return float(np.median(vz[m]) + np.median(sp[m]) / G_ACC * np.polyfit(t[m] - te, sp[m], 1)[0])
    return bool(abs(rate(aft) - rate(bef)) >= st.gate_vz)


def pass_curve(t, X, V, mic, up, rec0, t_cpa, pm, st):
    """The header's step 2 for one pass: track samples (UTC t, ECEF X and V) of one stretch, the spot (ECEF mic, its up
    axis), rec0 (UTC of recording second 0) and the pass's closest approach t_cpa (UTC, emission) -> Curve, or None
    when the track does not reach round the closest approach."""
    t = np.asarray(t, float)
    near = np.abs(t - t_cpa) <= st.half[1] + 60.0                # the longest curve plus sound delay
    if near.sum() < 3:
        return None
    tq, XV = qh.densify(t[near], np.hstack([X, V])[near], 1.0)
    t_rx, g, R = qh.doppler_factor(tq, XV[:, :3], XV[:, 3:], np.asarray(mic, float)[None, :], st.c)
    t_rx, g, R = t_rx[0], g[0], R[0]
    with np.errstate(invalid="ignore"):
        g = np.where((g > 0.5) & (g < 2.0), g, np.nan)           # a broadcast speed near sound: no curve
    close = np.flatnonzero(np.abs(tq - t_cpa) <= 30.0)       # this pass's minimum, not another lap's (step 6's +-30 s)
    if close.size == 0:
        return None
    k = int(close[np.argmin(R[close])])
    d, v = float(R[k]), float(np.linalg.norm(XV[k, 3:]))
    if not (np.isfinite(d) and np.isfinite(v)):
        return None
    half = float(np.clip(np.sqrt(3.0) * d / max(v, 1.0), *st.half))
    heard = float(t_rx[k] - rec0)
    j0 = int(np.round((heard - pm.t0) / pm.hop))
    ck = np.unique(np.round(np.linspace(-half, half, st.n_sample) / pm.hop).astype(int))
    rr = np.interp(t_rx[k] + ck * pm.hop, t_rx, g, left=np.nan, right=np.nan)
    dk = np.arange(int(np.floor(-half / pm.hop)), int(np.ceil(half / pm.hop)) + 1)
    dr = np.interp(t_rx[k] + dk * pm.hop, t_rx, g, left=np.nan, right=np.nan)
    ok, okd = np.isfinite(rr), np.isfinite(dr)
    if not ok.any():
        return None
    split = power_change(t, V, up, float(tq[k]), st)
    return Curve(ck=ck[ok], ratio=rr[ok], n_points=int(ck.size), dense_ck=dk[okd], dense_ratio=dr[okd], j0=j0,
                 heard=heard, d=d, v=v, half=half, split=split)


# ---- 3. the statistic -------------------------------------------------------------------------------------------

def _row_max(x, k):
    """Each row's maximum over its +-k neighbours along axis 0 (edges held): step 6's maximum_filter1d, numpy only."""
    if k <= 0:
        return x
    p = np.concatenate([np.repeat(x[:1], k, 0), x, np.repeat(x[-1:], k, 0)], axis=0)
    return np.lib.stride_tricks.sliding_window_view(p, 2 * k + 1, axis=0).max(axis=-1)


def profile(pm, fm, curve, st, counts=False, WL2=None):
    """The header's step 3: (S, row) per column of the padded map: S_j the best f0's mean brightness along the curve
    with its closest approach at column j (circular over the padded columns), NaN where fewer than PT_COVER of the
    curve's points fall on usable frames; row_j the best f0's row (pm.b0 + row is its map row). The 2nd harmonic is
    averaged in for the f0 rows whose harmonic stays inside the spectrogram; with curve.split the after-half may take
    a pitch up to STEP_MAX away. counts=True also returns the usable points per column. WL2: another doubled map
    (the test tone's copy), default the finalist's."""
    WL2 = fm.WL2 if WL2 is None else WL2
    nt = WL2.shape[1] // 2
    b0, n0, nrow = pm.b0, pm.n0, WL2.shape[0]
    r2 = int(round(np.log(2.0) / pm.lnr))
    rk = np.clip(np.round(np.log(curve.ratio) / pm.lnr).astype(int), -b0, nrow - b0 - n0)
    acc = np.zeros((2, n0, nt), np.float32)                  # before / after closest approach
    cnt = np.zeros((2, nt), np.float32)
    nb2 = int(np.clip(pm.n_real - b0 - rk.max() - r2, 0, n0))  # f0 rows whose 2nd harmonic is inside the spectrogram
    for r, c in zip(rk, curve.ck):
        h, cc = (0 if c < 0 else 1), int(c) % nt
        acc[h] += WL2[b0 + r: b0 + r + n0, cc: cc + nt]
        if nb2:
            acc[h][:nb2] += WL2[b0 + r + r2: b0 + r + r2 + nb2, cc: cc + nt]
        cnt[h] += fm.us2[cc: cc + nt]
    terms = np.ones((n0, 1), np.float32)
    terms[:nb2] = 2.0
    mean = [acc[h] / (terms * np.maximum(cnt[h], 1.0)[None, :]) for h in (0, 1)]
    tot = np.maximum(cnt[0] + cnt[1], 1.0)[None, :]
    Sx = (cnt[0][None, :] * mean[0] + cnt[1][None, :] * mean[1]) / tot
    if curve.split:                                          # a pitch step at closest approach, up to STEP_MAX
        k = int(round(np.log1p(st.step_max) / pm.lnr))
        Sx = np.maximum(Sx, (cnt[0][None, :] * mean[0] + cnt[1][None, :] * _row_max(mean[1], k)) / tot)
    row = Sx.argmax(axis=0)
    best = Sx.max(axis=0).astype(float)
    n_use = cnt[0] + cnt[1]
    best[n_use < st.cover * curve.n_points] = np.nan
    return (best, row, n_use) if counts else (best, row)


# ---- 4. the rank ------------------------------------------------------------------------------------------------

def smear(Sj, w):
    """S'_j = the largest finite S within |k - j| <= w columns (circular), NaN where there is none: the clock
    tolerance, the same filter at every placement."""
    Sj = np.asarray(Sj, float)
    if w <= 0:
        return Sj.copy()
    stack = np.stack([np.roll(Sj, s) for s in range(-w, w + 1)])
    with np.errstate(invalid="ignore"):
        out = np.fmax.reduce(stack, axis=0)
    return out


def slack_cols(pm, spec, st):
    """w: the finalist's clock slack in columns (its spec's slack_s, else st.slack_s), at least one."""
    s = spec.get("slack_s")
    s = st.slack_s if s is None else float(s)
    return max(1, int(round(s / pm.hop)))


def rank_test(Sp, valid, j, alpha):
    """q_rank at placement j: #{valid k: Sp_k >= Sp_j} / #valid, and the found rule. Returns (q_rank, n, m, found,
    q): n valid placements, m = floor(alpha n) the rank a found pass may have at most, found when j is valid and its
    rank is at most m, q the share of the n valid placements whose own rank (among the same n) is at most m: the
    exact chance of "found" for a placement drawn uniformly among them (m / n without ties, less with them). q_rank
    is 1 at an invalid j."""
    vals = np.sort(Sp[valid])
    n = int(vals.size)
    m = int(np.floor(alpha * n + 1e-9))
    ranks = n - np.searchsorted(vals, vals, side="left")      # each valid placement's rank, ties counted as >=
    q = float((ranks <= m).sum() / n) if n and m else 0.0
    if not (0 <= j < Sp.size) or not valid[j]:
        return 1.0, n, m, False, q
    rank = int(n - np.searchsorted(vals, Sp[j], side="left"))
    return rank / n, n, m, bool(rank <= m), q


def found_at(scan, offsets):
    """The found rule at shifted clocks (the offset scan): for each offset (s, a later start hears the pass earlier),
    whether the placement j0 - round(offset / hop) is valid and ranks within the m best of the valid placements.
    scan: a test_spot scan entry {sp, valid, j0, m, hop}."""
    sp, valid = np.asarray(scan["sp"], float), np.asarray(scan["valid"], bool)
    j = int(scan["j0"]) - np.round(np.asarray(offsets, float) / float(scan["hop"])).astype(int)
    vals = np.sort(sp[valid])
    out = np.zeros(j.shape, bool)
    inr = (j >= 0) & (j < sp.size)
    jj = j[inr]
    ok = valid[jj]
    rank = vals.size - np.searchsorted(vals, sp[jj], side="left")
    out[inr] = ok & (rank <= int(scan["m"])) & (int(scan["m"]) > 0)
    return out


# ---- 7. silence --------------------------------------------------------------------------------------------------

def tone_level(pm, traces, slack_rows=S.PT_TONE_SLACK_ROWS):
    """L_tone: the brightness, on the map, of the faintest kept fly-over: for each trace (t recording s, f Hz) the mean
    map value along its points on usable columns, the fundamental and the 2nd harmonic (where inside the
    spectrogram), each the best of +-slack_rows rows; the smallest over the traces. None without a usable trace."""
    lv = []
    for t, f in traces:
        c = pm.cols(t)
        vals = []
        for mult in (1.0, 2.0):
            r = pm.rows(mult * np.asarray(f, float))
            ok = (c >= 0) & (c < pm.nr) & (r - slack_rows >= 0) & (r + slack_rows < pm.n_real)
            ok[ok] &= pm.usable[c[ok]]
            if ok.any():
                vals.append(np.max([pm.WL[r[ok] + d, c[ok]] for d in range(-slack_rows, slack_rows + 1)], axis=0))
        if vals:
            lv.append(float(np.mean(np.concatenate(vals))))
    return min(lv) if lv else None


def draw_tone(pm, fm, curve, f0, level):
    """A copy of the finalist's doubled map with a test tone along the pass's dense curve at its predicted placement:
    rest pitch f0 and its 2nd harmonic (inside the spectrogram), power-summed in dB with each cell (clipped at the map's
    saturation), on usable columns where the tone survives steady-tone removal (quiet_heard.tone_survives). Returns
    (map, drawn columns), or (None, 0) when the fundamental leaves the map's rows."""
    nt = fm.WL2.shape[1] // 2
    fr = f0 * curve.dense_ratio
    r1 = pm.rows(fr)
    if r1.min() < 0 or r1.max() >= pm.n_real:
        return None, 0
    c = (curve.j0 + curve.dense_ck) % nt
    alive = qh.tone_survives(fr, pm.hop, pm.steady_s) & fm.usable[c]
    WL = fm.WL2[:, :nt].copy()
    lin = np.float32(10.0 ** (level / 10.0))
    for rows in (r1, pm.rows(2.0 * fr)):
        ok = alive & (rows < pm.n_real)
        cell = WL[rows[ok], c[ok]]
        WL[rows[ok], c[ok]] = np.minimum(10.0 * np.log10(10.0 ** (cell / 10.0) + lin), pm.sat)
    return np.concatenate([WL, WL], axis=1), int(alive.sum())


def silence_test(pm, fm, curve, w, level, st):
    """The header's step 7: unheard when a tone at `level` drawn along the curve is found (the same rank rule, S
    computed again at every placement of the copy) for a majority of st.inject_f0, else masked. As in quiet_heard's
    test tone, an f0 whose curve leaves the map's rows is not tried, and an f0 tried but drawable nowhere (no usable
    column where it would survive steady-tone removal) counts as not found. Returns (verdict, found, tried)."""
    if level is None:
        return MASKED, 0, 0
    found = tried = 0
    for f0 in st.inject_f0:
        WL2, n = draw_tone(pm, fm, curve, f0, level)
        if WL2 is None:                                  # off the map's rows: not tried (quiet_heard's rule)
            continue
        tried += 1
        if n == 0:                                       # nowhere it would survive: tried, not found (quiet_heard)
            continue
        S_t, _ = profile(pm, fm, curve, st, WL2=WL2)
        sp = smear(S_t, w)
        valid = fm.cand & np.isfinite(sp)
        found += rank_test(sp, valid, curve.j0, st.alpha)[3]
    return (UNHEARD if tried and 2 * found > tried else MASKED), found, tried


# ---- 8. one spot --------------------------------------------------------------------------------------------------

def spot_passes(tr, tree, mic, rec0, rec_len, st):
    """Every pass to test at a spot: each local range minimum (quiet_heard.range_minima, afg's cpa_events) within
    st.reach of every stretch of every piece with samples near the spot, heard (sound delay included) inside [0,
    rec_len). Returns [(piece, a, b, t_cpa UTC, range m, heard s)], closest first."""
    idx = np.asarray(tree.query_ball_point(mic, st.reach + BALL_MARGIN), int)
    if idx.size == 0:
        return []
    r = np.linalg.norm(tr.X[idx] - mic, axis=1)
    heard = tr.t[idx] + r / st.c - rec0
    near = (heard > -10.0) & (heard < rec_len + 10.0)             # as quiet_heard.check_spot
    idx = idx[near]
    out = []
    for p in np.unique(tr.fid[idx]):
        m = idx[tr.fid[idx] == p]
        for a, b in tr.runs(int(p), int(m.min()), int(m.max())):
            if b - a < 2 or not ((m >= a) & (m < b)).any():
                continue
            for tc, d, _edge in zip(*qh.range_minima(tr.t[a:b], tr.X[a:b], mic, st.reach, st.c)):
                h = float(tc + d / st.c - rec0)
                if 0.0 <= h < rec_len:
                    out.append((int(p), a, b, float(tc), float(d), h))
    return sorted(out, key=lambda x: x[4])


def spot_mic(spec, st):
    """The finalist's microphone (ECEF) and its east/north/up axes: as step 3 and kt_evidence (sea level -> ellipsoid
    by GEOID_N, the microphone 2 m up); spec "mic"/"axes" stand in for them (the synthetic tests' flat world)."""
    if spec.get("mic") is not None:
        return np.asarray(spec["mic"], float), spec["axes"]
    return geodetic_to_ecef(spec["lat"], spec["lon"], spec["elev"] + st.geoid_n + 2.0), qh.enu_axes(spec["lat"],
                                                                                                    spec["lon"])


def test_spot(pm, tr, tree, spec, kept_traces, st=None, rec_len=None, fm=None, level=None):
    """The pass test at one finalist. pm: build_map's map; tr, tree: the heard mode's tracks (step3_quiet.load_tracks:
    quiet_heard.Tracks, a KD-tree over tr.X); spec: kt_evidence's heard spec {lat, lon, elev, rec0, slack_s (None:
    st.slack_s), evs (own fly-overs: t_rec, half_span_s), own_rows (the cache rows of the finalist's own search
    airframes, kt_evidence.own_search_rows: every pass of theirs is skipped, "own search plane")}; kept_traces: the
    picker's kept fly-overs' traced points [(t recording s, f Hz)] (L_tone, tone_level); rec_len: the recording's
    length (default the map's). fm, level: a finalist_map and L_tone already made (finalists sharing own stretches
    share them).
    Returns {"holdouts": [{row, piece, t, q, conf, verdict, p_rank, r, f0, n, split, half, w_s}], "unheard": [{row, t,
    r}], "passes": every pass with its verdict and why, "scans": per hold-out {row, piece, t, sp, valid, j0, m, hop},
    "level": L_tone, "w"}: hold-outs and unheard in kt_evidence.heard_holdouts' schema (a pass whose test ran, q its
    exact luck rate (rank_test), confirmed when found; an airframe is unheard when any of its passes is, reported at
    its closest unheard pass), each hold-out with its curve's half (s) and the clock filter's w_s = w x hop (s), from
    which kt_evidence.combine chains passes whose curves can share a ridge."""
    st = st or PassSettings()
    rec_len = pm.t0 + pm.hop * pm.nr if rec_len is None else float(rec_len)
    fm = finalist_map(pm, spec.get("evs"), rec_len) if fm is None else fm
    level = tone_level(pm, kept_traces, st.tone_slack_rows) if level is None else level
    mic, axes = spot_mic(spec, st)
    rec0 = float(spec["rec0"])
    w = slack_cols(pm, spec, st)
    holdouts, scans, rows = [], [], []
    unheard = {}
    own_rows = {int(r) for r in spec.get("own_rows") or ()}
    for p, a, b, tc, d, h in spot_passes(tr, tree, mic, rec0, rec_len, st):
        row = int(tr.src[p])
        rec = {"row": row, "piece": p, "t": h, "r": d, "verdict": SKIPPED, "why": "", "p_rank": None}
        rows.append(rec)
        if row in own_rows:                          # the header's step 5: every pass of an own search plane
            rec["why"] = "own search plane"
            continue
        V = qh.velocity(tr.t[a:b], tr.gs[a:b], tr.trk[a:b], tr.h[a:b], axes)
        cv = pass_curve(tr.t[a:b], tr.X[a:b], V, mic, axes[2], rec0, tc, pm, st)
        if cv is None:
            rec["why"] = "track too short around the closest approach"
            continue
        if not (0 <= cv.j0 < pm.nr) or not fm.cand[cv.j0]:
            rec["why"] = "heard closest inside an own fly-over's stretch" if 0 <= cv.j0 < fm.own.size and \
                fm.own[cv.j0] else "heard closest outside the recording"
            continue
        Sj, row_best = profile(pm, fm, cv, st)
        sp = smear(Sj, w)
        valid = fm.cand & np.isfinite(sp)
        q_rank, n, m, found, q = rank_test(sp, valid, cv.j0, st.alpha)
        if not valid[cv.j0]:
            rec["why"] = "too little of the curve on usable frames"
            continue
        if q == 0.0:
            rec["why"] = f"no placement could pass (n {n}, m {m}, clock filter 2w + 1 = {2 * w + 1})"
            continue
        jb = cv.j0 + int(np.nanargmax(Sj[np.arange(cv.j0 - w, cv.j0 + w + 1) % Sj.size])) - w
        f0 = float(pm.f_lo * np.exp(pm.lnr * (pm.b0 + int(row_best[jb % Sj.size]))))
        verdict = FOUND if found else NOT_FOUND
        why = ""
        if not found and d <= float(tr.radius[p]):
            verdict, nf, nt_ = silence_test(pm, fm, cv, w, level, st)
            why = f"test tone found {nf}/{nt_}" if level is not None else "no kept fly-over to set the test tone"
        rec.update(verdict=verdict, why=why, p_rank=q_rank, q=q, n=n, m=m, f0=f0, split=cv.split, half_s=cv.half)
        holdouts.append({"row": row, "piece": p, "t": h, "q": q, "conf": found, "verdict": verdict,
                         "p_rank": q_rank, "r": d, "f0": f0, "n": n, "split": bool(cv.split), "half": cv.half,
                         "w_s": w * pm.hop})
        scans.append({"row": row, "piece": p, "t": h, "sp": sp.astype(np.float32), "valid": valid, "j0": cv.j0, "m": m,
                      "hop": pm.hop})
        if verdict == UNHEARD and (row not in unheard or d < unheard[row]["r"]):
            unheard[row] = {"row": row, "t": h, "r": d}
    return {"holdouts": holdouts, "unheard": [unheard[k] for k in sorted(unheard)], "passes": rows, "scans": scans,
            "level": level, "w": w}
