"""Automatic P (and S) arrival picking.

Strategy: a recursive STA/LTA detector finds the approximate onset
inside a generous search window, then an AIC (Akaike Information
Criterion, Maeda 1985) picker refines the onset to sample precision in
a short window around the trigger.  A signal-to-noise test rejects weak
picks, and the pick standard error assigned for the inversion scales
inversely with SNR.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from obspy import Trace, UTCDateTime
from obspy.signal.trigger import recursive_sta_lta


@dataclass
class PickResult:
    time: UTCDateTime
    snr_db: float
    sigma_s: float          # suggested pick standard error for the inversion
    method: str


def _aic(x: np.ndarray) -> np.ndarray:
    """Maeda (1985) AIC directly from the time series."""
    n = len(x)
    aic = np.full(n, np.inf)
    # leave margins so both variances are defined
    for k in range(1, n - 1):
        v1 = np.var(x[:k + 1])
        v2 = np.var(x[k + 1:])
        if v1 <= 0 or v2 <= 0:
            continue
        aic[k] = (k + 1) * np.log(v1) + (n - k - 1) * np.log(v2)
    return aic


def pick_onset(tr: Trace,
               search_start: UTCDateTime,
               search_end: UTCDateTime,
               freqmin: float,
               freqmax: float,
               sta_s: float = 0.5,
               lta_s: float = 10.0,
               trigger_ratio: float = 4.0,
               min_snr_db: float = 6.0,
               aic_window_s: float = 4.0) -> PickResult | None:
    """Pick a phase onset on ``tr`` inside [search_start, search_end].

    The trace should be long enough to include an LTA buffer before the
    search window.  Returns None if no acceptable onset is found.
    """
    tr = tr.copy()
    tr.detrend("demean")
    tr.detrend("linear")
    tr.taper(0.02, type="cosine")
    nyq = 0.5 * tr.stats.sampling_rate
    tr.filter("bandpass", freqmin=freqmin, freqmax=min(freqmax, 0.9 * nyq),
              corners=4, zerophase=False)

    fs = tr.stats.sampling_rate
    data = tr.data.astype(np.float64)

    i0 = int(round((search_start - tr.stats.starttime) * fs))
    i1 = int(round((search_end - tr.stats.starttime) * fs))
    i0 = max(i0, int(lta_s * fs) + 1)
    i1 = min(i1, len(data) - 2)
    if i1 - i0 < int(fs):
        return None

    cft = recursive_sta_lta(data, int(sta_s * fs), int(lta_s * fs))
    seg = cft[i0:i1]

    def quiet_before(idx: int) -> bool:
        """The characteristic function must be low just before a genuine
        onset; a high pre-trigger level means the transient started before
        the window (edge trigger) or we are inside another wave train."""
        q0, q1 = max(idx - int(2.0 * fs), 0), max(idx - int(0.3 * fs), 1)
        if q1 <= q0:
            return False
        return float(np.mean(cft[q0:q1])) < 0.8 * trigger_ratio

    # walk the upward threshold crossings and take the first credible one
    above = seg > trigger_ratio
    crossings = np.flatnonzero(above[1:] & ~above[:-1]) + 1
    if above[0]:
        crossings = np.concatenate([[0], crossings])
    trig = None
    for c in crossings:
        idx = i0 + int(c)
        if (idx - i0) < int(0.5 * fs):      # too close to the window edge
            continue
        if quiet_before(idx):
            trig = idx
            break
    if trig is None:
        # fall back: CFT maximum, if it is a decent trigger with a quiet lead-in
        c = int(np.argmax(seg))
        idx = i0 + c
        if seg[c] >= 0.6 * trigger_ratio and (idx - i0) >= int(0.5 * fs) \
                and quiet_before(idx):
            trig = idx
        else:
            return None

    # --- AIC refinement around the trigger -----------------------------
    half = int(aic_window_s * fs)
    a0, a1 = max(trig - half, 0), min(trig + half // 2, len(data))
    aic = _aic(data[a0:a1])
    k = int(np.argmin(aic))
    onset = a0 + k
    pick_time = tr.stats.starttime + onset / fs
    if pick_time < search_start - 2.0:      # AIC ran off the window edge
        return None

    # --- quality control -------------------------------------------------
    nwin = int(min(5.0, lta_s) * fs)
    swin = int(2.0 * fs)
    noise = data[max(onset - nwin, 0):onset]
    signal = data[onset:onset + swin]
    if len(noise) < fs or len(signal) < fs:
        return None
    p_noise = np.sqrt(np.mean(noise ** 2))
    p_signal = np.sqrt(np.mean(signal ** 2))
    if p_noise <= 0:
        return None
    snr_db = 20.0 * np.log10(p_signal / p_noise)
    if snr_db < min_snr_db:
        return None

    # Pick error: sharp high-SNR onsets ~1-2 samples; emergent ones worse.
    if snr_db > 20:
        sigma = max(2.0 / fs, 0.05)
    elif snr_db > 12:
        sigma = max(4.0 / fs, 0.1)
    else:
        sigma = 0.3
    return PickResult(time=pick_time, snr_db=float(snr_db),
                      sigma_s=float(sigma), method="stalta+aic")
