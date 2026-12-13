"""Action-potential analysis of LLSM FluoVolt recordings in cTnT-GFP atrial cardioids.

Pipeline for one fluorescence trace F(t):
 1. Beat detection on a high-pass version of the trace (F minus a 1 s running median):
    peaks with a prominence above a noise-scaled threshold, at least 0.25 s apart.
 2. Upstroke: time of the steepest rise in the 150 ms before each peak.
 3. Diastolic baseline: for each beat, the median of F in the 100-20 ms window before the
    upstroke. A monotone cubic (PCHIP) curve through these anchor points is the baseline B(t).
    It contains the photobleaching decay, the slow drift and the static GFP/background signal.
 4. dF/F = (F - B) / B.
 5. The contraction component of the cTnT-GFP cells appears after each AP as a dip below the
    diastolic level and its slow recovery; its depth and time to minimum are reported.
 6. APD_X = time from the upstroke to the first time after the peak at which dF/F falls
    below (1 - X/100) of the peak amplitude above the diastolic level (linear interpolation),
    on a lightly smoothed trace (Savitzky-Golay, 5 samples, order 2).
    A beat is accepted for APD_X only if the level is reached before the next upstroke.
 7. Beating rate: 60 / median inter-beat interval (beats per minute).
"""
import numpy as np
from scipy.signal import find_peaks, savgol_filter
from scipy.ndimage import median_filter
from scipy.interpolate import PchipInterpolator


def robust_sd(x):
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def analyse(t, F, min_sep=0.5, k_noise=6.0, rel_prom=0.5, q=90, ref=None):
    dt = np.median(np.diff(t))
    fs = 1 / dt
    w = int(round(1.0 * fs)) | 1
    hp = F - median_filter(F, size=w, mode='nearest')
    noise = robust_sd(np.diff(hp)) / np.sqrt(2)
    cand, prop = find_peaks(hp, prominence=k_noise * noise, distance=int(0.25 * fs))
    if len(cand) == 0:
        return dict(ok=False, reason='no beats')
    if ref is not None:
        # beat clock from the cardioid's reference trace: look for this trace's AP around
        # each reference beat (synchronous beating), accept if it stands out of the noise
        pk = []
        for tr in ref:
            a, b = np.searchsorted(t, tr - 0.15), np.searchsorted(t, tr + 0.25)
            if a < int(0.2 * fs) or b >= len(t) or b <= a:
                continue
            p = a + int(np.argmax(hp[a:b]))
            pre = hp[max(0, p - int(0.2 * fs)):p]
            if len(pre) and hp[p] - pre.min() > k_noise * noise:
                pk.append(p)
        pk = np.array(pk, int)
        if len(pk) < 3:
            return dict(ok=False, reason='fewer than 3 beats')
        return _finish(t, F, pk, fs, dt, noise)
    # local threshold: AP size shrinks with bleaching, so compare each candidate with the
    # largest candidates within +-10 s
    pk, prop = find_peaks(hp, prominence=k_noise * noise, distance=int(min_sep * fs))
    prom = prop['prominences']
    tc = t[pk]
    keep = np.zeros(len(pk), bool)
    for i in range(len(pk)):
        near = np.abs(tc - tc[i]) <= 10.0
        keep[i] = prom[i] >= rel_prom * np.percentile(prom[near], q)
    pk = pk[keep]
    if len(pk) < 3:
        return dict(ok=False, reason='fewer than 3 beats')
    return _finish(t, F, pk, fs, dt, noise)


def _finish(t, F, pk, fs, dt, noise):
    Fs = savgol_filter(F, 5, 2)
    dF = np.gradient(Fs, t)
    up = []
    for p in pk:
        a = max(0, p - int(0.15 * fs))
        up.append(a + int(np.argmax(dF[a:p + 1])) if p > a else p)
    up = np.array(up)
    # diastolic anchors
    ta, fa = [], []
    for u in up:
        a, b = u - int(0.10 * fs), u - int(0.02 * fs)
        if a < 0:
            continue
        ta.append(t[(a + b) // 2]); fa.append(np.median(F[a:b]))
    if len(ta) < 2:
        return dict(ok=False, reason='too few beats')
    ta, fa = np.array(ta), np.array(fa)
    # extend to the ends with the first/last anchors
    tb = np.r_[t[0], ta, t[-1]] if ta[0] > t[0] else ta
    fb = np.r_[fa[0], fa, fa[-1]] if ta[0] > t[0] else fa
    _, iu = np.unique(tb, return_index=True)
    Bc = PchipInterpolator(tb[iu], fb[iu])(t)
    dff = (F - Bc) / Bc
    s = savgol_filter(dff, 5, 2)
    beats = []
    for i, (u, p) in enumerate(zip(up, pk)):
        nxt = up[i + 1] if i + 1 < len(up) else len(t) - 1
        if u - int(0.10 * fs) < 0:
            continue
        base = np.median(s[u - int(0.10 * fs):u - int(0.02 * fs)])
        ip = u + int(np.argmax(s[u:min(nxt, u + int(0.3 * fs))]))
        amp = s[ip] - base
        rec = dict(t_up=t[u], t_peak=t[ip], amp=amp, snr=amp / max(robust_sd(np.diff(s)) / np.sqrt(2), 1e-12))
        for X in (50, 80, 90):
            lev = base + (1 - X / 100) * amp
            seg = s[ip:nxt]
            below = np.where(seg < lev)[0]
            if len(below) == 0:
                rec[f'APD{X}'] = np.nan
                continue
            j = ip + below[0]
            # linear interpolation between j-1 and j
            y0, y1 = s[j - 1], s[j]
            frac = (y0 - lev) / (y0 - y1) if y0 != y1 else 0
            rec[f'APD{X}'] = (t[j - 1] + frac * dt - t[u]) * 1e3          # ms
        # contraction-related dip after the AP (cTnT-GFP motion)
        seg = s[ip:nxt]
        if len(seg) > 3:
            jm = int(np.argmin(seg))
            rec['dip_depth'] = base - seg[jm]
            rec['t_dip_ms'] = (t[ip + jm] - t[u]) * 1e3
        beats.append(rec)
    ibi = np.diff(t[up])
    return dict(ok=True, t=t, F=F, B=Bc, dff=dff, dff_s=s, up=up, pk=pk, beats=beats,
                ibi=ibi, bpm=60 / np.median(ibi) if len(ibi) else np.nan, noise=noise,
                anchors=(ta, fa))
