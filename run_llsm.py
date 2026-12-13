"""Chapter 2: action-potential analysis of LLSM FluoVolt recordings in atrial cardioids.

Reads the whole-frame and ROI mean-intensity traces exported from Fiji (CSV), detects the
beats, removes the diastolic baseline (PCHIP), measures APD50/80/90 and the beating rate,
applies the quality rules and writes the tables and figures of Chapter 2.

Usage
-----
    python run_llsm.py --data "path/to/Videos CSV" --out out

Expected data layout (one folder per cardioid and condition, as exported):

    <data>/AT1/CSV/Baseline/Baseline_WholeFrame.csv   (column 1: time in s, column 'Mean')
    <data>/AT1/CSV/Baseline/Baseline_ROI.csv          (columns Mean1 ... Mean10)
    ...                                               (see RECORDINGS below)
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import llsm_apd as L
import llsm_figs as G

# (cardioid, condition): (whole-frame CSV, ROI CSV), relative to --data
RECORDINGS = {
    ('AT1', 'Baseline'): ('AT1/CSV/Baseline/Baseline_WholeFrame.csv', 'AT1/CSV/Baseline/Baseline_ROI.csv'),
    ('AT2', 'Baseline'): ('AT2/CSV/Baseline/WholeFrame.csv', 'AT2/CSV/Baseline/Baseline_ROI.csv'),
    ('AT2', 'EP15min'): ('AT2/CSV/EP15min/EP15min_WholeFrame.csv', 'AT2/CSV/EP15min/EP15min_ROI.csv'),
    ('AT2', 'EP25min'): ('AT2/CSV/EP25min/WholeFrame.csv', 'AT2/CSV/EP25min/EP25min_ROI.csv'),
    ('AT3', 'Baseline'): ('AT3/CSV/Baseline/Baseline_WholeFrame.csv', 'AT3/CSV/Baseline/AT3_Baseline_ROI.csv'),
    ('AT3', 'EP5min'): ('AT3/CSV/EP5min/EP5min_WholeFrame.csv', 'AT3/CSV/EP5min/AT3_EP5min_ROI.csv'),
}
N_ROI = 10
# Trace that sets the beat clock of each recording (the cleanest one): 'WF' or an ROI number.
REF = {('AT1', 'Baseline'): 'WF', ('AT2', 'Baseline'): 'WF', ('AT2', 'EP15min'): 'WF',
       ('AT2', 'EP25min'): 1, ('AT3', 'Baseline'): 1, ('AT3', 'EP5min'): 1}
LAB = {'Baseline': 'baseline', 'EP15min': 'epinephrine 15 min',
       'EP25min': 'epinephrine 25 min', 'EP5min': 'epinephrine 5 min'}


# --------------------------------------------------------------------------- data
def load(data_dir):
    data = {}
    for k, (w, r) in RECORDINGS.items():
        W = pd.read_csv(os.path.join(data_dir, w))
        R = pd.read_csv(os.path.join(data_dir, r))
        assert len(R) == len(W), f'{k}: ROI and whole-frame files differ in length'
        t = W.iloc[:, 0].values
        rois = np.vstack([R[f'Mean{i}'].values for i in range(1, N_ROI + 1)])
        data[k] = dict(t=t, wf=W['Mean'].values, roi=rois)
        print(f'{k}: {len(t)} frames, {1 / np.median(np.diff(t)):.1f} frames/s, {t[-1]:.1f} s')
    return data


# --------------------------------------------------------------------------- analysis
def analyse_all(data):
    """Beat clock from the reference trace, then every trace analysed on that clock."""
    res = {}
    for k, d in data.items():
        tr = d['wf'] if REF[k] == 'WF' else d['roi'][REF[k] - 1]
        rr = L.analyse(d['t'], tr, q=90, min_sep=0.6)
        reft = d['t'][rr['up']]
        keep = reft > 1.0                     # skip beats in the first second
        reft, rr['pk'] = reft[keep], rr['pk'][keep]
        for key, F in [('WF', d['wf'])] + [(i + 1, d['roi'][i]) for i in range(N_ROI)]:
            res[(k, key)] = L.analyse(d['t'], F, ref=reft)
        res[(k, 'REF')] = rr
    return res


def interbeat_ratio(r):
    """AP amplitude divided by the SD of dF/F between beats (motion-artefact check)."""
    t, s = r['t'], r['dff_s']
    fs = 1 / np.median(np.diff(t))
    mask = np.ones(len(t), bool)
    for u in r['up']:
        mask[max(0, u - int(0.1 * fs)):u + int(0.8 * fs)] = False
    hp = s - pd.Series(s).rolling(int(fs), center=True, min_periods=1).median().values
    sd = np.std(hp[mask]) if mask.sum() > 100 else np.nan
    return np.median([b['amp'] for b in r['beats']]) / sd


def tables(data, res):
    """Per-beat table and per-trace summary with the quality rules."""
    beat_rows, sum_rows = [], []
    for k in data:
        nref = len(res[(k, 'REF')]['pk'])
        for key in ['WF'] + list(range(1, N_ROI + 1)):
            r = res[(k, key)]
            if not r['ok']:
                sum_rows.append(dict(cardioid=k[0], condition=k[1], trace=str(key),
                                     accepted=False, reason=r['reason']))
                continue
            b = pd.DataFrame(r['beats'])
            ib = interbeat_ratio(r)
            reasons = []
            if len(b) < 0.8 * nref:
                reasons.append('AP missing in >20% of beats')
            if b.snr.median() < 20:
                reasons.append('SNR<20')
            if b.amp.median() < 0.5 * b.dip_depth.median():
                reasons.append('contraction dip dominates')
            if ib < 3:
                reasons.append('AP <3x between-beat fluctuation (artefact)')
            if b.APD50.median() > 400:
                reasons.append('plateau >400 ms (motion)')
            acc = len(reasons) == 0
            for i, row in b.iterrows():
                beat_rows.append(dict(cardioid=k[0], condition=k[1], trace=str(key), beat=i + 1,
                                      accepted=acc, **{c: row[c] for c in
                                      ['t_up', 'amp', 'snr', 'APD50', 'APD80', 'APD90',
                                       'dip_depth', 't_dip_ms']}))
            sum_rows.append(dict(cardioid=k[0], condition=k[1], trace=str(key), accepted=acc,
                                 reason='; '.join(reasons), n_beats=len(b), n_ref=nref,
                                 bpm=r['bpm'], amp_pct=100 * b.amp.median(), snr=b.snr.median(),
                                 ap_to_interbeat=ib, dip_pct=100 * b.dip_depth.median(),
                                 APD50=b.APD50.median(), APD80=b.APD80.median(),
                                 APD90=b.APD90.median()))
    return pd.DataFrame(beat_rows), pd.DataFrame(sum_rows)


def per_recording(SUM, res):
    acc = SUM[SUM.accepted & (SUM.trace != 'WF')]
    T = acc.groupby(['cardioid', 'condition']).agg(
        n_ROI=('trace', 'count'),
        APD50_median=('APD50', 'median'), APD80_median=('APD80', 'median'),
        APD90_median=('APD90', 'median'),
        APD50_mean=('APD50', 'mean'), APD80_mean=('APD80', 'mean'),
        APD90_mean=('APD90', 'mean')).reset_index()
    T['bpm'] = [res[((c, cd), 'WF')]['bpm'] for c, cd in zip(T.cardioid, T.condition)]
    return T


# --------------------------------------------------------------------------- figures
def _row(SUM, k, trace):
    return SUM[(SUM.cardioid == k[0]) & (SUM.condition == k[1]) & (SUM.trace == str(trace))].iloc[0]


def aligned(r, pre=0.3, post=1.2):
    t = r['t']
    fs = 1 / np.median(np.diff(t))
    a, b = int(pre * fs), int(post * fs)
    W = [r['dff_s'][u - a:u + b] * 100 for u in r['up'] if u - a >= 0 and u + b < len(t)]
    return np.arange(-a, b) / fs, np.array(W)


def fig_whole_frame(res, SUM, k, path):
    r = res[(k, 'WF')]
    t = r['t']
    row = _row(SUM, k, 'WF')
    col = G.COND_COL[k[1]]
    fig, axs = plt.subplots(3, 1, figsize=(9, 12), gridspec_kw=dict(height_ratios=[1, 1, 1.2]))
    ax = axs[0]
    ax.plot(t, r['F'], color=G.GREY, lw=1.2, label='raw F')
    ax.plot(t, r['B'], color=G.BLACK, lw=3, label='diastolic baseline')
    ax.set_xlabel('time (s)'); ax.set_ylabel('F (a.u.)')
    ax.set_title(f'{k[0]}, {LAB[k[1]]}: whole frame'); ax.legend(loc='upper right'); G.letter(ax, 'a')
    ax = axs[1]
    ax.plot(t, r['dff'] * 100, color=col, lw=1.3)
    ax.plot(t[r['pk']], r['dff'][r['pk']] * 100, 'v', color=G.BLACK, ms=8)
    ax.axhline(0, color=G.BLACK, lw=1.2, ls='--')
    ax.set_xlabel('time (s)'); ax.set_ylabel('ΔF/F (%)')
    ax.set_title(f'Baseline removed: {row.bpm:.1f} beats/min, {int(row.n_beats)} beats'); G.letter(ax, 'b')
    ax = axs[2]
    tt, W = aligned(r)
    for w in W:
        ax.plot(tt, w, color=col, lw=0.8, alpha=0.35)
    ax.plot(tt, W.mean(0), color=G.BLACK, lw=3.5)
    ymax = W.mean(0).max()
    for i, (X, c) in enumerate(((50, G.GREEN), (80, G.ORANGE), (90, G.VERM))):
        v = row[f'APD{X}']
        ax.axvline(v / 1e3, color=c, lw=2.5, ls='--')
        ax.text(v / 1e3 + 0.02, ymax * (1 - 0.15 * i), f'APD{X} {v:.0f} ms', color=c,
                fontsize=15, fontweight='bold', va='top')
    ax.axhline(0, color=G.BLACK, lw=1.2, ls='--')
    ax.set_xlabel('time from upstroke (s)'); ax.set_ylabel('ΔF/F (%)')
    ok = '' if row.accepted else '  (excluded: artefact-dominated)'
    ax.set_title('All beats aligned, mean in black' + ok); G.letter(ax, 'c')
    for a in axs:
        G.bold_ticks(a)
    fig.tight_layout(h_pad=1.2); fig.savefig(path); plt.close(fig)


def fig_rois(res, SUM, k, path, win=12.0, t0=10.0):
    cmap = plt.get_cmap('tab10')
    fig, axs = plt.subplots(1, 2, figsize=(14, 11), gridspec_kw=dict(width_ratios=[1.6, 1]))
    ax = axs[0]
    t = res[(k, 'WF')]['t']
    m = (t >= t0) & (t <= t0 + win)
    for i in range(N_ROI):
        r = res[(k, i + 1)]
        if not r['ok']:
            continue
        row = _row(SUM, k, i + 1)
        off = -i * 1.6
        amp = np.median([b['amp'] for b in r['beats']]) * 100
        c = cmap(i) if row.accepted else G.GREY
        ax.plot(t[m] - t0, r['dff_s'][m] * 100 / amp + off, color=c,
                lw=1.8 if row.accepted else 1.2, ls='-' if row.accepted else (0, (3, 2)))
        ax.text(-0.3, off, f'ROI {i + 1}', ha='right', va='center', fontsize=15, fontweight='bold', color=c)
        ax.text(win + 0.3, off, f'{row.APD90:.0f} ms' if row.accepted else 'excluded',
                ha='left', va='center', fontsize=14, fontweight='bold', color=c)
    ax.set_yticks([]); ax.spines['left'].set_visible(False)
    ax.set_xlim(-2.6, win + 2.8); ax.set_xticks(range(0, int(win) + 1, 2)); ax.set_xlabel('time (s)')
    ax.set_title(f'{k[0]}, {LAB[k[1]]}: {N_ROI} ROIs ({_row(SUM, k, "WF").bpm:.1f} beats/min)')
    ax.text(win + 0.3, 1.4, 'APD90', ha='left', fontsize=14, fontweight='bold')
    ax.plot([-1.9, -1.9], [-15.4, -14.4], color=G.BLACK, lw=3)
    ax.text(-2.0, -14.9, '1 AP', ha='right', va='center', fontsize=13, fontweight='bold')
    G.letter(ax, 'a', dx=-0.02)
    ax = axs[1]
    hs = []
    for i in range(N_ROI):
        r = res[(k, i + 1)]
        if not (r['ok'] and _row(SUM, k, i + 1).accepted):
            continue
        tt, W = aligned(r, 0.2, 0.8)
        mb = W.mean(0)
        fs = 1 / np.median(np.diff(r['t']))
        base = np.median(mb[:int(0.15 * fs)])
        hs += ax.plot(tt, (mb - base) / (mb.max() - base), color=cmap(i), lw=2.5, label=f'ROI {i + 1}')
    ax.axhline(0, color=G.BLACK, lw=1.2, ls='--')
    ax.set_xlabel('time from upstroke (s)'); ax.set_ylabel('normalised ΔF/F')
    lo, _ = ax.get_ylim(); ax.set_ylim(max(lo, -2.6), 1.15)
    ax.set_title('Mean AP per accepted ROI'); G.letter(ax, 'b')
    ax.legend(handles=hs, loc='upper center', bbox_to_anchor=(0.5, -0.13), ncol=3, fontsize=13,
              handlelength=1.2, columnspacing=0.8)
    for a in axs:
        G.bold_ticks(a)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_apd_summary(SUM, path):
    order = list(RECORDINGS)
    xl = ['AT1\nbase', 'AT2\nbase', 'AT2\nEpi 15', 'AT2\nEpi 25', 'AT3\nbase', 'AT3\nEpi 5']
    xpos = [0, 1.4, 2.4, 3.4, 4.8, 5.8]
    rng = np.random.default_rng(1)
    fig, axs = plt.subplots(3, 1, figsize=(10, 13), sharex=True)
    for a, X in zip(axs, (50, 80, 90)):
        for x, k in zip(xpos, order):
            sel = SUM[(SUM.cardioid == k[0]) & (SUM.condition == k[1]) & (SUM.trace != 'WF') & SUM.accepted]
            col = G.COND_COL[k[1]]
            a.boxplot(sel[f'APD{X}'], positions=[x], widths=0.55, showfliers=False, patch_artist=True,
                      boxprops=dict(facecolor=col, alpha=0.25, edgecolor=col, lw=2.2),
                      medianprops=dict(color=col, lw=3.5), whiskerprops=dict(color=col, lw=2.2),
                      capprops=dict(color=col, lw=2.2))
            jx = x + rng.uniform(-0.17, 0.17, len(sel))
            filled = (sel.amp_pct >= sel.dip_pct).values
            a.scatter(jx[filled], sel[f'APD{X}'].values[filled], s=70, color=col, edgecolor='white', lw=1.2, zorder=3)
            a.scatter(jx[~filled], sel[f'APD{X}'].values[~filled], s=70, facecolor='white', edgecolor=col, lw=2.2, zorder=3)
            wf = _row(SUM, k, 'WF')
            if wf.accepted:
                a.scatter([x + 0.42], [wf[f'APD{X}']], marker='D', s=90, color=G.BLACK, zorder=4)
            if X == 50:
                a.text(x, -0.02, f'n={len(sel)}', transform=a.get_xaxis_transform(), ha='center',
                       va='top', fontsize=13, fontweight='bold')
        a.set_ylabel(f'APD{X} (ms)'); G.bold_ticks(a)
        for xs in (0.7, 4.1):
            a.axvline(xs, color='0.8', lw=1.5)
    axs[-1].set_xticks(xpos); axs[-1].set_xticklabels(xl); G.bold_ticks(axs[-1])
    h = [Line2D([], [], marker='o', ls='', ms=10, color=G.BLUE, label='baseline'),
         Line2D([], [], marker='o', ls='', ms=10, color=G.VERM, label='epinephrine 5/15 min'),
         Line2D([], [], marker='o', ls='', ms=10, color=G.PURP, label='epinephrine 25 min'),
         Line2D([], [], marker='o', ls='', ms=10, mfc='white', mec=G.GREY, mew=2, label='contraction dip > AP'),
         Line2D([], [], marker='D', ls='', ms=9, color=G.BLACK, label='whole frame')]
    axs[0].legend(handles=h, loc='upper center', bbox_to_anchor=(0.5, 1.55), ncol=2, fontsize=14)
    for a, lt in zip(axs, 'abc'):
        G.letter(a, lt, dx=-0.11)
    fig.tight_layout(h_pad=1.0); fig.savefig(path); plt.close(fig)


def fig_rate_apd(res, SUM, path):
    seq = {'AT1': [('Baseline', 0)], 'AT2': [('Baseline', 0), ('EP15min', 15), ('EP25min', 25)],
           'AT3': [('Baseline', 0), ('EP5min', 5)]}
    mk = {'AT1': 's', 'AT2': 'o', 'AT3': '^'}
    cc = {'AT1': G.BLACK, 'AT2': G.BLUE, 'AT3': G.GREEN}
    fig, axs = plt.subplots(1, 2, figsize=(13, 6))
    ax = axs[0]
    for c, lst in seq.items():
        xs = [m for _, m in lst]
        ys = [res[((c, cd), 'WF')]['bpm'] for cd, _ in lst]
        ax.plot(xs, ys, '-', color=cc[c], lw=3, marker=mk[c], ms=12, mec='white', mew=1.5, label=c)
        for x, y in zip(xs, ys):
            ax.text(x + 0.6, y + 0.6, f'{y:.0f}', fontsize=14, fontweight='bold', color=cc[c])
    ax.set_xlabel('time in epinephrine (min)'); ax.set_ylabel('beating rate (beats/min)')
    ax.set_xticks([0, 5, 15, 25]); ax.set_ylim(10, 40); ax.legend(loc='lower right')
    ax.set_title('Beating rate'); G.letter(ax, 'a', dx=-0.18)
    ax = axs[1]
    for c, lst in seq.items():
        xs, ys = [], []
        for cd, _ in lst:
            sel = SUM[(SUM.cardioid == c) & (SUM.condition == cd) & (SUM.trace != 'WF') & SUM.accepted]
            xs.append(res[((c, cd), 'WF')]['bpm']); ys.append(sel.APD90.median())
        ax.plot(xs, ys, '-', color=cc[c], lw=3, marker=mk[c], ms=12, mec='white', mew=1.5, label=c)
        for (cd, _), x, y in zip(lst, xs, ys):
            ax.text(x + 0.5, y + 6, G.COND_LAB[cd], fontsize=13, fontweight='bold', color=cc[c])
    ax.set_xlabel('beating rate (beats/min)'); ax.set_ylabel('median APD90 of ROIs (ms)')
    ax.set_title('APD90 versus rate'); ax.set_xlim(15, 40); G.letter(ax, 'b', dx=-0.18)
    for a in axs:
        G.bold_ticks(a)
    fig.tight_layout(); fig.savefig(path); plt.close(fig)


def fig_method(res, path, k=('AT2', 'Baseline'), ib=10):
    r = res[(k, 'WF')]
    t = r['t']
    fig, axs = plt.subplots(3, 1, figsize=(9, 12), gridspec_kw=dict(height_ratios=[1, 1, 1.15]))
    ax = axs[0]
    ax.plot(t, r['F'], color=G.GREY, lw=1.2, label='raw whole-frame F')
    ax.plot(t, r['B'], color=G.BLUE, lw=3, label='diastolic baseline')
    ax.set_xlabel('time (s)'); ax.set_ylabel('F (a.u.)'); ax.set_title('Raw fluorescence and baseline')
    ax.legend(loc='upper right'); G.letter(ax, 'a')
    ax = axs[1]
    ax.plot(t, r['dff'] * 100, color=G.BLACK, lw=1.2)
    ax.plot(t[r['pk']], r['dff'][r['pk']] * 100, 'v', color=G.VERM, ms=9, label='detected AP')
    ax.axhline(0, color=G.BLUE, lw=1.5, ls='--')
    ax.set_xlabel('time (s)'); ax.set_ylabel('ΔF/F (%)')
    ax.set_title(f'Baseline removed: {r["bpm"]:.1f} beats/min'); ax.legend(loc='upper right'); G.letter(ax, 'b')
    ax = axs[2]
    t0 = r['beats'][ib]['t_up']
    m = (t > t0 - 0.4) & (t < t0 + 1.6)
    ax.plot(t[m] - t0, r['dff_s'][m] * 100, color=G.BLACK, lw=2.5)
    G.apd_markers(ax, r, ib, t0)
    seg = (t > t0 + 0.15) & (t < t0 + 1.2)
    jm = np.argmin(np.where(seg, r['dff_s'], np.inf))
    ax.annotate('contraction dip\n(cTnT-GFP)', (t[jm] - t0, r['dff_s'][jm] * 100), (0.8, 3.0),
                fontsize=15, fontweight='bold', color=G.PURP,
                arrowprops=dict(arrowstyle='->', lw=2.5, color=G.PURP))
    ax.axhline(0, color=G.BLUE, lw=1.5, ls='--')
    ax.set_xlabel('time from upstroke (s)'); ax.set_ylabel('ΔF/F (%)'); ax.set_title('One beat: APD50, APD80, APD90')
    h = [Line2D([], [], color=c, lw=3, marker='o') for c in (G.GREEN, G.ORANGE, G.VERM)]
    ax.legend(h, ['APD50', 'APD80', 'APD90'], loc='upper right'); G.letter(ax, 'c')
    for a in axs:
        G.bold_ticks(a)
    fig.tight_layout(h_pad=1.5); fig.savefig(path); plt.close(fig)


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--data', required=True, help="folder 'Videos CSV' with AT1, AT2, AT3")
    ap.add_argument('--out', default='out', help='output folder (default: out)')
    ap.add_argument('--no-figures', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    data = load(a.data)
    res = analyse_all(data)
    BEATS, SUM = tables(data, res)
    BEATS.to_csv(os.path.join(a.out, 'llsm_beats.csv'), index=False)
    SUM.round(2).to_csv(os.path.join(a.out, 'llsm_trace_summary.csv'), index=False)
    T = per_recording(SUM, res)
    T.round(1).to_csv(os.path.join(a.out, 'llsm_apd_per_recording.csv'), index=False)
    print(T.round(1).to_string(index=False))

    if not a.no_figures:
        G.big_style()
        for k in data:
            fig_whole_frame(res, SUM, k, os.path.join(a.out, f'fig_llsm_WF_{k[0]}_{k[1]}.png'))
            fig_rois(res, SUM, k, os.path.join(a.out, f'fig_llsm_ROI_{k[0]}_{k[1]}.png'))
        fig_apd_summary(SUM, os.path.join(a.out, 'fig_llsm_apd_summary.png'))
        fig_rate_apd(res, SUM, os.path.join(a.out, 'fig_llsm_rate_apd.png'))
        fig_method(res, os.path.join(a.out, 'fig_llsm_method.png'))
    print('done:', a.out)


if __name__ == '__main__':
    main()
