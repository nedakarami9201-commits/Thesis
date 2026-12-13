"""
Figures and data tables for the frequency-domain simulation (thesis Chapter 3).
Reads the case files written by frequency_domain_200x700.py (fd_cases/) and
(size series: the 'sz_' cases, all sizes on one shared grid)
writes one PNG and one CSV per figure into fd_figures/ next to this script.

    python make_fd_figures.py
Needs numpy, pandas, matplotlib.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.ticker
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpa
from matplotlib.colors import LogNorm

HERE = Path(__file__).resolve().parent
CASES = HERE / 'fd_cases'
OUT = HERE / 'fd_figures'
FW = 6.0                                   # thesis text width (in)
SIZES = [500, 600, 700, 800, 900, 1000]
C_GLOBAL, C_LOCAL = '#1F77B4', '#D95F02'
C_FAB, C_OPT = '#1F77B4', '#7B3294'
F_READ = 1e4                               # read-out frequency for size series (Hz)

STYLE = {'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 9, 'legend.fontsize': 8,
         'xtick.labelsize': 7, 'ytick.labelsize': 7, 'axes.spines.top': False,
         'axes.spines.right': False, 'axes.titlelocation': 'left', 'legend.frameon': False,
         'savefig.dpi': 400, 'savefig.bbox': 'tight', 'xtick.direction': 'out',
         'ytick.direction': 'out'}


def load(tag):
    return dict(np.load(CASES / f'{tag}.npz', allow_pickle=True))


def have(tag):
    return (CASES / f'{tag}.npz').exists()


def size_colors(n):
    return [plt.cm.Blues(v) for v in np.linspace(0.4, 0.95, n)]


def letter(ax, s, dx=-0.16, dy=1.04):
    ax.text(dx, dy, s, transform=ax.transAxes, fontweight='bold', fontsize=10, va='bottom')


def draw_geometry(ax, d_um, gap_um, mode, color='w'):
    r = d_um / 2000
    ax.add_patch(mpa.Circle((0, r), r, fill=False, ec='#F28E2B', lw=1.2))
    g = gap_um / 1000
    els = [(-g / 2 - 0.2, -g / 2), (g / 2, g / 2 + 0.2)] if mode == 'global' else [(-0.015, 0.015), (g / 2, g / 2 + 0.2)]
    for a, b in els:
        ax.add_patch(mpa.Rectangle((a, -0.03), b - a, 0.03, color='#D4A017', clip_on=False))


def spectra_table(tags):
    rows = []
    for t in tags:
        r = load(t)
        for f, z in zip(r['freqs'], r['Z']):
            rows.append(dict(case=t, d_um=int(r['d_um']), gap_um=int(r['gap_um']), mode=str(r['mode']),
                             double_layer=bool(r['dl']), f_Hz=f, Z_mag_ohm=abs(z),
                             Z_phase_deg=np.degrees(np.angle(z)), Z_re_ohm=z.real, Z_im_ohm=z.imag))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ Part A
def fig01_potential():
    fig, axs = plt.subplots(1, 2, figsize=(FW, 2.5), sharey=True, constrained_layout=True)
    rows = []
    for ax, mode, lab in [(axs[0], 'global', 'a'), (axs[1], 'local', 'b')]:
        r = load(f'g1000_{mode}_d500')
        phi = np.real(r['map_phi']) * 1e3                           # mV
        im = ax.pcolormesh(r['xc'] / 1000, r['zc'] / 1000, phi.T, cmap='viridis', vmin=0, vmax=10,
                           shading='nearest', rasterized=True)
        draw_geometry(ax, 500, 1000, mode)
        ax.set_xlim(-0.9, 0.9); ax.set_ylim(-0.03, 0.75); ax.set_aspect('equal')
        ax.set_xlabel('x (mm)')
        ax.set_title('Global mode' if mode == 'global' else 'Local mode')
        letter(ax, lab, dx=-0.12)
        X, Zg = np.meshgrid(r['xc'], r['zc'], indexing='ij')
        rows.append(pd.DataFrame(dict(mode=mode, x_um=X.ravel(), z_um=Zg.ravel(), phi_mV=phi.ravel())))
    axs[0].set_ylabel('Height above substrate (mm)')
    fig.colorbar(im, ax=axs, shrink=0.85, pad=0.02).set_label('Electric potential (mV)')
    return fig, pd.concat(rows)


def fig02_current_density():
    fig, axs = plt.subplots(1, 2, figsize=(FW, 2.5), sharey=True, constrained_layout=True)
    rows = []
    for ax, mode, lab in [(axs[0], 'global', 'a'), (axs[1], 'local', 'b')]:
        r = load(f'g1000_{mode}_d500')
        Jm = r['map_Jmag']; xc, zc = r['xc'] / 1000, r['zc'] / 1000
        im = ax.pcolormesh(xc, zc, Jm.T, norm=LogNorm(1e-3, 1e2), cmap='magma', shading='nearest',
                           rasterized=True)
        # arrows: direction of the real part of J on a regular sub-grid
        xs = np.linspace(-0.85, 0.85, 18); zs = np.linspace(0.05, 0.7, 8)
        ix = [int(np.argmin(abs(xc - x))) for x in xs]; iz = [int(np.argmin(abs(zc - z))) for z in zs]
        Jx = np.real(r['map_Jx'])[np.ix_(ix, iz)]; Jz = np.real(r['map_Jz'])[np.ix_(ix, iz)]
        n = np.hypot(Jx, Jz) + 1e-30
        XX, ZZ = np.meshgrid(xc[ix], zc[iz], indexing='ij')
        ax.quiver(XX, ZZ, Jx / n, Jz / n, color='w', scale=20, width=0.006, headwidth=4, alpha=0.9,
                  angles='xy', pivot='mid')
        draw_geometry(ax, 500, 1000, mode)
        ax.set_xlim(-0.9, 0.9); ax.set_ylim(-0.03, 0.75); ax.set_aspect('equal'); ax.set_xlabel('x (mm)')
        ax.set_title('Global mode' if mode == 'global' else 'Local mode')
        letter(ax, lab, dx=-0.12)
        X, Zg = np.meshgrid(r['xc'], r['zc'], indexing='ij')
        rows.append(pd.DataFrame(dict(mode=mode, x_um=X.ravel(), z_um=Zg.ravel(), J_Apm2=Jm.ravel())))
    axs[0].set_ylabel('Height above substrate (mm)')
    fig.colorbar(im, ax=axs, shrink=0.85, pad=0.02).set_label('|J| (A m$^{-2}$)')
    return fig, pd.concat(rows)


def fig03_J_profiles():
    fig, axs = plt.subplots(1, 2, figsize=(FW, 2.3), sharey=True, constrained_layout=True)
    rows = []
    for ax, which, lab in [(axs[0], 'top', 'a'), (axs[1], 'bot', 'b')]:
        for mode, c in (('global', C_GLOBAL), ('local', C_LOCAL)):
            r = load(f'g1000_{mode}_d500')
            p = r[f'prof_{which}'][0]; x = r['xc'] / 1000
            sel = abs(x) <= 1.0
            ax.plot(x[sel], p[sel], color=c, lw=1.3, label=mode)
            rows.append(pd.DataFrame(dict(mode=mode, line=which, z_um=float(r[f'z_{which}']),
                                          x_um=r['xc'][sel], J_Apm2=p[sel])))
        ax.axvspan(-0.25, 0.25, color='#F28E2B', alpha=0.12, lw=0)
        ax.set_yscale('log'); ax.set_xlabel('x (mm)')
        ax.set_title('Top of the organoid (0.9 d)' if which == 'top' else 'Bottom of the organoid (0.1 d)')
        letter(ax, lab)
    axs[0].set_ylabel('|J| at 10 kHz (A m$^{-2}$)')
    axs[0].legend(loc='center right')
    return fig, pd.concat(rows)


def fig04_J_vs_freq():
    fig, axs = plt.subplots(1, 2, figsize=(FW, 2.3), constrained_layout=True)
    rows = []
    for ax, mode, lab in [(axs[0], 'global', 'a'), (axs[1], 'local', 'b')]:
        r = load(f'g1000_{mode}_d500'); f = r['freqs']
        ax.plot(f, r['J_top'], '-o', ms=3, color='#4D4D4D', label='top (0.9 d)')
        ax.plot(f, r['J_bot'], '-s', ms=3, color=C_GLOBAL if mode == 'global' else C_LOCAL,
                label='bottom (0.1 d)')
        ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('Frequency (Hz)')
        ax.set_title(f'{mode.capitalize()} mode'); letter(ax, lab, dx=-0.26); ax.legend(loc='center right')
        ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(subs=(1, 2, 5)))
        ax.yaxis.set_major_formatter(matplotlib.ticker.FormatStrFormatter('%g'))
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        rows.append(pd.DataFrame(dict(mode=mode, f_Hz=f, J_top=r['J_top'], J_bottom=r['J_bot'])))
    axs[0].set_ylabel('|J| on the organoid axis (A m$^{-2}$)')
    return fig, pd.concat(rows)


def _impedance_pair(kind):
    tags = ['g1000_global_d500', 'g1000_local_d500']
    df = spectra_table(tags)
    if kind == 'nyquist':
        fig, axs = plt.subplots(1, 2, figsize=(FW, 2.4), constrained_layout=True)
        for ax, t, c, lab in [(axs[0], tags[0], C_GLOBAL, 'a'), (axs[1], tags[1], C_LOCAL, 'b')]:
            s = df[df.case == t]
            scale, unit = (1, 'Ω') if 'global' in t else (1e3, 'kΩ')
            ax.plot(s.Z_re_ohm / scale, -s.Z_im_ohm / scale, '-o', ms=3, color=c)
            ax.annotate('10 MHz', (s.Z_re_ohm.iloc[-1] / scale, -s.Z_im_ohm.iloc[-1] / scale),
                        textcoords='offset points', xytext=(4, -12), fontsize=7)
            ax.annotate('10 kHz', (s.Z_re_ohm.iloc[0] / scale, -s.Z_im_ohm.iloc[0] / scale),
                        textcoords='offset points', xytext=(-30, 6), fontsize=7)
            ax.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(4))
            ax.ticklabel_format(axis='x', useOffset=False)
            ax.set_xlabel(f"Z' ({unit})"); ax.set_ylabel(f"−Z'' ({unit})")
            ax.set_title('Global mode' if 'global' in t else 'Local mode'); letter(ax, lab, dx=-0.22)
            ax.margins(0.08)
        return fig, df
    fig, ax = plt.subplots(figsize=(3.5, 2.6), constrained_layout=True)
    for t, c, name in [(tags[0], C_GLOBAL, 'global'), (tags[1], C_LOCAL, 'local')]:
        s = df[df.case == t]
        y = s.Z_mag_ohm if kind == 'mag' else s.Z_phase_deg
        ax.plot(s.f_Hz, y, '-o', ms=3, color=c, label=name)
    ax.set_xscale('log'); ax.set_xlabel('Frequency (Hz)')
    if kind == 'mag':
        ax.set_yscale('log'); ax.set_ylabel('|Z| (Ω)'); ax.set_title('Local mode: ~70× higher impedance')
    else:
        ax.set_ylabel('Phase (°)'); ax.set_title('Phase stays near 0° (resistive)')
    ax.legend()
    return fig, df


def fig05_Zmag(): return _impedance_pair('mag')
def fig06_Zphase(): return _impedance_pair('phase')
def fig07_nyquist(): return _impedance_pair('nyquist')


# ------------------------------------------------------------------ Part B: size series
def _size_series(kind, gap=1000):
    fig, axs = plt.subplots(1, 2, figsize=(FW, 2.5), constrained_layout=True)
    tags = [f'sz_g{gap}_{m}_d{d}' for m in ('global', 'local') for d in [0] + SIZES]
    df = spectra_table([t for t in tags if have(t)])
    cols = size_colors(len(SIZES))
    for ax, mode, lab in [(axs[0], 'global', 'a'), (axs[1], 'local', 'b')]:
        scale = 1 if mode == 'global' else 1e3
        unit = 'Ω' if mode == 'global' else 'kΩ'
        for d, c in zip([0] + SIZES, ['0.55'] + cols):
            s = df[(df['mode'] == mode) & (df.d_um == d)]
            if s.empty: continue
            ls = '--' if d == 0 else '-'
            name = 'empty well' if d == 0 else f'{d/1000:.1f} mm'
            if kind == 'mag':
                ax.plot(s.f_Hz, s.Z_mag_ohm / scale, ls, color=c, lw=1.2, label=name)
            elif kind == 'phase':
                ax.plot(s.f_Hz, s.Z_phase_deg, ls, color=c, lw=1.2, label=name)
            else:
                ax.plot(s.Z_re_ohm / scale, -s.Z_im_ohm / scale, ls, marker='o', ms=2, color=c, lw=1.1, label=name)
        if kind in ('mag', 'phase'):
            ax.set_xscale('log'); ax.set_xlabel('Frequency (Hz)')
            ax.set_ylabel(f'|Z| ({unit})' if kind == 'mag' else 'Phase (°)')
        else:
            ax.set_xlabel(f"Z' ({unit})"); ax.set_ylabel(f"−Z'' ({unit})")
        ax.set_title(f'{mode.capitalize()} mode'); letter(ax, lab, dx=-0.2); ax.margins(0.05)
    axs[1].legend(title='Organoid', fontsize=7, title_fontsize=7, loc='center left', bbox_to_anchor=(1.0, 0.5))
    return fig, df


def fig08_size_mag(): return _size_series('mag')
def fig09_size_phase(): return _size_series('phase')
def fig10_size_nyquist(): return _size_series('nyquist')


def _dZ(gap, mode):
    z0 = abs(load(f'sz_g{gap}_{mode}_d0')['Z'][0])
    out = []
    for d in SIZES:
        r = load(f'sz_g{gap}_{mode}_d{d}')
        i = int(np.argmin(abs(r['freqs'] - F_READ)))
        out.append(dict(gap_um=gap, mode=mode, d_um=d, Z_ohm=abs(r['Z'][i]), Z_empty_ohm=z0,
                        dZ_ohm=abs(r['Z'][i]) - z0, dZ_pct=100 * (abs(r['Z'][i]) - z0) / z0))
    df = pd.DataFrame(out)
    df['slope_ohm_per_10um'] = np.gradient(df.dZ_ohm, df.d_um) * 10
    df['slope_pct_per_10um'] = np.gradient(df.dZ_pct, df.d_um) * 10
    return df


def fig11_contraction():
    fig, axs = plt.subplots(1, 2, figsize=(FW, 2.4), constrained_layout=True)
    dfs = []
    for ax, mode, c, lab in [(axs[0], 'global', C_GLOBAL, 'a'), (axs[1], 'local', C_LOCAL, 'b')]:
        df = _dZ(1000, mode); dfs.append(df)
        ax.plot(df.d_um / 1000, df.dZ_pct, '-o', ms=3.5, color=c)
        s = df.slope_pct_per_10um.mean()
        ax.text(0.04, 0.92, f'mean slope: {s:.2f} % per 10 µm', transform=ax.transAxes, fontsize=7)
        ax.set_xlabel('Organoid diameter (mm)'); ax.set_ylabel('Δ|Z| vs empty well (%)')
        ax.set_title(f'{mode.capitalize()} mode, 10 kHz'); letter(ax, lab, dx=-0.2); ax.margins(0.06)
    return fig, pd.concat(dfs)


def _J_vs_size(gap):
    out = []
    for d in SIZES:
        r = load(f'sz_g{gap}_global_d{d}'); i = int(np.argmin(abs(r['freqs'] - F_READ)))
        out.append(dict(gap_um=gap, d_um=d, J_top=r['J_top'][i], J_bottom=r['J_bot'][i]))
    return pd.DataFrame(out)


def fig12_J_vs_size():
    df = _J_vs_size(1000)
    fig, ax = plt.subplots(figsize=(3.5, 2.6), constrained_layout=True)
    ax.plot(df.d_um / 1000, df.J_top, '-o', ms=3.5, color='#4D4D4D', label='top (0.9 d)')
    ax.plot(df.d_um / 1000, df.J_bottom, '-s', ms=3.5, color=C_GLOBAL, label='bottom (0.1 d)')
    ax.set_xlabel('Organoid diameter (mm)'); ax.set_ylabel('|J| at 10 kHz (A m$^{-2}$)')
    ax.set_title('Global mode: current reaches the top less as size grows'); ax.legend(); ax.margins(0.06)
    return fig, df


# ------------------------------------------------------------------ Part C: gap
def fig13_gap_spectra():
    tags = ['g1000_global_d500', 'g1750_global_d500']
    df = spectra_table(tags)
    fig, axs = plt.subplots(1, 3, figsize=(FW, 2.2), constrained_layout=True)
    for t, c, name in [(tags[0], C_FAB, 'fabricated, 1.0 mm'), (tags[1], C_OPT, 'optimal, 1.75 mm')]:
        s = df[df.case == t]
        axs[0].plot(s.f_Hz, s.Z_mag_ohm, '-o', ms=2.5, color=c, label=name)
        axs[1].plot(s.f_Hz, s.Z_phase_deg, '-o', ms=2.5, color=c)
        axs[2].plot(s.Z_re_ohm, -s.Z_im_ohm, '-o', ms=2.5, color=c)
    for a in axs[:2]: a.set_xscale('log'); a.set_xlabel('Frequency (Hz)')
    axs[0].set_ylabel('|Z| (Ω)'); axs[1].set_ylabel('Phase (°)')
    axs[2].set_xlabel("Z' (Ω)"); axs[2].set_ylabel("−Z'' (Ω)")
    axs[0].set_title('Magnitude'); axs[1].set_title('Phase'); axs[2].set_title('Nyquist')
    axs[0].legend(fontsize=7)
    for a, l in zip(axs, 'abc'): letter(a, l, dx=-0.3); a.margins(0.06)
    return fig, df


def fig14_gap_size():
    d1 = pd.concat([_dZ(1000, 'global'), _dZ(1750, 'global')])
    d2 = pd.concat([_J_vs_size(1000), _J_vs_size(1750)])
    fig, axs = plt.subplots(1, 2, figsize=(FW, 2.4), constrained_layout=True)
    for gap, c, name in [(1000, C_FAB, 'fabricated, 1.0 mm'), (1750, C_OPT, 'optimal, 1.75 mm')]:
        s = d1[d1.gap_um == gap]
        axs[0].plot(s.d_um / 1000, s.dZ_pct, '-o', ms=3.5, color=c, label=name)
        s = d2[d2.gap_um == gap]
        axs[1].plot(s.d_um / 1000, s.J_top, '--o', ms=3, color=c)
        axs[1].plot(s.d_um / 1000, s.J_bottom, '-s', ms=3, color=c)
    axs[0].set_ylabel('Δ|Z| vs empty well (%)'); axs[0].set_title('Impedance change, 10 kHz')
    axs[1].set_ylabel('|J| at 10 kHz (A m$^{-2}$)'); axs[1].set_title('Top (dashed) and bottom (solid)')
    axs[1].set_yscale('log')
    for a, l in zip(axs, 'ab'): a.set_xlabel('Organoid diameter (mm)'); letter(a, l, dx=-0.2); a.margins(0.06)
    axs[0].legend(fontsize=7)
    return fig, d1.merge(d2, on=['gap_um', 'd_um'])


# ------------------------------------------------------------------ Part D: double layer
def fig15_double_layer():
    tags = ['g1000_global_d500', 'g1000_global_d500_DL', 'g1000_local_d500', 'g1000_local_d500_DL']
    df = spectra_table(tags)
    fig, axs = plt.subplots(2, 3, figsize=(FW, 4.2), constrained_layout=True)
    for row, mode, c in [(0, 'global', C_GLOBAL), (1, 'local', C_LOCAL)]:
        for dl, ls, name in [(False, '-', 'without double layer'), (True, '--', 'with double layer')]:
            s = df[(df['mode'] == mode) & (df.double_layer == dl)]
            sc = 1 if mode == 'global' else 1e3
            axs[row, 0].plot(s.f_Hz, s.Z_mag_ohm / sc, ls, marker='o', ms=2.5, color=c, label=name)
            axs[row, 1].plot(s.f_Hz, s.Z_phase_deg, ls, marker='o', ms=2.5, color=c)
            axs[row, 2].plot(s.Z_re_ohm / sc, -s.Z_im_ohm / sc, ls, marker='o', ms=2.5, color=c)
        u = 'Ω' if mode == 'global' else 'kΩ'
        axs[row, 0].set_ylabel(f'|Z| ({u})'); axs[row, 1].set_ylabel('Phase (°)')
        axs[row, 2].set_xlabel(f"Z' ({u})"); axs[row, 2].set_ylabel(f"−Z'' ({u})")
        for a in axs[row, :2]: a.set_xscale('log'); a.set_xlabel('Frequency (Hz)')
        axs[row, 0].set_title(f'{mode.capitalize()}: magnitude'); axs[row, 1].set_title('Phase')
        axs[row, 2].set_title('Nyquist')
        axs[row, 0].legend(fontsize=7, loc='upper right')
    for a, l in zip(axs.ravel(), 'abcdef'): letter(a, l, dx=-0.3); a.margins(0.06)
    return fig, df


def fig17_with_without_organoid():
    """|Z|, phase and Nyquist with a 0.5 mm organoid and in the empty well, global and local."""
    tags = ['g1000_global_d0', 'g1000_global_d500', 'g1000_local_d0', 'g1000_local_d500']
    df = spectra_table(tags)
    fig, axs = plt.subplots(2, 3, figsize=(FW, 4.2), constrained_layout=True)
    for row, mode, c in [(0, 'global', C_GLOBAL), (1, 'local', C_LOCAL)]:
        sc, u = (1, 'Ω') if mode == 'global' else (1e3, 'kΩ')
        for d, ls, name in [(500, '-', 'with organoid (0.5 mm)'), (0, '--', 'empty well')]:
            s = df[df.case == f'g1000_{mode}_d{d}']; col = c if d else '0.45'
            axs[row, 0].plot(s.f_Hz, s.Z_mag_ohm / sc, ls, marker='o', ms=2.5, color=col, label=name)
            axs[row, 1].plot(s.f_Hz, s.Z_phase_deg, ls, marker='o', ms=2.5, color=col)
            axs[row, 2].plot(s.Z_re_ohm / sc, -s.Z_im_ohm / sc, ls, marker='o', ms=2.5, color=col)
        axs[row, 0].set_ylabel(f'|Z| ({u})'); axs[row, 1].set_ylabel('Phase (°)')
        axs[row, 2].set_xlabel(f"Z' ({u})"); axs[row, 2].set_ylabel(f"−Z'' ({u})")
        for a in axs[row, :2]: a.set_xscale('log'); a.set_xlabel('Frequency (Hz)')
        axs[row, 0].set_title(f'{mode.capitalize()}: magnitude'); axs[row, 1].set_title('Phase')
        axs[row, 2].set_title('Nyquist'); axs[row, 0].legend(fontsize=7, loc='center left')
    for a, l in zip(axs.ravel(), 'abcdef'): letter(a, l, dx=-0.32); a.margins(0.06)
    return fig, df


FIGURES = [('fig01_potential_global_local', fig01_potential),
           ('fig02_current_density_global_local', fig02_current_density),
           ('fig03_current_density_top_bottom_profiles', fig03_J_profiles),
           ('fig04_current_density_top_bottom_vs_frequency', fig04_J_vs_freq),
           ('fig05_impedance_magnitude_global_local', fig05_Zmag),
           ('fig06_impedance_phase_global_local', fig06_Zphase),
           ('fig07_nyquist_global_local', fig07_nyquist),
           ('fig08_size_impedance_magnitude', fig08_size_mag),
           ('fig09_size_impedance_phase', fig09_size_phase),
           ('fig10_size_nyquist', fig10_size_nyquist),
           ('fig11_size_impedance_change', fig11_contraction),
           ('fig12_size_current_density_top_bottom', fig12_J_vs_size),
           ('fig13_gap_impedance_spectra', fig13_gap_spectra),
           ('fig14_gap_size_series', fig14_gap_size),
           ('fig15_double_layer', fig15_double_layer),
           ('fig17_with_without_organoid', fig17_with_without_organoid)]


def main(only=None):
    plt.rcParams.update(STYLE)
    OUT.mkdir(exist_ok=True)
    for name, fn in FIGURES:
        if only and name not in only:
            continue
        try:
            fig, table = fn()
        except FileNotFoundError as e:
            print(f'{name}: skipped, missing case ({Path(str(e)).name})'); continue
        fig.savefig(OUT / f'{name}.png'); plt.close(fig)
        table.to_csv(OUT / f'{name}.csv', index=False)
        print(f'{name}: written')




# ======================================================================
# Combined thesis figures (lettered panels) for Chapter 3
# ======================================================================
def _map_panel(ax, mode, kind):
    r = load(f'g1000_{mode}_d500'); xc, zc = r['xc'] / 1000, r['zc'] / 1000
    if kind == 'phi':
        im = ax.pcolormesh(xc, zc, (np.real(r['map_phi']) * 1e3).T, cmap='viridis', vmin=0, vmax=10,
                           shading='nearest', rasterized=True)
    else:
        im = ax.pcolormesh(xc, zc, r['map_Jmag'].T, norm=LogNorm(1e-3, 1e2), cmap='magma',
                           shading='nearest', rasterized=True)
        xs = np.linspace(-0.85, 0.85, 16); zs = np.linspace(0.06, 0.7, 7)
        ix = [int(np.argmin(abs(xc - x))) for x in xs]; iz = [int(np.argmin(abs(zc - z))) for z in zs]
        Jx = np.real(r['map_Jx'])[np.ix_(ix, iz)]; Jz = np.real(r['map_Jz'])[np.ix_(ix, iz)]
        n = np.hypot(Jx, Jz) + 1e-30
        XX, ZZ = np.meshgrid(xc[ix], zc[iz], indexing='ij')
        ax.quiver(XX, ZZ, Jx / n, Jz / n, color='w', scale=20, width=0.006, headwidth=4, alpha=0.9,
                  angles='xy', pivot='mid')
    draw_geometry(ax, 500, 1000, mode)
    ax.set_xlim(-0.9, 0.9); ax.set_ylim(-0.03, 0.75); ax.set_aspect('equal')
    return im


def thesis_fields():
    """2x2: potential (a global, b local), current density (c global, d local)."""
    fig, axs = plt.subplots(2, 2, figsize=(FW, 4.3), constrained_layout=True)
    for row, kind, lab in [(0, 'phi', 'Electric potential (mV)'), (1, 'J', '|J| (A m$^{-2}$)')]:
        for col, mode in enumerate(('global', 'local')):
            ax = axs[row, col]; im = _map_panel(ax, mode, kind)
            ax.set_title(f'{mode.capitalize()} mode'); letter(ax, 'abcd'[2 * row + col], dx=-0.12)
            ax.set_xlabel('x (mm)')
            if col == 0: ax.set_ylabel('z (mm)')
            else: ax.set_yticklabels([])
        fig.colorbar(im, ax=axs[row, :], shrink=0.9, pad=0.02).set_label(lab)
    return fig, None


def thesis_top_bottom():
    """2x2: |J| profiles at top (a) and bottom (b); |J| vs frequency, global (c) and local (d)."""
    fig, axs = plt.subplots(2, 2, figsize=(FW, 4.4), constrained_layout=True)
    rows = []
    for ax, which, lab in [(axs[0, 0], 'top', 'a'), (axs[0, 1], 'bot', 'b')]:
        for mode, c in (('global', C_GLOBAL), ('local', C_LOCAL)):
            r = load(f'g1000_{mode}_d500'); p = r[f'prof_{which}'][0]; x = r['xc'] / 1000
            sel = abs(x) <= 1.0
            ax.plot(x[sel], p[sel], color=c, lw=1.3, label=mode)
            rows.append(pd.DataFrame(dict(panel=lab, mode=mode, line=which, x_um=r['xc'][sel], J_Apm2=p[sel])))
        ax.axvspan(-0.25, 0.25, color='#F28E2B', alpha=0.12, lw=0)
        ax.set_yscale('log'); ax.set_xlabel('x (mm)'); ax.set_ylim(3e-3, 80)
        ax.set_title('Line through the top (0.9 d)' if which == 'top' else 'Line through the bottom (0.1 d)')
        letter(ax, lab, dx=-0.2)
    axs[0, 0].set_ylabel('|J| at 10 kHz (A m$^{-2}$)'); axs[0, 1].set_yticklabels([])
    axs[0, 0].legend(loc='center right')
    for ax, mode, lab in [(axs[1, 0], 'global', 'c'), (axs[1, 1], 'local', 'd')]:
        r = load(f'g1000_{mode}_d500'); f = r['freqs']
        ax.plot(f, r['J_top'], '-o', ms=3, color='#4D4D4D', label='top (0.9 d)')
        ax.plot(f, r['J_bot'], '-s', ms=3, color=C_GLOBAL if mode == 'global' else C_LOCAL, label='bottom (0.1 d)')
        ax.set_xscale('log'); ax.set_yscale('log'); ax.set_ylim(3e-3, 10)
        ax.set_xlabel('Frequency (Hz)'); ax.set_title(f'{mode.capitalize()} mode, organoid axis')
        letter(ax, lab, dx=-0.2); ax.legend(loc='lower right' if mode == 'global' else 'center right', fontsize=7)
        rows.append(pd.DataFrame(dict(panel=lab, mode=mode, f_Hz=f, J_top=r['J_top'], J_bottom=r['J_bot'])))
    axs[1, 0].set_ylabel('|J| (A m$^{-2}$)'); axs[1, 1].set_yticklabels([])
    return fig, pd.concat(rows)


def thesis_size_spectra():
    """2x3: |Z|, phase, Nyquist for all sizes; global (top), local (bottom)."""
    fig, axs = plt.subplots(2, 3, figsize=(FW, 4.4), constrained_layout=True)
    tags = [f'sz_g1000_{m}_d{d}' for m in ('global', 'local') for d in [0] + SIZES]
    df = spectra_table([t for t in tags if have(t)])
    cols = size_colors(len(SIZES))
    for row, mode in enumerate(('global', 'local')):
        sc, u = (1, 'Ω') if mode == 'global' else (1e3, 'kΩ')
        for d, c in zip([0] + SIZES, ['0.55'] + cols):
            s = df[(df['mode'] == mode) & (df.d_um == d)]
            if s.empty: continue
            ls = '--' if d == 0 else '-'
            name = 'empty well' if d == 0 else f'{d/1000:.1f} mm'
            axs[row, 0].plot(s.f_Hz, s.Z_mag_ohm / sc, ls, color=c, lw=1.2, label=name)
            axs[row, 1].plot(s.f_Hz, s.Z_phase_deg, ls, color=c, lw=1.2)
            axs[row, 2].plot(s.Z_re_ohm / sc, -s.Z_im_ohm / sc, ls, marker='o', ms=1.8, color=c, lw=1.0)
        for a in axs[row, :2]: a.set_xscale('log'); a.set_xlabel('Frequency (Hz)')
        axs[row, 0].set_ylabel(f'|Z| ({u})'); axs[row, 1].set_ylabel('Phase (°)')
        axs[row, 2].set_xlabel(f"Z' ({u})"); axs[row, 2].set_ylabel(f"−Z'' ({u})")
        axs[row, 2].xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(3))
        axs[row, 0].set_title(f'{mode.capitalize()}: magnitude'); axs[row, 1].set_title('Phase')
        axs[row, 2].set_title('Nyquist')
    handles, labels = axs[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='outside lower center', ncol=7, fontsize=7, title='Organoid diameter',
               title_fontsize=7)
    for a, l in zip(axs.ravel(), 'abcdef'): letter(a, l, dx=-0.34); a.margins(0.05)
    return fig, df


def thesis_size_readout():
    """(a) change of |Z| vs empty well against diameter, global and local, 10 kHz;
    (b) |J| at top and bottom against diameter, global mode."""
    fig, axs = plt.subplots(1, 2, figsize=(FW, 2.5), constrained_layout=True)
    dg, dl = _dZ(1000, 'global'), _dZ(1000, 'local')
    axs[0].plot(dg.d_um / 1000, dg.dZ_pct, '-o', ms=3.5, color=C_GLOBAL, label='global')
    ax2 = axs[0].twinx()
    ax2.plot(dl.d_um / 1000, dl.dZ_pct, '-s', ms=3.5, color=C_LOCAL, label='local')
    ax2.spines['right'].set_visible(True); ax2.set_ylabel('local: Δ|Z| (%)', color=C_LOCAL)
    ax2.tick_params(axis='y', colors=C_LOCAL)
    axs[0].set_ylabel('global: Δ|Z| (%)', color=C_GLOBAL); axs[0].tick_params(axis='y', colors=C_GLOBAL)
    axs[0].set_xlabel('Organoid diameter (mm)'); axs[0].set_title('Change against empty well, 10 kHz')
    js = _J_vs_size(1000)
    axs[1].plot(js.d_um / 1000, js.J_top, '-o', ms=3.5, color='#4D4D4D', label='top (0.9 d)')
    axs[1].plot(js.d_um / 1000, js.J_bottom, '-s', ms=3.5, color=C_GLOBAL, label='bottom (0.1 d)')
    axs[1].set_xlabel('Organoid diameter (mm)'); axs[1].set_ylabel('|J| at 10 kHz (A m$^{-2}$)')
    axs[1].set_title('Global mode, organoid axis'); axs[1].legend(fontsize=7); axs[1].margins(0.08)
    letter(axs[0], 'a', dx=-0.22); letter(axs[1], 'b', dx=-0.22)
    return fig, pd.concat([dg, dl, js.assign(mode='global')])


def thesis_gap():
    """Row 1: |Z|, phase, Nyquist for the two gaps (0.5 mm organoid).
    Row 2: change of |Z| against diameter, and |J| top/bottom against diameter, for both gaps."""
    fig = plt.figure(figsize=(FW, 4.4), constrained_layout=True)
    gs = fig.add_gridspec(2, 6)
    a = [fig.add_subplot(gs[0, 0:2]), fig.add_subplot(gs[0, 2:4]), fig.add_subplot(gs[0, 4:6]),
         fig.add_subplot(gs[1, 0:3]), fig.add_subplot(gs[1, 3:6])]
    tags = ['g1000_global_d500', 'g1750_global_d500']
    df = spectra_table(tags)
    for t, c, name in [(tags[0], C_FAB, 'fabricated, 1.0 mm'), (tags[1], C_OPT, 'optimal, 1.75 mm')]:
        s = df[df.case == t]
        a[0].plot(s.f_Hz, s.Z_mag_ohm, '-o', ms=2.5, color=c, label=name)
        a[1].plot(s.f_Hz, s.Z_phase_deg, '-o', ms=2.5, color=c)
        a[2].plot(s.Z_re_ohm, -s.Z_im_ohm, '-o', ms=2.5, color=c)
    for x in a[:2]: x.set_xscale('log'); x.set_xlabel('Frequency (Hz)')
    a[0].set_ylabel('|Z| (Ω)'); a[1].set_ylabel('Phase (°)')
    a[2].set_xlabel("Z' (Ω)"); a[2].set_ylabel("−Z'' (Ω)")
    a[0].set_title('Magnitude'); a[1].set_title('Phase'); a[2].set_title('Nyquist')
    a[0].legend(fontsize=7)
    d1 = pd.concat([_dZ(1000, 'global'), _dZ(1750, 'global')])
    d2 = pd.concat([_J_vs_size(1000), _J_vs_size(1750)])
    for gap, c in [(1000, C_FAB), (1750, C_OPT)]:
        s = d1[d1.gap_um == gap]; a[3].plot(s.d_um / 1000, s.dZ_pct, '-o', ms=3.5, color=c)
        s = d2[d2.gap_um == gap]
        a[4].plot(s.d_um / 1000, s.J_top, '--o', ms=3, color=c)
        a[4].plot(s.d_um / 1000, s.J_bottom, '-s', ms=3, color=c)
    a[3].set_ylabel('Δ|Z| vs empty well (%)'); a[3].set_title('Impedance change, 10 kHz')
    a[4].set_ylabel('|J| at 10 kHz (A m$^{-2}$)'); a[4].set_title('Top (dashed) and bottom (solid)')
    a[4].set_yscale('log')
    for x in a[3:]: x.set_xlabel('Organoid diameter (mm)')
    for x, l in zip(a, 'abcde'): letter(x, l, dx=-0.3 if l in 'abc' else -0.2); x.margins(0.06)
    return fig, d1.merge(d2, on=['gap_um', 'd_um'])


THESIS_FIGURES = [('fig_fields_global_local', thesis_fields),
                  ('fig_current_top_bottom', thesis_top_bottom),
                  ('fig_impedance_global_local', fig17_with_without_organoid),
                  ('fig_size_spectra', thesis_size_spectra),
                  ('fig_size_readout', thesis_size_readout),
                  ('fig_gap_comparison', thesis_gap),
                  ('fig_double_layer', fig15_double_layer)]


def main_thesis():
    plt.rcParams.update(STYLE)
    OUT.mkdir(exist_ok=True)
    for name, fn in THESIS_FIGURES:
        try:
            fig, table = fn()
        except FileNotFoundError as e:
            print(f'{name}: skipped, missing case ({Path(str(e)).name})'); continue
        fig.savefig(OUT / f'{name}.png'); plt.close(fig)
        if table is not None: table.to_csv(OUT / f'{name}.csv', index=False)
        print(f'{name}: written')


if __name__ == '__main__':
    main()
    main_thesis()
