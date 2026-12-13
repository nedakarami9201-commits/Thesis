"""Figures for Chapter 4 (Spheractor) from the npz outputs of run_sph.py.
Run in an environment with numpy/matplotlib; uses the claude-science figure helpers when loaded
(apply_figure_style, panel_letter, render_check) and falls back to plain matplotlib otherwise."""
import os
import sys
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm, Normalize
from matplotlib.patches import Circle, Rectangle, Polygon
import matplotlib.cm as cm

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import geom  # noqa: E402

CASES = os.path.join(HERE, 'cases')
FIGS = os.path.join(HERE, 'figs')
os.makedirs(FIGS, exist_ok=True)
FW = 6.0
FLUID, WALL, ORG, FLOW = '#dbe9f6', '#4a4a4a', '#c0392b', '#1f5fa8'
DES = ('sph', 'same', 'linear')
DLAB_ = dict(sph='Spheractor (Ø 1 in, Ø 2 out)', same='Offset, equal Ø 1', linear='Commercial (same height, Ø 1)',
            control='Static control (lid)')
DSHORT = dict(sph='Spheractor', same='Offset, equal Ø', linear='Commercial', control='Static control (lid)')
DCOL = dict(sph='#c0392b', same='#2c7fb8', linear='#7f7f7f', control='black')
Q_ULMIN = np.array([0.1, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0])
A_IN = np.pi * 0.5e-3 ** 2
VELS = Q_ULMIN * 1e-9 / 60 / A_IN
Q_OF = lambda v: v * A_IN * 60e9
C_HYP = 0.02
ZC = geom.SPH_C[2]
BP = geom.bottom_profile(400)

try:
    apply_figure_style  # noqa: F821  (defined when the helpers were loaded in the calling cell)
except NameError:
    def apply_figure_style(**k):
        pass

    def panel_letter(ax, L, dx=-0.18, dy=1.02, **k):
        ax.text(dx, dy, L, transform=ax.transAxes, fontweight='bold', fontsize=10, va='bottom')

    def render_check(*a, **k):
        return {}


def tag(design, d):
    return f'{design}_d{int(round(d * 1000))}'


def vlab(v):
    return f'{Q_OF(v):g} µL/min'


def wall_r(z):
    return geom.wall_radius(z) if z > geom.Z_JOIN else float(np.interp(z, BP[::-1, 1], BP[::-1, 0]))


def well_outline():
    right = np.vstack([[geom.R_TOP, geom.Z_TOP], BP])
    left = right[::-1].copy(); left[:, 0] *= -1
    return np.vstack([left, right])


def outline(ax, design, lw=0.8, color=WALL):
    ol = well_outline()
    ax.plot(ol[:, 0], ol[:, 1], color=color, lw=lw)
    if design != 'control':
        P = geom.PORTS[design]
        for y0, y1, zc, r in ((wall_r(P['zin']), geom.Y_IN, P['zin'], P['rin']),
                              (geom.Y_OUT, -wall_r(P['zout']), P['zout'], P['rout'])):
            ax.plot([y0, y1], [zc + r] * 2, color=color, lw=lw); ax.plot([y0, y1], [zc - r] * 2, color=color, lw=lw)


def load_flow(design, d):
    return np.load(os.path.join(CASES, f'flow_{tag(design, d)}.npz'))


def load_o2(design, d, v=None):
    f = f'o2_{tag(design, d)}' + ('' if v is None else f'_v{v:.2e}') + '.npz'
    return np.load(os.path.join(CASES, f))


def save(fig, name, csv=None):
    path = os.path.join(FIGS, name + '.png')
    fig.savefig(path)
    rc = render_check(fig, final_width_in=FW, min_pt=7)
    plt.close(fig)
    if csv is not None:
        csv.to_csv(os.path.join(FIGS, name + '.csv'), index=False)
    print(name, rc)
    return path


# ------------------------------------------------------------------ flow and shear
def fig_flow():
    """Normalised speed and streamlines on the symmetry plane, whole well and close-up."""
    fig, axs = plt.subplots(2, 3, figsize=(FW, 3.7), constrained_layout=True,
                            gridspec_kw=dict(height_ratios=[1.0, 1.0]))
    norm = LogNorm(1e-4, 2)
    rows = []
    for j, design in enumerate(DES):
        z = load_flow(design, 0.5)
        y, zz, U = z['slice_y'], z['slice_z'], z['slice_U'] / float(z['v_ref'])
        spd = np.hypot(U[1], U[2])
        for i, zoom in enumerate((False, True)):
            ax = axs[i, j]
            im = ax.pcolormesh(y, zz, np.ma.masked_invalid(spd), norm=norm, cmap='viridis', shading='auto',
                               rasterized=True)
            ax.streamplot(y, zz, np.nan_to_num(U[1]), np.nan_to_num(U[2]), color='white', linewidth=0.45,
                          density=(1.4 if zoom else 1.0), arrowsize=0.5)
            ax.add_patch(Circle((0, ZC), 0.25, fc=ORG, ec='none', zorder=5))
            outline(ax, design)
            ax.set_aspect('equal')
            if zoom:
                ax.set_xlim(-1.5, 1.5); ax.set_ylim(geom.Z_BOT - 0.05, -0.6)
                ax.set_xlabel('y (mm)')
            else:
                ax.set_xlim(-7.5, 7.5); ax.set_ylim(geom.Z_BOT - 0.1, geom.Z_TOP + 0.1)
                ax.set_title(DSHORT[design], loc='left')
                ax.set_xticks([-5, 0, 5])
            if j == 0:
                ax.set_ylabel('z (mm)')
            panel_letter(ax, 'abcdef'[i * 3 + j], dx=-0.22 if j == 0 else -0.12)
        # speed near the spheroid: mean |u|/u_in in a 0.25 mm shell (from the slice)
        Y, Z = np.meshgrid(y, zz)
        r = np.hypot(Y, Z - ZC)
        shell = (r > 0.26) & (r < 0.5) & np.isfinite(spd)
        rows.append(dict(design=design, d_mm=0.5, speed_shell_over_uin=float(np.nanmean(spd[shell])),
                         flux_in=float(z['flux_in']), flux_out=float(z['flux_out']),
                         dp_Pa_at_v1e5=float(z['dp'])))
    fig.colorbar(im, ax=axs, shrink=0.8, label='|u| / ū$_{in}$ (in-plane)')
    return save(fig, 'fig_sph_flow', pd.DataFrame(rows))


def shear_stats():
    rows = []
    for design in DES:
        for d in (0.5, 1.0):
            z = load_flow(design, d)
            tau, a = z['shear_tau'], z['shear_area']
            vref = float(z['v_ref'])
            for v in VELS:
                s = v / vref
                rows.append(dict(design=design, d_mm=d, v_in=v, tau_max=tau.max() * s, tau_mean=(tau * a).sum() / a.sum() * s,
                                 tau_min=tau.min() * s))
    return pd.DataFrame(rows)


def fig_shear():
    df = shear_stats()
    fig = plt.figure(figsize=(FW, 2.6), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.25, 1, 1])
    # (a) map on the spheroid surface, Spheractor 0.5 mm at 1e-5
    ax = fig.add_subplot(gs[0])
    z = load_flow('sph', 0.5)
    c = z['shear_cen'] * 1e3 - np.array(geom.SPH_C)[:, None]
    th = np.degrees(np.arccos(np.clip(c[2] / np.linalg.norm(c, axis=0), -1, 1)))     # 0 = top
    ph = np.degrees(np.arctan2(c[0], c[1]))                                             # 0 = towards inlet (+y)
    sc = ax.scatter(ph, th, c=z['shear_tau'] * 1e9 * VELS[-1] / float(z['v_ref']), s=4, cmap='inferno', linewidths=0, rasterized=True)
    ax.set_xlim(0, 180); ax.set_ylim(180, 0)
    ax.set_xticks([0, 90, 180]); ax.set_xticklabels(['inlet\nside', '90', 'outlet\nside'])
    ax.set_yticks([0, 90, 180]); ax.set_yticklabels(['top', '90', 'bottom'])
    ax.set_xlabel('azimuth (°)'); ax.set_ylabel('polar angle (°)')
    fig.colorbar(sc, ax=ax, label='τ (nPa) at 10 µL/min', shrink=0.9)
    ax.set_title('Spheractor, Ø 0.5 mm', loc='left'); panel_letter(ax, 'a', dx=-0.32)
    for k, (col, lab, L) in enumerate((('tau_max', 'maximum τ (Pa)', 'b'), ('tau_mean', 'mean τ (Pa)', 'c'))):
        ax = fig.add_subplot(gs[k + 1])
        for design in ('same', 'linear', 'sph'):
            for d, ls in ((0.5, '-'), (1.0, '--')):
                q = df[(df.design == design) & (df.d_mm == d)]
                if design == 'same':
                    ax.plot(Q_OF(q.v_in), q[col], ls='none', marker='s', ms=4.5, mfc='none', mec=DCOL[design], mew=0.8)
                else:
                    ax.plot(Q_OF(q.v_in), q[col], ls=ls, color=DCOL[design], marker='o', ms=2.5, lw=1)
        ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('flow rate (µL/min)'); ax.set_ylabel(lab)
        panel_letter(ax, L, dx=-0.3)
    from matplotlib.lines import Line2D
    h = [Line2D([], [], color=DCOL['sph'], lw=1.2, marker='o', ms=2.5),
         Line2D([], [], color=DCOL['same'], ls='none', marker='s', ms=4.5, mfc='none'),
         Line2D([], [], color=DCOL['linear'], lw=1.2, marker='o', ms=2.5)] + [Line2D([], [], color='k', ls=ls, lw=1) for ls in ('-', '--')]
    fig.legend(h, [DSHORT[x] for x in DES] + ['Ø 0.5 mm', 'Ø 1 mm'], loc='outside lower center', ncol=5, fontsize=7)
    return save(fig, 'fig_sph_shear', df)


# ------------------------------------------------------------------ fluid age (bypass)
def age_at_spheroid(design, d, ages):
    """Mean age over the mesh vertices on the spheroid surface (from the stored mesh)."""
    mz = np.load(os.path.join(HERE, 'meshes', f'{tag(design, d)}_mesh.npz'))
    t = mz['t']
    surf = np.intersect1d(np.unique(t[:, mz['org']]), np.unique(t[:, mz['fluid']]))
    return ages[:, surf].mean(1)


def fig_age(q_show=10.0):
    from scipy.interpolate import griddata
    fig = plt.figure(figsize=(FW, 3.2), constrained_layout=True)
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 1, 1.3])
    rows = []
    for design in DES:
        for d in (0.5, 1.0):
            z = load_flow(design, d)
            a_s = age_at_spheroid(design, d, z['ages'])
            vol = json.loads(str(z['info']))['vol_fluid'] * 2e-9
            for v, a in zip(z['vels'], a_s):
                rows.append(dict(design=design, d_mm=d, q_ul_min=Q_OF(v), v_in=v, age_spheroid_h=a / 3600,
                                 V_over_Q_h=vol / (v * A_IN) / 3600))
    df = pd.DataFrame(rows)
    norm = LogNorm(0.02, 20)
    for j, design in enumerate(DES):
        ax = fig.add_subplot(gs[j])
        z = load_flow(design, 0.5)
        k = int(np.argmin(np.abs(Q_OF(z['vels']) - q_show)))
        mz = np.load(os.path.join(HERE, 'meshes', f'{tag(design, 0.5)}_mesh.npz'))
        p = mz['p'] * 1e3
        on = np.abs(p[0]) < 1e-6
        y, zz = z['slice_y'], z['slice_z']
        Y, Z = np.meshgrid(y, zz)
        A = griddata((p[1, on], p[2, on]), z['ages'][k][on] / 3600, (Y, Z), method='linear')
        A[~np.isfinite(z['slice_U'][1])] = np.nan
        im = ax.pcolormesh(y, zz, np.ma.masked_invalid(A), norm=norm, cmap='cividis_r', shading='auto', rasterized=True)
        ax.add_patch(Circle((0, ZC), 0.25, fc=ORG, ec='none', zorder=5))
        outline(ax, design)
        ax.set_aspect('equal'); ax.set_xlim(-4.5, 4.5); ax.set_ylim(geom.Z_BOT - 0.1, geom.Z_TOP + 0.1)
        ax.set_xticks([-4, 0, 4]); ax.set_xlabel('y (mm)')
        if j == 0:
            ax.set_ylabel('z (mm)')
        ax.set_title(DSHORT[design], loc='left', fontsize=8)
        panel_letter(ax, 'abc'[j], dx=-0.3 if j == 0 else -0.15)
    fig.colorbar(im, ax=fig.axes[:3], location='bottom', shrink=0.8, label=f'mean age of the medium (h) at {q_show:g} µL/min')
    ax = fig.add_subplot(gs[3])
    for design in ('same', 'linear', 'sph'):
        for d, ls in ((0.5, '-'), (1.0, '--')):
            q = df[(df.design == design) & (df.d_mm == d)]
            if design == 'same':
                ax.plot(q.q_ul_min, q.age_spheroid_h, ls='none', marker='s', ms=4.5, mfc='none', mec=DCOL[design],
                        mew=0.8, label=DSHORT[design] if d == 0.5 else None)
            else:
                ax.plot(q.q_ul_min, q.age_spheroid_h, ls=ls, color=DCOL[design], marker='o', ms=2.5, lw=1,
                        label=DSHORT[design] if d == 0.5 else None)
    q = df[(df.design == 'sph') & (df.d_mm == 0.5)]
    ax.plot(q.q_ul_min, q.V_over_Q_h, color='k', lw=0.8, ls=':', label='well volume / flow')
    ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('flow rate (µL/min)'); ax.set_ylabel('age at spheroid surface (h)')
    ax.legend(fontsize=7, loc='upper center', bbox_to_anchor=(0.45, -0.3), ncol=2, handlelength=1.2, columnspacing=0.8); panel_letter(ax, 'd', dx=-0.42)
    return save(fig, 'fig_sph_age', df)


# ------------------------------------------------------------------ oxygen, single well
def fig_oxygen_fields(qs=(0.1, 1.0, 10.0)):
    cols = [('control', None)] + [('sph', q * 1e-9 / 60 / A_IN) for q in qs]
    fig, axs = plt.subplots(2, 4, figsize=(FW, 3.5), constrained_layout=True)
    rows = []
    for i, d in enumerate((0.5, 1.0)):
        for j, (design, v) in enumerate(cols):
            o = load_o2(design, d, v)
            ax = axs[i, j]
            im = ax.pcolormesh(o['slice_y'], o['slice_z'], np.ma.masked_invalid(o['slice_c']), cmap='magma',
                               vmin=0, vmax=0.2, shading='auto', rasterized=True)
            Y, Z = np.meshgrid(o['slice_y'], o['slice_z'])
            ax.contour(Y, Z, np.nan_to_num(o['slice_c'], nan=1), levels=[C_HYP], colors='cyan', linewidths=0.8)
            outline(ax, design, color='0.3', lw=0.6)
            ax.set_aspect('equal'); ax.set_xlim(-4.2, 4.2); ax.set_ylim(geom.Z_BOT - 0.1, geom.Z_TOP + 0.1)
            ax.set_xticks([-3, 0, 3])
            if i == 0:
                ax.set_title('Static control\n(lid)' if design == 'control' else 'Spheractor\n' + vlab(v), loc='left', fontsize=8)
            if j == 0:
                ax.set_ylabel(f'Ø {d:g} mm\nz (mm)')
            if i == 1:
                ax.set_xlabel('y (mm)')
            panel_letter(ax, 'abcdefgh'[i * 4 + j], dx=-0.32 if j == 0 else -0.18)
            rows.append(dict(design=design, d_mm=d, q_ul_min=(np.nan if v is None else Q_OF(v)), c_centre_12h=o['ts'][-1, 1],
                             c_min_12h=o['ts'][-1, 2], c_mean_org_12h=o['ts'][-1, 3], hypoxic_fraction_12h=o['ts'][-1, 4]))
    fig.colorbar(im, ax=axs, shrink=0.75, label='O$_2$ (mol/m$^3$) after 12 h')
    return save(fig, 'fig_sph_oxygen_fields', pd.DataFrame(rows))


def fig_oxygen_time_profiles():
    fig, axs = plt.subplots(2, 3, figsize=(FW, 4.4), constrained_layout=True)
    cmap = plt.get_cmap('viridis')
    rows = []
    for i, d in enumerate((0.5, 1.0)):
        series = [('control', None, 'black', 'static control (lid)')] + \
                 [('sph', v, cmap(k / (len(VELS) - 0.5)), vlab(v)) for k, v in enumerate(VELS)]
        for design, v, col, lab in series:
            o = load_o2(design, d, v)
            ts = o['ts']
            ls = '--' if design == 'control' else '-'
            axs[i, 0].plot(ts[:, 0] / 3600, ts[:, 1], color=col, lw=1.1, ls=ls, label=lab)
            axs[i, 1].plot(o['prof_s'], o['prof_y'], color=col, lw=1.1, ls=ls)
            axs[i, 2].plot(o['prof_s'], o['prof_z'], color=col, lw=1.1, ls=ls)
            for t_, c_ in zip(ts[:, 0], ts[:, 1]):
                rows.append(dict(design=design, d_mm=d, q_ul_min=(np.nan if v is None else Q_OF(v)), t_h=t_ / 3600, c_centre=c_))
        for k in range(3):
            ax = axs[i, k]
            ax.axhline(C_HYP, color='0.5', lw=0.6, ls=':')
            if k:
                ax.axvspan(-d / 2, d / 2, color='0.92', zorder=0)
            ax.set_ylim(0, 0.205)
        axs[i, 0].set_ylabel(f'Ø {d:g} mm\nO$_2$ (mol/m$^3$)')
    axs[0, 0].set_title('Centre, over 12 h', loc='left', fontsize=8)
    axs[0, 1].set_title('Inlet-outlet axis, 12 h', loc='left', fontsize=8)
    axs[0, 2].set_title('Vertical axis, 12 h', loc='left', fontsize=8)
    axs[1, 0].set_xlabel('time (h)'); axs[1, 1].set_xlabel('y from centre (mm)'); axs[1, 2].set_xlabel('z from centre (mm)')
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='outside lower center', ncol=4, fontsize=7, title='Spheractor flow rate', title_fontsize=7)
    for k, ax in enumerate(axs.flat):
        panel_letter(ax, 'abcdef'[k], dx=-0.3 if k % 3 == 0 else -0.2)
    return save(fig, 'fig_sph_oxygen_time_profiles', pd.DataFrame(rows))


def fig_config():
    """Bypass test: oxygen and hypoxia at 12 h versus flow rate for the three port designs."""
    rows = []
    for design in DES:
        for d in (0.5, 1.0):
            for v in VELS:
                o = load_o2(design, d, v)
                rows.append(dict(design=design, d_mm=d, q_ul_min=Q_OF(v), c_centre=o['ts'][-1, 1], c_mean=o['ts'][-1, 3],
                                 hyp=o['ts'][-1, 4]))
    for name in ('control', 'controlsealed', 'controlopen'):
        for d in (0.5, 1.0):
            o = load_o2(name, d)
            rows.append(dict(design=name, d_mm=d, q_ul_min=np.nan, c_centre=o['ts'][-1, 1], c_mean=o['ts'][-1, 3],
                             hyp=o['ts'][-1, 4]))
    df = pd.DataFrame(rows)
    fig, axs = plt.subplots(1, 3, figsize=(FW, 2.6), constrained_layout=True)
    for k, (d, col, lab) in enumerate(((0.5, 'c_centre', 'centre O$_2$ at 12 h (mol/m$^3$)'),
                                       (1.0, 'c_centre', 'centre O$_2$ at 12 h (mol/m$^3$)'),
                                       (1.0, 'hyp', 'hypoxic fraction at 12 h'))):
        ax = axs[k]
        for design in ('same', 'linear', 'sph'):
            q = df[(df.design == design) & (df.d_mm == d)]
            if design == 'same':
                ax.plot(q.q_ul_min, q[col], ls='none', marker='s', ms=5, mfc='none', mec=DCOL[design], mew=0.8,
                        label=DSHORT[design])
            else:
                ax.plot(q.q_ul_min, q[col], color=DCOL[design], marker='o', ms=3, lw=1.1, label=DSHORT[design])
        qc = df[(df.design == 'control') & (df.d_mm == d)]
        ax.axhline(float(qc[col].iloc[0]), color='k', ls='--', lw=0.9, label='static control (lid)')
        ax.set_xscale('log'); ax.set_xlabel('flow rate (µL/min)'); ax.set_ylabel(lab)
        lo, hi = ax.get_ylim(); ax.set_ylim(min(lo, float(qc[col].iloc[0]) - 0.05 * (hi - lo)), hi)
        ax.set_title(f'Ø {d:g} mm', loc='left', fontsize=8)
        panel_letter(ax, 'abc'[k], dx=-0.3)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='outside lower center', ncol=4, fontsize=7)
    return save(fig, 'fig_sph_config', df)


# ------------------------------------------------------------------ chains
CHAIN_Q = (1.0, 10.0)


def load_chain(design, d, q):
    v = q * 1e-9 / 60 / A_IN
    return np.load(os.path.join(CASES, f'chain_{tag(design, d)}_v{v:.0e}.npz'))


def fig_chain_profiles(q=10.0):
    fig, axs = plt.subplots(3, 2, figsize=(FW, 5.6), constrained_layout=True, sharex='col', sharey='col')
    cmap = plt.get_cmap('plasma')
    rows = []
    for i, design in enumerate(DES):
        for j, d in enumerate((0.5, 1.0)):
            ch = load_chain(design, d, q)
            ax = axs[i, j]
            for k in range(8):
                ax.plot(ch['prof_s'], ch['prof_y'][k], color=cmap(k / 8.5), lw=1, label=f'well {k + 1}')
                rows += [dict(design=design, d_mm=d, q_ul_min=q, well=k + 1, s_mm=s_, c=c_) for s_, c_ in zip(ch['prof_s'], ch['prof_y'][k])]
            ax.axvspan(-d / 2, d / 2, color='0.92', zorder=0)
            ax.axhline(C_HYP, color='0.5', lw=0.6, ls=':')
            if j == 0:
                ax.set_ylabel(f'{DSHORT[design]}\nO$_2$ (mol/m$^3$)')
            if i == 0:
                ax.set_title(f'Ø {d:g} mm, {q:g} µL/min', loc='left', fontsize=8)
            if i == 2:
                ax.set_xlabel('y from spheroid centre (mm)')
            panel_letter(ax, 'abcdef'[i * 2 + j], dx=-0.25 if j == 0 else -0.15)
    h, l = axs[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc='outside lower center', ncol=8, fontsize=7)
    return save(fig, 'fig_sph_eightwell_profiles', pd.DataFrame(rows))


def fig_chain_summary():
    fig, axs = plt.subplots(1, 3, figsize=(FW, 2.8), constrained_layout=True)
    rows = []
    for design in ('same', 'linear', 'sph'):
        for q, ls in zip(CHAIN_Q, ('--', '-')):
            for j, d in enumerate((0.5, 1.0)):
                try:
                    ch = load_chain(design, d, q)
                except FileNotFoundError:
                    continue
                cen, cin = ch['ts'][:, -1, 1], ch['c_in'][:, -1]
                sty = (dict(ls='none', marker='s', ms=4.5, mfc='none', mec=DCOL[design], mew=0.8) if design == 'same'
                       else dict(ls=ls, color=DCOL[design], marker='o', ms=2.5, lw=1))
                axs[j].plot(np.arange(1, 9), cen, label=f'{DSHORT[design]}, {q:g} µL/min' if j == 0 else None, **sty)
                if d == 1.0:
                    axs[2].plot(np.arange(1, 9), cin, **sty)
                for k in range(8):
                    rows.append(dict(design=design, d_mm=d, q_ul_min=q, well=k + 1, c_centre_12h=cen[k], c_inlet_12h=cin[k],
                                     hyp_frac_12h=ch['ts'][k, -1, 4]))
    for j, d in enumerate((0.5, 1.0)):
        axs[j].set_title(f'Centre, Ø {d:g} mm', loc='left', fontsize=8)
        axs[j].set_ylabel('O$_2$ at 12 h (mol/m$^3$)')
        axs[j].axhline(C_HYP, color='0.5', lw=0.6, ls=':')
    axs[2].set_title('Inflow to each well', loc='left', fontsize=8); axs[2].set_ylabel('O$_2$ at 12 h (mol/m$^3$)')
    for k, ax in enumerate(axs):
        ax.set_xlabel('well number'); ax.set_xticks(range(1, 9)); panel_letter(ax, 'abc'[k], dx=-0.3)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, loc='outside lower center', ncol=3, fontsize=7)
    return save(fig, 'fig_sph_eightwell_summary', pd.DataFrame(rows))


def fig_verification():
    fig, axs = plt.subplots(1, 3, figsize=(FW, 2.3), constrained_layout=True)
    z = load_flow('sph', 0.5)
    x = z['inlet_x'] / 0.5
    axs[0].plot(x, -z['inlet_u'] / float(z['v_ref']), 'o', ms=3, color=DCOL['sph'], label='simulation')
    xx = np.linspace(0, 1, 100); axs[0].plot(xx, 2 * (1 - xx ** 2), 'k-', lw=0.8, label='Poiseuille')
    axs[0].set_xlabel('r / R (inlet tube)'); axs[0].set_ylabel('u / ū$_{in}$'); axs[0].legend(fontsize=7)
    vz = np.load(os.path.join(CASES, 'verify_o2.npz'))
    for lab, col in (('coarse', '#9ecae1'), ('medium', '#4292c6'), ('fine', '#08519c')):
        axs[1].plot(vz[f'{lab}_r'], vz[f'{lab}_num'], color=col, lw=1, label=lab)
    axs[1].plot(vz['fine_r'], vz['fine_ana'], 'k:', lw=1, label='analytical')
    axs[1].axvspan(0, 0.25, color='0.92', zorder=0)
    axs[1].set_xlabel('r (mm)'); axs[1].set_ylabel('O$_2$ (mol/m$^3$)'); axs[1].legend(fontsize=7, loc='lower right')
    errs = [float(vz[f'{l}_err']) * 100 for l in ('coarse', 'medium', 'fine')]
    nv = [int(vz[f'{l}_nvert']) for l in ('coarse', 'medium', 'fine')]
    axs[2].plot(nv, errs, 'o-', color='k', ms=3, lw=1)
    axs[2].set_xscale('log'); axs[2].set_yscale('log'); axs[2].set_xlabel('mesh nodes'); axs[2].set_ylabel('max. error (% of $c_0$)')
    for k, ax in enumerate(axs):
        panel_letter(ax, 'abc'[k], dx=-0.3)
    df = pd.DataFrame(dict(mesh=['coarse', 'medium', 'fine'], nodes=nv, max_err_pct_c0=errs))
    return save(fig, 'fig_sph_verification', df)


if __name__ == '__main__':
    apply_figure_style(sizes=(9, 8, 7))
    for f in sys.argv[1:]:
        globals()[f]()


# ------------------------------------------------------------------ geometry (drawn from the CAD dimensions)
def _dim(ax, p0, p1, text, off=(0, 0), side='h'):
    ax.annotate('', p0, p1, arrowprops=dict(arrowstyle='<->', lw=0.6, shrinkA=0, shrinkB=0))
    ax.text((p0[0] + p1[0]) / 2 + off[0], (p0[1] + p1[1]) / 2 + off[1], text, ha='center', va='center', fontsize=7,
            rotation=90 if side == 'v' else 0, bbox=dict(fc='white', ec='none', pad=0.3, alpha=0.85))


def _diam(ax, y, zc, r, label):
    ax.annotate('', (y, zc - r), (y, zc + r), arrowprops=dict(arrowstyle='<->', lw=0.6, shrinkA=0, shrinkB=0), zorder=6)
    ax.text(y, zc + r + 0.5, label, ha='center', va='center', fontsize=7)


def _draw_well(ax, design, title):
    ol = well_outline()
    ax.add_patch(Polygon(ol, closed=True, fc=FLUID, ec='none'))
    ax.plot(ol[:, 0], ol[:, 1], color=WALL, lw=1.0)
    if design != 'control':
        P = geom.PORTS[design]
        for y0, y1, zc, r in ((wall_r(P['zin']) - 0.05, geom.Y_IN, P['zin'], P['rin']),
                              (geom.Y_OUT, -wall_r(P['zout']) + 0.05, P['zout'], P['rout'])):
            ax.add_patch(Rectangle((y0, zc - r), y1 - y0, 2 * r, fc=FLUID, ec='none', zorder=3))
            ax.plot([y0, y1], [zc + r] * 2, color=WALL, lw=1.0, zorder=4); ax.plot([y0, y1], [zc - r] * 2, color=WALL, lw=1.0, zorder=4)
        ax.annotate('', (geom.Y_IN - 0.2, P['zin']), (geom.Y_IN + 1.7, P['zin']), arrowprops=dict(arrowstyle='-|>', color=FLOW, lw=1.2))
        ax.annotate('', (geom.Y_OUT - 1.7, P['zout']), (geom.Y_OUT + 0.2, P['zout']), arrowprops=dict(arrowstyle='-|>', color=FLOW, lw=1.2))
        ax.text(geom.Y_IN + 0.9, P['zin'] - 0.75, 'in', ha='center', va='top', fontsize=7, color=FLOW)
        ax.text(geom.Y_OUT - 0.9, P['zout'] - 0.6 - (P['rout'] - 0.5), 'out', ha='center', va='top', fontsize=7, color=FLOW)
        ax.plot([-geom.R_TOP, geom.R_TOP], [geom.Z_TOP] * 2, color=WALL, lw=2.4, solid_capstyle='butt')
        ax.text(0, geom.Z_TOP + 0.45, 'sealed lid', ha='center', fontsize=7, color=WALL)
        _diam(ax, 5.8, P['zin'], P['rin'], f"Ø {2 * P['rin']:g}")
        _diam(ax, -5.8, P['zout'], P['rout'], f"Ø {2 * P['rout']:g}")
        _dim(ax, (4.3, geom.Z_BOT), (4.3, P['zin']), f"{P['zin'] - geom.Z_BOT:.2f}", off=(0.55, 0), side='v')
        _dim(ax, (-1.8, P['zout']), (-1.8, geom.Z_TOP), '2', off=(0.35, 0), side='v')
    else:
        ax.plot([-geom.R_TOP - 0.4, geom.R_TOP + 0.4], [geom.Z_TOP + 0.7] * 2, color=WALL, lw=2.4, solid_capstyle='butt')
        ax.text(0, geom.Z_TOP + 1.15, 'plate lid (small air gap)', ha='center', fontsize=7, color=WALL)
        _dim(ax, (-geom.R_TOP, geom.Z_TOP - 0.6), (geom.R_TOP, geom.Z_TOP - 0.6), 'Ø 6.8')
        _dim(ax, (-geom.R_JOIN, 0.6), (geom.R_JOIN, 0.6), 'Ø 6.0', off=(0, 0.45))
        _dim(ax, (4.6, geom.Z_BOT), (4.6, geom.Z_TOP), '10.15', off=(0.6, 0), side='v')
        _dim(ax, (-1.6, geom.Z_BOT), (-1.6, ZC), '1.01', off=(-0.55, 0), side='v')
        ax.annotate('spheroid: Ø 0.5 (filled)\nor Ø 1 (dashed)', (-0.45, ZC + 0.1), (-8.7, 3.6), fontsize=7,
                    arrowprops=dict(arrowstyle='-', lw=0.5, color=ORG), color=ORG, va='center')
    ax.add_patch(Circle((0, ZC), 0.25, fc=ORG, ec='none', zorder=5))
    ax.add_patch(Circle((0, ZC), 0.5, fc='none', ec=ORG, lw=0.8, ls=(0, (2, 1.5)), zorder=5))
    ax.set_xlim(-9.0, 9.0); ax.set_ylim(-3.9, 9.4); ax.set_aspect('equal')
    ax.set_title(title, loc='left'); ax.set_xlabel('y (mm)'); ax.set_ylabel('z (mm)')


def fig_geometry():
    fig, axs = plt.subplots(2, 2, figsize=(FW, 5.4), constrained_layout=True)
    specs = [('control', 'Static U-bottom well (control)'), ('sph', 'Spheractor: Ø 1 in, Ø 2 out'),
             ('same', 'Offset ports, equal Ø 1'), ('linear', 'Commercial: same height, Ø 1')]
    for ax, (dsg, ttl), L in zip(axs.flat, specs, 'abcd'):
        _draw_well(ax, dsg, ttl); panel_letter(ax, L, dx=-0.16)
    return save(fig, 'fig_sph_geometry')


def _segs(design):
    wr5, wr0 = geom.wall_radius(5.0), wall_r(0.0)
    if design == 'sph':
        return [(wr5 - .1, 4.0, 7.0 - wr5 + .1, 2.0), (7.0, 4.5, 2.5, 1.0), (9.5, -0.5, 1.0, 6.0), (10.0, -0.5, 20 - wr0 - 10 + .1, 1.0)]
    if design == 'same':
        return [(wr5 - .1, 4.5, 9.5 - wr5 + .1, 1.0), (9.0, -0.5, 1.0, 6.0), (9.5, -0.5, 20 - wr0 - 9.5 + .1, 1.0)]
    return [(wr5 - .1, 4.5, 20 - 2 * wr5 + .2, 1.0)]


def _draw_chain(ax, design, nwell, lw=0.8, labels=True):
    rects = []
    P = geom.PORTS[design]
    for k in range(nwell - 1):
        rects += [(20 * k + a, b, c, d) for a, b, c, d in _segs(design)]
    wl = wall_r(P['zin']); rects.append((-wl - 5, P['zin'] - P['rin'], 5.1, 2 * P['rin']))
    XL = 20 * (nwell - 1); wo = geom.wall_radius(P['zout']); rects.append((XL + wo - .1, P['zout'] - P['rout'], 5.1, 2 * P['rout']))
    wp = lambda x0: np.c_[well_outline()[:, 0] + x0, well_outline()[:, 1]]
    for (a, b, c, d) in rects:
        ax.add_patch(Rectangle((a, b), c, d, fc=FLUID, ec=WALL, lw=2 * lw, zorder=1))
    for k in range(nwell):
        ax.add_patch(Polygon(wp(20 * k), closed=True, fc=FLUID, ec=WALL, lw=2 * lw, zorder=1))
    for (a, b, c, d) in rects:
        ax.add_patch(Rectangle((a, b), c, d, fc=FLUID, ec='none', zorder=2))
    for k in range(nwell):
        ax.add_patch(Polygon(wp(20 * k), closed=True, fc=FLUID, ec='none', zorder=2))
        ax.plot([20 * k - geom.R_TOP, 20 * k + geom.R_TOP], [geom.Z_TOP] * 2, color=WALL, lw=2 * lw, zorder=3)
        ax.add_patch(Circle((20 * k, ZC), 0.25, fc=ORG, ec='none', zorder=4))
        if labels:
            ax.text(20 * k, geom.Z_TOP + 1.2, f'{k + 1}', ha='center', fontsize=7)
    ax.annotate('', (-wl - 0.3, P['zin']), (-wl - 6.5, P['zin']), arrowprops=dict(arrowstyle='-|>', color=FLOW, lw=1.1), zorder=5)
    ax.annotate('', (XL + wo + 7.0, P['zout']), (XL + wo + 1.0, P['zout']), arrowprops=dict(arrowstyle='-|>', color=FLOW, lw=1.1), zorder=5)
    ax.set_aspect('equal')


def fig_eightwell_geometry():
    fig = plt.figure(figsize=(FW, 6.6), constrained_layout=True)
    gs = fig.add_gridspec(4, 1, height_ratios=[0.8, 1.25, 1.25, 1.25])
    ax = fig.add_subplot(gs[0]); _draw_chain(ax, 'sph', 8, lw=0.4)
    ax.set_xlim(-12, 160); ax.set_ylim(-4, 9.5); ax.set_yticks([0, 5])
    ax.set_xlabel('distance along the chain (mm)'); ax.set_ylabel('z (mm)')
    ax.set_title('Eight-well Spheractor chain (wells 1-8, 20 mm pitch, in series)', loc='left'); panel_letter(ax, 'a', dx=-0.07, dy=1.08)
    titles = dict(sph='Spheractor: Ø 2 outlet (z = 5) to Ø 1 inlet (z = 0) of the next well',
                  same='Offset ports, equal Ø 1: outlet at z = 5, inlet at z = 0',
                  linear='Commercial style: straight Ø 1 tube at z = 5')
    for i, (dsg, L) in enumerate(zip(DES, 'bcd')):
        ax = fig.add_subplot(gs[i + 1]); _draw_chain(ax, dsg, 2, labels=False)
        ax.text(0, geom.Z_TOP + 0.5, 'well k', ha='center', fontsize=7); ax.text(20, geom.Z_TOP + 0.5, 'well k+1', ha='center', fontsize=7)
        ax.annotate('', (0, -4.3), (20, -4.3), arrowprops=dict(arrowstyle='<->', lw=0.6, shrinkA=0, shrinkB=0))
        ax.text(10, -4.3, '20', ha='center', va='center', fontsize=7, bbox=dict(fc='white', ec='none', pad=0.3))
        if dsg == 'sph':
            ax.text(5.2, 6.6, 'Ø 2', ha='center', fontsize=7); ax.text(8.5, 6.1, 'Ø 1', ha='center', fontsize=7)
            ax.text(14, 1.0, 'Ø 1', ha='center', fontsize=7)
            ax.annotate('', (11.2, 0), (11.2, 5), arrowprops=dict(arrowstyle='<->', lw=0.6, shrinkA=0, shrinkB=0)); ax.text(12.0, 2.5, '5', ha='center', va='center', fontsize=7)
        elif dsg == 'same':
            ax.text(6.0, 6.1, 'Ø 1', ha='center', fontsize=7); ax.text(14, 1.0, 'Ø 1', ha='center', fontsize=7)
            ax.annotate('', (10.7, 0), (10.7, 5), arrowprops=dict(arrowstyle='<->', lw=0.6, shrinkA=0, shrinkB=0)); ax.text(11.5, 2.5, '5', ha='center', va='center', fontsize=7)
        else:
            ax.text(10, 6.1, 'Ø 1', ha='center', fontsize=7)
        ax.set_xlim(-12, 32); ax.set_ylim(-5.2, 9.2); ax.set_xlabel('distance along the chain (mm)'); ax.set_ylabel('z (mm)')
        ax.set_title(titles[dsg], loc='left'); panel_letter(ax, L, dx=-0.07, dy=1.04)
    return save(fig, 'fig_sph_eightwell_geometry')
