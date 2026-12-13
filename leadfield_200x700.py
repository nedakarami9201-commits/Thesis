"""
Lead-field analysis of the bifunctional MEA (thesis Chapter 3, Section 3.3.3).

Solves the stationary conduction problem  div(sigma grad phi) = 0  with a
cell-centred finite-volume method on a graded tensor grid, injecting a unit
current between two electrodes (Helmholtz reciprocity). The lead field is
L = E / I. From it:
    CV = std(|L|) / mean(|L|)            inside the organoid   (uniformity)
    S  = int_org |L|^2 dV / int_tot |L|^2 dV                    (sensitivity ratio)

Geometry (lengths in micrometres):
    well (medium) 4 mm x 4 mm x 1.5 mm, sigma = 1.5 S/m, insulating walls and top
    spherical organoid of diameter d resting on the substrate, sigma = 0.1 S/m
    two macroelectrodes 200 um (gap direction) x 700 um, long edges facing,
        inner edge-to-edge gap g
    one 30 um disc microelectrode at the centre (local mode)
    electrodes ideal conductors (no double layer); substrate insulating
Only the half-domain y >= 0 is solved (mirror symmetry about y = 0).

Run:
    python leadfield_200x700.py            # full sweep + verification + figures
    python leadfield_200x700.py --quick    # one case, to test the installation
Needs: numpy, scipy, pyamg, pandas, matplotlib   (pip install pyamg)
Outputs are written next to this script.
"""
import sys, time
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import pyamg
import pandas as pd

OUT = Path(__file__).resolve().parent
SIG_MED, SIG_ORG = 1.5, 0.1          # S/m (Table 3.2)
W_E, L_E = 200.0, 700.0              # macroelectrode width x length (um)
R_MICRO = 15.0                       # microelectrode radius (um)
DOM_XY, DOM_Z = 4000.0, 1500.0       # well size (um)
UM = 1e-6


# ----------------------------------------------------------------- grid
def make_axis(lo, hi, fine, hmax, growth=1.15):
    """Node positions from lo to hi. fine = [(a, b, h), ...]: spacing h inside
    [a, b]; outside, the spacing grows linearly with distance up to hmax."""
    def htarget(x):
        h = hmax
        for a, b, hf in fine:
            dist = max(a - x, 0.0, x - b)
            h = min(h, hf * (1 + (growth - 1) * dist / hf) if dist > 0 else hf)
        return h
    xs = [lo]
    while xs[-1] < hi - 1e-9:
        xs.append(xs[-1] + htarget(xs[-1]))
    xs = np.array(xs)
    return lo + (xs - lo) * (hi - lo) / (xs[-1] - lo)


def overlap(a0, a1, b0, b1):
    return np.clip(np.minimum(a1, b1) - np.maximum(a0, b0), 0, None)


# ----------------------------------------------------------------- model
class Model:
    def __init__(self, xn, yn, zn, d_org, sig_org=SIG_ORG, sig_med=SIG_MED):
        self.xn, self.yn, self.zn = xn, yn, zn
        self.xc, self.yc, self.zc = [(n[1:] + n[:-1]) / 2 for n in (xn, yn, zn)]
        self.dx, self.dy, self.dz = [np.diff(n) for n in (xn, yn, zn)]
        self.shape = (len(self.dx), len(self.dy), len(self.dz))
        self.N = int(np.prod(self.shape))
        r = d_org / 2
        # organoid volume fraction per cell (3x3x3 sub-samples), centre at (0, 0, r)
        f = np.zeros(self.shape)
        ix = np.where((xn[1:] > -r) & (xn[:-1] < r))[0]
        iy = np.where(yn[:-1] < r)[0]
        iz = np.where(zn[:-1] < 2 * r)[0]
        s = (np.arange(3) + 0.5) / 3
        X = xn[ix][:, None] + self.dx[ix][:, None] * s
        Y = yn[iy][:, None] + self.dy[iy][:, None] * s
        Zs = zn[iz][:, None] + self.dz[iz][:, None] * s
        R2 = (X[:, None, None, :, None, None] ** 2 + Y[None, :, None, None, :, None] ** 2
              + (Zs[None, None, :, None, None, :] - r) ** 2)
        f[np.ix_(ix, iy, iz)] = (R2 <= r * r).mean(axis=(3, 4, 5))
        self.f = f
        self.sig = f * sig_org + (1 - f) * sig_med
        self.vol = (self.dx[:, None, None] * self.dy[None, :, None] * self.dz[None, None, :]) * UM ** 3

    def idx(self):
        return np.arange(self.N).reshape(self.shape, order='F')

    def assemble(self, electrodes):
        """electrodes = [(coverage of each bottom face, potential V), ...]"""
        I = self.idx(); s = self.sig
        rows, cols, vals = [], [], []
        diag = np.zeros(self.shape)
        for ax, dd in ((0, self.dx), (1, self.dy), (2, self.dz)):
            sl0 = [slice(None)] * 3; sl1 = [slice(None)] * 3
            sl0[ax] = slice(0, -1); sl1[ax] = slice(1, None)
            sl0, sl1 = tuple(sl0), tuple(sl1)
            shp = [1, 1, 1]; shp[ax] = -1
            h0 = (dd[:-1] * UM).reshape(shp); h1 = (dd[1:] * UM).reshape(shp)
            if ax == 0:
                A = (self.dy[:, None] * self.dz[None, :] * UM * UM)[None, :, :]
            elif ax == 1:
                A = (self.dx[:, None] * self.dz[None, :] * UM * UM)[:, None, :]
            else:
                A = (self.dx[:, None] * self.dy[None, :] * UM * UM)[:, :, None]
            G = np.broadcast_to(A / (h0 / (2 * s[sl0]) + h1 / (2 * s[sl1])), s[sl0].shape)
            a = I[sl0].ravel(order='F'); b = I[sl1].ravel(order='F'); g = G.ravel(order='F')
            rows += [a, b]; cols += [b, a]; vals += [-g, -g]
            diag[sl0] += G; diag[sl1] += G
        rhs = np.zeros(self.shape); self.Ge = []
        Az = self.dx[:, None] * self.dy[None, :] * UM * UM
        for cov, V in electrodes:
            Ge = Az * cov / ((self.dz[0] * UM) / (2 * s[:, :, 0]))
            diag[:, :, 0] += Ge; rhs[:, :, 0] += Ge * V; self.Ge.append((Ge, V))
        rows.append(I.ravel(order='F')); cols.append(I.ravel(order='F')); vals.append(diag.ravel(order='F'))
        A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(self.N, self.N))
        return A, rhs.ravel(order='F')

    def solve(self, electrodes, tol=1e-10):
        A, b = self.assemble(electrodes)
        ml = pyamg.smoothed_aggregation_solver(A, symmetry='symmetric')
        res = []
        phi = ml.solve(b, tol=tol, accel='cg', maxiter=500, residuals=res).reshape(self.shape, order='F')
        GeA, VA = self.Ge[0]; GeB, VB = self.Ge[1]
        I_in = np.sum(GeA * (VA - phi[:, :, 0]))
        I_out = np.sum(GeB * (phi[:, :, 0] - VB))
        return phi, I_in, I_out, len(res)

    def efield(self, phi):
        comps = []
        for ax, c in ((0, self.xc), (1, self.yc), (2, self.zc)):
            shp = [1, 1, 1]; shp[ax] = -1
            g = np.diff(phi, axis=ax) / (np.diff(c) * UM).reshape(shp)
            pad = [(0, 0)] * 3; pad[ax] = (1, 1)
            gf = np.pad(g, pad)                       # insulating faces: zero gradient
            if ax == 2:                               # electrode faces at z = 0
                for Ge, V in self.Ge:
                    m = Ge > 0
                    gb = np.zeros(self.shape[:2])
                    gb[m] = (phi[:, :, 0][m] - V) / (self.dz[0] * UM / 2)
                    gf[:, :, 0] = np.where(m, gb, gf[:, :, 0])
            sl0 = [slice(None)] * 3; sl1 = [slice(None)] * 3
            sl0[ax] = slice(0, -1); sl1[ax] = slice(1, None)
            comps.append(-(gf[tuple(sl0)] + gf[tuple(sl1)]) / 2)
        return comps

    def metrics(self, phi, I):
        Ex, Ey, Ez = self.efield(phi)
        Lm = np.sqrt(Ex ** 2 + Ey ** 2 + Ez ** 2) / abs(I)
        w = self.vol * self.f
        mean = np.sum(w * Lm) / np.sum(w)
        std = np.sqrt(np.sum(w * (Lm - mean) ** 2) / np.sum(w))
        S = np.sum(w * Lm ** 2) / np.sum(self.vol * Lm ** 2)
        return dict(CV=std / mean, S=S), Lm


def rect_cov(m, x0, x1, y0, y1):
    ox = overlap(m.xn[:-1], m.xn[1:], x0, x1) / m.dx
    oy = overlap(m.yn[:-1], m.yn[1:], y0, y1) / m.dy
    return ox[:, None] * oy[None, :]


def disc_cov(m, R, n=12):
    s = (np.arange(n) + 0.5) / n
    X = m.xn[:-1, None] + m.dx[:, None] * s
    Y = m.yn[:-1, None] + m.dy[:, None] * s
    return ((X[:, None, :, None] ** 2 + Y[None, :, None, :] ** 2) <= R * R).mean(axis=(2, 3))


def build(d, gap, mode, hf=None, hmicro=3.0, hmax=60.0, dom=DOM_XY):
    """mode 'global': macro-macro; 'local': central micro - right macro."""
    r = d / 2
    hf = hf or (10.0 if d <= 500 else 15.0)
    xe = [(-gap / 2 - W_E, -gap / 2), (gap / 2, gap / 2 + W_E)]
    fx = [(-r - 40, r + 40, hf)] + [(a - 30, b + 30, hf) for a, b in xe]
    fy = [(0, max(L_E / 2, r) + 40, hf)]
    fz = [(0, d + 40, hf), (0, 20, hf / 2)]
    if mode == 'local':
        fx.append((-30, 30, hmicro)); fy.append((0, 30, hmicro)); fz.append((0, 15, hmicro))
    xn = make_axis(-dom / 2, dom / 2, fx, hmax)
    yn = make_axis(0, dom / 2, fy, hmax)
    zn = make_axis(0, DOM_Z, fz, hmax)
    m = Model(xn, yn, zn, d)
    B = rect_cov(m, *xe[1], 0, L_E / 2)
    A = rect_cov(m, *xe[0], 0, L_E / 2) if mode == 'global' else disc_cov(m, R_MICRO)
    return m, [(A, 1.0), (B, 0.0)]


# ----------------------------------------------------------------- verification
def disc_resistance(h, Ldom=1500.0):
    """30 um disc on an insulating plane, far boundaries grounded; R vs 1/(4 sigma a)."""
    xn = make_axis(-Ldom, Ldom, [(-25, 25, h)], 80.0, 1.12)
    yn = make_axis(0, Ldom, [(0, 25, h)], 80.0, 1.12)
    zn = make_axis(0, Ldom, [(0, 20, h)], 80.0, 1.12)
    m = Model(xn, yn, zn, 1e-6)
    cov = disc_cov(m, R_MICRO, n=16)
    A, b = m.assemble([(cov, 1.0), (np.zeros_like(cov), 0.0)])
    dg = np.zeros(m.shape)
    dg[0, :, :] += (m.dy[:, None] * m.dz[None, :] * UM * UM) * 2 * m.sig[0] / (m.dx[0] * UM)
    dg[-1, :, :] += (m.dy[:, None] * m.dz[None, :] * UM * UM) * 2 * m.sig[-1] / (m.dx[-1] * UM)
    dg[:, -1, :] += (m.dx[:, None] * m.dz[None, :] * UM * UM) * 2 * m.sig[:, -1] / (m.dy[-1] * UM)
    dg[:, :, -1] += (m.dx[:, None] * m.dy[None, :] * UM * UM) * 2 * m.sig[:, :, -1] / (m.dz[-1] * UM)
    A = A + sp.diags(dg.ravel(order='F'))
    phi = pyamg.smoothed_aggregation_solver(A, symmetry='symmetric').solve(
        b, tol=1e-10, accel='cg', maxiter=500).reshape(m.shape, order='F')
    Ge, V = m.Ge[0]
    return 1.0 / (2 * np.sum(Ge * (V - phi[:, :, 0])))   # x2: half domain


def reciprocity_check(d=500, gap=1000, hf=12.5):
    """Dipoles in the organoid, electrodes floating: forward voltage vs p.L."""
    m, el = build(d, gap, 'global', hf=hf)
    A0, _ = m.assemble([(np.zeros_like(el[0][0]), 0), (el[1][0], 0.0)])
    GeA = (m.dx[:, None] * m.dy[None, :] * UM * UM) * el[0][0] / ((m.dz[0] * UM) / (2 * m.sig[:, :, 0]))
    gA = np.zeros(m.shape); gA[:, :, 0] = GeA; gAv = gA.ravel(order='F')
    Aaug = sp.bmat([[A0 + sp.diags(gAv), sp.csr_matrix(-gAv[:, None])],
                    [sp.csr_matrix(-gAv[None, :]), sp.csr_matrix([[gAv.sum()]])]]).tocsr()
    mlf = pyamg.smoothed_aggregation_solver(Aaug, symmetry='symmetric')
    phi_r, Iin, _, _ = m.solve(el)
    Ex, Ey, Ez = m.efield(phi_r)
    I3 = m.idx(); out = []
    near = lambda c, v: int(np.argmin(abs(c - v)))
    r = d / 2
    for name, (x0, z0), ax in [("centre, x", (0, r), 0), ("centre, z", (0, r), 2),
                               ("40 um above substrate, x", (0, 40), 0),
                               ("near top, x", (0, d - 60), 0),
                               ("+x side, x", (0.68 * r, r), 0), ("-x side, z", (-0.68 * r, r), 2)]:
        i = near(m.xc, x0); k = near(m.zc, z0); q = 1e-9
        rhs = np.zeros(m.N + 1)
        if ax == 0:
            a, b_ = I3[i, 0, k], I3[i + 1, 0, k]
            dl = (m.xc[i + 1] - m.xc[i]) * UM; Lc = (Ex[i, 0, k] + Ex[i + 1, 0, k]) / 2 / Iin
        else:
            a, b_ = I3[i, 0, k], I3[i, 0, k + 1]
            dl = (m.zc[k + 1] - m.zc[k]) * UM; Lc = (Ez[i, 0, k] + Ez[i, 0, k + 1]) / 2 / Iin
        rhs[b_] += q; rhs[a] -= q
        V_fwd = mlf.solve(rhs, tol=1e-12, accel='cg', maxiter=1000)[-1]
        out.append(dict(position=name, V_forward=V_fwd, V_leadfield=-(q * dl) * Lc))
    t = pd.DataFrame(out)
    t['err_%'] = 100 * (t.V_leadfield - t.V_forward) / t.V_forward
    return t


# ----------------------------------------------------------------- main
def main(quick=False):
    if quick:
        m, el = build(500, 1000, 'global')
        t = time.time(); phi, Iin, Iout, it = m.solve(el); met, _ = m.metrics(phi, Iin)
        print(f"quick test: CV={met['CV']:.3f} S={met['S']:.4f} ({time.time()-t:.0f} s, {m.N} cells)")
        return
    rows, maps = [], {}
    for d in (500, 1000):
        for g in np.arange(250, 2501, 250):
            m, el = build(d, g, 'global'); phi, Iin, Iout, it = m.solve(el); met, Lm = m.metrics(phi, Iin)
            rows.append(dict(mode='global', d_um=d, gap_um=g, **met))
            print(d, g, 'global', round(met['CV'], 3), round(met['S'], 4), flush=True)
            if g == 1000:
                maps[f'global_{d}'] = (Lm[:, 0, :], m.xc, m.zc, m.f[:, 0, :])
        m, el = build(d, 1000, 'local'); phi, Iin, Iout, it = m.solve(el); met, Lm = m.metrics(phi, Iin)
        rows.append(dict(mode='local', d_um=d, gap_um=1000, **met))
        print(d, 1000, 'local', round(met['CV'], 3), round(met['S'], 4), flush=True)
        maps[f'local_{d}'] = (Lm[:, 0, :], m.xc, m.zc, m.f[:, 0, :])
    df = pd.DataFrame(rows); df.to_csv(OUT / 'leadfield_sweep_200x700.csv', index=False)

    R_an = 1 / (4 * SIG_MED * R_MICRO * UM)
    disc = pd.DataFrame([(h, disc_resistance(h)) for h in (6, 4, 3, 2)], columns=['h_um', 'R_ohm'])
    rec = reciprocity_check()
    grid = []
    for hf in (8, 10, 12.5, 15, 20):
        m, el = build(500, 1000, 'global', hf=hf); phi, Iin, _, _ = m.solve(el)
        grid.append(dict(hf_um=hf, **m.metrics(phi, Iin)[0]))
    grid = pd.DataFrame(grid)
    print(disc, rec, grid, sep='\n')

    # ---- figures (plain matplotlib)
    import matplotlib.pyplot as plt, matplotlib.patches as mpa
    from matplotlib.colors import LogNorm
    plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False,
                         'savefig.dpi': 400, 'savefig.bbox': 'tight'})
    fig, axs = plt.subplots(1, 2, figsize=(6.0, 2.5), sharey=True, constrained_layout=True)
    for ax, key, title in [(axs[0], 'global_500', 'Global mode'), (axs[1], 'local_500', 'Local mode')]:
        L, xc, zc, f = maps[key]
        im = ax.pcolormesh(xc / 1000, zc / 1000, (L / np.median(L[f > 0.5])).T,
                           norm=LogNorm(1e-2, 1e2), cmap='viridis', shading='nearest', rasterized=True)
        ax.add_patch(mpa.Circle((0, 0.25), 0.25, fill=False, ec='#F28E2B', lw=1.2))
        ax.set_xlim(-0.9, 0.9); ax.set_ylim(0, 0.75); ax.set_aspect('equal')
        ax.set_xlabel('x (mm)'); ax.set_title(title, loc='left')
    axs[0].set_ylabel('Height above substrate (mm)')
    fig.colorbar(im, ax=axs, shrink=0.85).set_label('|L| / median in organoid')
    fig.savefig(OUT / 'fig_leadfield_maps_200x700.png'); plt.close(fig)

    g = df[df['mode'] == 'global']
    fig, axs = plt.subplots(1, 2, figsize=(6.0, 2.4), constrained_layout=True)
    for d, c in ((500, '#1F77B4'), (1000, '#D95F02')):
        s = g[g.d_um == d]
        axs[0].plot(s.gap_um / 1000, s.CV, '-o', color=c, ms=3.5, label=f'{d/1000:g} mm organoid')
        axs[1].plot(s.gap_um / 1000, s.S, '-o', color=c, ms=3.5)
    axs[0].axhline(0.30, ls='--', color='0.4', lw=0.9)
    for ax in axs:
        ax.axvline(1.0, ls=':', color='0.5', lw=0.9); ax.set_xlabel('Macroelectrode gap (mm)')
    axs[0].set_ylabel('Lead-field CV in organoid'); axs[1].set_ylabel('Sensitivity ratio S')
    axs[0].legend(frameon=False)
    fig.savefig(OUT / 'fig_cv_s_vs_gap_200x700.png'); plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(6.0, 2.2), constrained_layout=True)
    axs[0].plot(disc.h_um, disc.R_ohm / 1e3, '-o'); axs[0].axhline(R_an / 1e3, ls='--', color='0.4')
    axs[0].set_xlabel('Grid spacing (µm)'); axs[0].set_ylabel('Disc resistance (kΩ)')
    axs[1].plot(rec.V_forward * 1e9, rec.V_leadfield * 1e9, 'o')
    lim = [rec.V_forward.min() * 1e9 * 1.1, 3]; axs[1].plot(lim, lim, '--', color='0.6')
    axs[1].set_xlabel('Forward simulation (nV)'); axs[1].set_ylabel('Lead-field prediction (nV)')
    axs[2].plot(grid.hf_um, grid.CV, '-o'); axs[2].set_ylim(0.2, 0.32)
    axs[2].set_xlabel('Grid spacing (µm)'); axs[2].set_ylabel('CV (0.5 mm, gap 1 mm)')
    fig.savefig(OUT / 'fig_solver_verification_200x700.png'); plt.close(fig)


if __name__ == '__main__':
    main(quick='--quick' in sys.argv)
