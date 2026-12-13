"""
Frequency-domain simulation of the bifunctional MEA (thesis Chapter 3):
impedance spectra, electric potential and current density, global and local mode.

Separate from the lead-field solver (leadfield_200x700.py, unchanged); it reuses
only that file's grid and geometry helpers.

Physics: quasi-static electric currents in the frequency domain,
    div( sigma* grad phi ) = 0,   sigma* = sigma + j*omega*eps0*eps_r
solved with a cell-centred finite-volume method (same grid type as the
lead-field solver). A sinusoidal excitation of 10 mV is applied to the working
electrode, the counter electrode is grounded; Z = V / I.
Materials (Table 3.2): medium 1.5 S/m, eps_r 80; organoid 0.1 S/m, eps_r 50;
substrate and passivation insulating; electrodes ideal conductors.
Optional electrode double layer: a capacitance C_dl per unit electrode area in
series with the electrolyte at every electrode face (default 20 uF/cm^2).

Geometry: macroelectrodes 200 um x 700 um (long edges facing), inner gap g;
30 um disc microelectrode at the centre; spherical organoid of diameter d
resting on the substrate between the macroelectrodes (d = 0: empty well).
Modes: global = macro-macro, local = central micro (working) - one macro.

Run:
    python frequency_domain_200x700.py                 # all cases
    python frequency_domain_200x700.py --part 1/2      # every 2nd case, from the 1st
    python frequency_domain_200x700.py --only g1000_global_d500
Results: one .npz per case in fd_cases/ next to this script; cases already
present are skipped, so an interrupted run can be resumed.
"""
import sys, time
from pathlib import Path
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import pyamg

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import leadfield_200x700 as lf          # geometry helpers only

EPS0 = 8.8541878128e-12
SIG_MED, EPS_MED = 1.5, 80.0
SIG_ORG, EPS_ORG = 0.1, 50.0
V_EXC = 0.010                            # 10 mV excitation
CDL = 20e-6 / 1e-4                       # 20 uF/cm^2 -> F/m^2
FREQS = np.logspace(4, 7, 10)            # 10 kHz - 10 MHz
UM = 1e-6
OUTDIR = HERE / 'fd_cases'


def build_geometry(d, gap, mode, hf=15.0, hmicro=3.0, hmax=60.0, dom=lf.DOM_XY, grid_d=None):
    """Grid refined for an organoid of diameter grid_d (default: max(d, 0.5 mm)).
    A size series uses one grid_d for every size, so that all sizes share the
    same grid and differences between them are not grid noise."""
    dg = grid_d or max(d, 500.0); r = dg / 2
    xe = [(-gap / 2 - lf.W_E, -gap / 2), (gap / 2, gap / 2 + lf.W_E)]
    fx = [(-r - 40, r + 40, hf)] + [(a - 30, b + 30, hf) for a, b in xe]
    fy = [(0, max(lf.L_E / 2, r) + 40, hf)]
    fz = [(0, dg + 40, hf), (0, 20, hf / 2)]
    if mode == 'local':
        fx.append((-30, 30, hmicro)); fy.append((0, 30, hmicro)); fz.append((0, 15, hmicro))
    xn = lf.make_axis(-dom / 2, dom / 2, fx, hmax)
    yn = lf.make_axis(0, dom / 2, fy, hmax)
    zn = lf.make_axis(0, lf.DOM_Z, fz, hmax)
    m = lf.Model(xn, yn, zn, d if d > 0 else 1e-6)
    covB = lf.rect_cov(m, *xe[1], 0, lf.L_E / 2)
    covA = lf.rect_cov(m, *xe[0], 0, lf.L_E / 2) if mode == 'global' else lf.disc_cov(m, lf.R_MICRO)
    return m, covA, covB


def assemble(m, sig, covA, covB, omega, dl):
    """Complex system matrix and right-hand side; also the electrode face
    admittances (per cell, half domain)."""
    I = m.idx(); rows, cols, vals = [], [], []
    diag = np.zeros(m.shape, complex)
    for ax, dd in ((0, m.dx), (1, m.dy), (2, m.dz)):
        sl0 = [slice(None)] * 3; sl1 = [slice(None)] * 3
        sl0[ax] = slice(0, -1); sl1[ax] = slice(1, None); sl0, sl1 = tuple(sl0), tuple(sl1)
        shp = [1, 1, 1]; shp[ax] = -1
        h0 = (dd[:-1] * UM).reshape(shp); h1 = (dd[1:] * UM).reshape(shp)
        if ax == 0: A = (m.dy[:, None] * m.dz[None, :] * UM * UM)[None, :, :]
        elif ax == 1: A = (m.dx[:, None] * m.dz[None, :] * UM * UM)[:, None, :]
        else: A = (m.dx[:, None] * m.dy[None, :] * UM * UM)[:, :, None]
        G = np.broadcast_to(A / (h0 / (2 * sig[sl0]) + h1 / (2 * sig[sl1])), sig[sl0].shape)
        a = I[sl0].ravel(order='F'); b = I[sl1].ravel(order='F'); g = G.ravel(order='F')
        rows += [a, b]; cols += [b, a]; vals += [-g, -g]
        diag[sl0] += G; diag[sl1] += G
    Az = m.dx[:, None] * m.dy[None, :] * UM * UM
    rhs = np.zeros(m.shape, complex); Ge = []
    for cov, V in ((covA, V_EXC), (covB, 0.0)):
        Aeff = Az * cov
        with np.errstate(divide='ignore', invalid='ignore'):
            g_el = np.where(cov > 0, Aeff * sig[:, :, 0] / (m.dz[0] * UM / 2), 0)
            if dl:
                g_dl = 1j * omega * CDL * Aeff
                g_el = np.where(cov > 0, 1 / (1 / g_el + 1 / g_dl), 0)
        diag[:, :, 0] += g_el; rhs[:, :, 0] += g_el * V; Ge.append((g_el, V))
    rows.append(I.ravel(order='F')); cols.append(I.ravel(order='F')); vals.append(diag.ravel(order='F'))
    Amat = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                         shape=(m.N, m.N))
    return Amat, rhs.ravel(order='F'), Ge


def solve_complex(Amat, b):
    """GMRES with a smoothed-aggregation AMG preconditioner built on |A|."""
    Ar = Amat.copy(); Ar.data = np.abs(Ar.data)
    Ar.data[Ar.indices != np.repeat(np.arange(Ar.shape[0]), np.diff(Ar.indptr))] *= -1
    ml = pyamg.smoothed_aggregation_solver(Ar.tocsr(), symmetry='symmetric')
    P = ml.aspreconditioner(cycle='V')
    M = spla.LinearOperator(Amat.shape, matvec=lambda v: P @ v.real + 1j * (P @ v.imag), dtype=complex)
    it = [0]
    def cb(_): it[0] += 1
    x, info = spla.gmres(Amat, b, M=M, rtol=1e-9, restart=60, maxiter=40, callback=cb,
                         callback_type='pr_norm')
    relres = np.linalg.norm(Amat @ x - b) / np.linalg.norm(b)
    return x, info, it[0], relres


def fields(m, phi, sig, Ge):
    """Complex E and J at cell centres (V/m, A/m^2)."""
    comps = []
    for ax, c in ((0, m.xc), (1, m.yc), (2, m.zc)):
        shp = [1, 1, 1]; shp[ax] = -1
        g = np.diff(phi, axis=ax) / (np.diff(c) * UM).reshape(shp)
        pad = [(0, 0)] * 3; pad[ax] = (1, 1)
        gf = np.pad(g, pad)
        if ax == 2:
            Az = m.dx[:, None] * m.dy[None, :] * UM * UM
            for g_el, V in Ge:
                msk = np.abs(g_el) > 0
                Jz = np.zeros(m.shape[:2], complex)
                Jz[msk] = g_el[msk] * (V - phi[:, :, 0][msk]) / Az[msk]   # face-averaged, upward
                gf[:, :, 0] = np.where(msk, -Jz / sig[:, :, 0], gf[:, :, 0])
        sl0 = [slice(None)] * 3; sl1 = [slice(None)] * 3
        sl0[ax] = slice(0, -1); sl1[ax] = slice(1, None)
        comps.append(-(gf[tuple(sl0)] + gf[tuple(sl1)]) / 2)
    E = comps
    J = [sig * e for e in E]
    return E, J


def run_case(tag, d, gap, mode, dl=False, save_maps=False, grid_d=None):
    m, covA, covB = build_geometry(d, gap, mode, grid_d=grid_d)
    near = lambda c, v: int(np.argmin(abs(c - v)))
    j0 = 0
    if d > 0:
        k_top, k_bot = near(m.zc, 0.9 * d), near(m.zc, 0.1 * d)
    out = dict(tag=tag, d_um=d, gap_um=gap, mode=mode, dl=dl, freqs=FREQS, xc=m.xc, zc=m.zc,
               cells=m.N, grid_d=grid_d or max(d, 500.0))
    Z, Jtop, Jbot, prof_top, prof_bot, its, rr = [], [], [], [], [], [], []
    for fi, f in enumerate(FREQS):
        w = 2 * np.pi * f
        sig = m.f * (SIG_ORG + 1j * w * EPS0 * EPS_ORG) + (1 - m.f) * (SIG_MED + 1j * w * EPS0 * EPS_MED)
        Amat, b, Ge = assemble(m, sig, covA, covB, w, dl)
        x, info, it, relres = solve_complex(Amat, b)
        phi = x.reshape(m.shape, order='F')
        g_el, V = Ge[0]
        I_half = np.sum(g_el * (V - phi[:, :, 0]))
        Z.append(V_EXC / (2 * I_half))                     # x2: half domain
        its.append(it); rr.append(relres)
        E, J = fields(m, phi, sig, Ge)
        Jm = np.sqrt(sum(np.abs(c) ** 2 for c in J))
        i0 = near(m.xc, 0.0)
        if d > 0:
            Jtop.append(Jm[i0, j0, k_top]); Jbot.append(Jm[i0, j0, k_bot])
            prof_top.append(Jm[:, j0, k_top]); prof_bot.append(Jm[:, j0, k_bot])
        if save_maps and fi == 0:
            out.update(map_phi=phi[:, j0, :], map_Jmag=Jm[:, j0, :],
                       map_Jx=J[0][:, j0, :], map_Jz=J[2][:, j0, :], map_f=m.f[:, j0, :])
    out.update(Z=np.array(Z), iters=np.array(its), relres=np.array(rr))
    if d > 0:
        out.update(J_top=np.array(Jtop), J_bot=np.array(Jbot), z_top=m.zc[k_top], z_bot=m.zc[k_bot],
                   prof_top=np.array(prof_top), prof_bot=np.array(prof_bot))
    return out


def case_list():
    """(tag, d, gap, mode, double layer, save maps, grid_d)
    Part A and the gap comparison: 0.5 mm organoid and empty well on the same grid.
    Size series ('sz_'): all sizes 0-1.0 mm on one grid refined for 1.0 mm."""
    cases = []
    for mode in ('global', 'local'):
        for d in (0, 500):
            cases.append((f'g1000_{mode}_d{d}', d, 1000, mode, False, d == 500, None))
    for d in (0, 500):
        cases.append((f'g1750_global_d{d}', d, 1750, 'global', False, False, None))
    cases.append(('g1000_global_d500_DL', 500, 1000, 'global', True, False, None))
    cases.append(('g1000_local_d500_DL', 500, 1000, 'local', True, False, None))
    for gap, mode in ((1000, 'global'), (1750, 'global'), (1000, 'local')):
        for d in (0, 500, 600, 700, 800, 900, 1000):
            cases.append((f'sz_g{gap}_{mode}_d{d}', d, gap, mode, False, False, 1000.0))
    return cases


def main(argv):
    OUTDIR.mkdir(exist_ok=True)
    cases = case_list()
    if '--only' in argv:
        name = argv[argv.index('--only') + 1]; cases = [c for c in cases if c[0] == name]
    if '--part' in argv:
        k, n = map(int, argv[argv.index('--part') + 1].split('/'))
        cases = cases[k - 1::n]
    for tag, d, gap, mode, dl, maps, grid_d in cases:
        fn = OUTDIR / f'{tag}.npz'
        if fn.exists():
            continue
        t = time.time()
        res = run_case(tag, d, gap, mode, dl, maps, grid_d)
        np.savez_compressed(fn, **res)
        print(f'{tag}: {time.time()-t:.0f} s, cells {res["cells"]}, |Z| 10 kHz {abs(res["Z"][0]):.1f} ohm, '
              f'max relres {res["relres"].max():.1e}', flush=True)


if __name__ == '__main__':
    main(sys.argv)
