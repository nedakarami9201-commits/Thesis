"""Spheractor campaign: flow, shear, fluid age and oxygen in single wells and 8-well chains.

python run_sph.py flow            # 3 designs x 2 spheroid sizes: mesh + Stokes + shear + age
python run_sph.py single          # oxygen, 3 designs x 2 sizes x 5 velocities, and static control
python run_sph.py chain 1e-5      # oxygen in 8-well series chains at one inlet velocity
Outputs: cases/*.npz next to this file.
"""
import os
import sys
import time
import json
import numpy as np
import scipy.sparse as sp
from skfem import Basis, ElementTetP1, MeshTet

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import geom  # noqa: E402
import fem   # noqa: E402

OUT = os.path.join(HERE, 'cases')
MESHDIR = os.path.join(HERE, 'meshes')
os.makedirs(OUT, exist_ok=True)
os.makedirs(MESHDIR, exist_ok=True)

DESIGNS = ('sph', 'same', 'linear')
SIZES = (0.5, 1.0)
Q_ULMIN = np.array([0.1, 0.5, 1.0, 2.0, 3.0, 5.0, 10.0])     # flow rates (uL/min)
VELS = Q_ULMIN * 1e-9 / 60 / (np.pi * 0.5e-3 ** 2)          # mean velocity in the 1 mm inlet (m/s)
V_REF = 1e-5
C_HYP = 0.02                           # hypoxia threshold (mol/m3)
K_LID = 1e-8                           # m/s, O2 transfer through the gap under a plate lid (my choice)
# 1 mm tube length (mm) of connector volume between two wells not already in the 3D well
# models (from the STEP chains: connector volume minus the inlet/outlet stubs of the 3D wells)
CONNECTOR_MM = dict(sph=7.5, same=9.0, linear=5.0)
ZC = geom.SPH_C[2]


def tag(design, d):
    return f'{design}_d{int(round(d * 1000))}'


def slice_grid(step=0.05):  # mm
    y = np.arange(-7.5, 7.5 + 1e-9, step)
    z = np.arange(-3.15, 7.0 + 1e-9, step)
    return y, z


def inside_mask(design, Y, Z, d, eps=0.01):
    """Points of the symmetry plane inside the fluid or the organoid (mm)."""
    r = np.abs(Y)
    in_well = np.zeros_like(Y, bool)
    rz = geom.bottom_profile(800)                 # r decreasing, z decreasing
    rb = np.interp(Z, rz[::-1, 1], rz[::-1, 0])  # bottom radius at height z (z<join)
    lo = Z < geom.Z_JOIN
    in_well[lo] = (r[lo] < rb[lo] - eps) & (Z[lo] > geom.Z_BOT + eps)
    hi = ~lo
    in_well[hi] = (r[hi] < geom.wall_radius(Z[hi]) - eps) & (Z[hi] < geom.Z_TOP - eps)
    m = in_well
    if design != 'control':
        P = geom.PORTS[design]
        m = m | ((Y > 0) & (np.abs(Z - P['zin']) < P['rin'] - eps) & (Y < geom.Y_IN - eps))
        m = m | ((Y < 0) & (np.abs(Z - P['zout']) < P['rout'] - eps) & (Y > geom.Y_OUT + eps))
    return m


def probe_matrix(m, pts_mm):
    """Sparse P1 interpolation matrix for points (3, n) in mm (must lie in the mesh)."""
    return Basis(m, ElementTetP1()).probes(pts_mm * 1e-3)


def save_mesh(m, path):
    np.savez_compressed(path, p=m.p, t=m.t, fluid=m.subdomains['fluid'], org=m.subdomains['org'],
                        **{'b_' + k: v for k, v in m.boundaries.items()})


def load_mesh(path):
    z = np.load(path)
    m = MeshTet(z['p'], z['t'])
    bnd = {k[2:]: z[k] for k in z.files if k.startswith('b_')}
    return m.with_subdomains(dict(fluid=z['fluid'], org=z['org'])).with_boundaries(bnd)


# ---------------------------------------------------------------------- flow
def run_flow(design, d, h_sph=None, h_bulk=0.32, suffix=''):
    t0 = time.time()
    msh, info = geom.build(design, d, h_sph=h_sph, h_bulk=h_bulk,
                           path=os.path.join(MESHDIR, tag(design, d) + suffix + '.msh'))
    m = fem.load(msh)
    mf, vmap = fem.fluid_mesh(m)
    P = geom.PORTS[design]
    ub, u, pb, p, sinfo = fem.stokes(mf, V_REF, P['rin'], z_in=P['zin'], tol=1e-7, verbose=True)
    uv = fem.vertex_velocity(m, mf, vmap, ub, u)
    cen, tau, area = fem.wall_shear(mf, ub, u)
    # inflow/outflow check
    Q = np.pi * (P['rin'] * 1e-3) ** 2 * V_REF / 2
    from skfem import FacetBasis
    fl = {}
    for n in ('inlet', 'outlet'):
        fb = FacetBasis(mf, ub.elem, facets=mf.boundaries[n])
        uu = fb.interpolate(u)
        fl[n] = float(np.sum(np.einsum('ifq,ifq->fq', uu.value, fb.normals) * fb.dx)) / Q
    # velocity on the symmetry plane (P2 interpolation)
    y, z = slice_grid()
    Y, Z = np.meshgrid(y, z)
    mask = inside_mask(design, Y, Z, d) & ((Y ** 2 + (Z - ZC) ** 2) > (d / 2 + 0.01) ** 2)
    pts = np.vstack([np.full(mask.sum(), 1e-4), Y[mask], Z[mask]])
    U = np.full((3,) + Y.shape, np.nan)
    vals = np.zeros((3, pts.shape[1]))
    for i0 in range(0, pts.shape[1], 4000):
        Pm = probe_matrix(m, pts[:, i0:i0 + 4000])
        vals[:, i0:i0 + 4000] = (Pm @ uv.T).T
    U[:, mask] = vals
    I = ub.interpolator(u)
    # Poiseuille check along the inlet tube diameter (x at y=6 mm)
    xs = np.linspace(0, P['rin'] * 0.98, 25)
    pp = np.vstack([xs, np.full_like(xs, 6.0), np.full_like(xs, P['zin'])]) * 1e-3
    uin = I(pp).reshape(3, -1)[1]
    # pressure drop inlet -> outlet (Pa) at V_REF
    from skfem import FacetBasis as FB
    pm = {}
    for n in ('inlet', 'outlet'):
        fb = FB(mf, pb.elem, facets=mf.boundaries[n])
        pm[n] = float((fb.interpolate(p).value * fb.dx).sum() / fb.dx.sum())
    # fluid age for each velocity
    ages = np.array([fem.age(m, uv * (v / V_REF)) for v in VELS])
    save_mesh(m, os.path.join(MESHDIR, tag(design, d) + suffix + '_mesh.npz'))
    np.savez_compressed(os.path.join(OUT, 'flow_' + tag(design, d) + suffix + '.npz'),
                        uvert=uv, shear_cen=cen, shear_tau=tau, shear_area=area,
                        slice_y=y, slice_z=z, slice_U=U, inlet_x=xs, inlet_u=uin,
                        ages=ages, vels=VELS, v_ref=V_REF, dp=pm['inlet'] - pm['outlet'],
                        flux_in=fl['inlet'], flux_out=fl['outlet'],
                        info=json.dumps(dict(info, **sinfo, nvert=m.nvertices, seconds=time.time() - t0),
                                        default=lambda o: o.item() if hasattr(o, 'item') else str(o)))
    print(tag(design, d) + suffix, sinfo, 'flux in/out', fl, 'tau max/mean', tau.max(),
          (tau * area).sum() / area.sum(), f'{time.time() - t0:.0f}s', flush=True)


# ---------------------------------------------------------------------- oxygen
class Recorder:
    def __init__(self, m, d, design):
        self.m, self.d = m, d
        r = d / 2
        self.Pc = probe_matrix(m, np.array([[1e-4], [0.0], [ZC]]))
        s = np.linspace(-r - 0.4, r + 0.4, 121)
        self.prof_s = s
        self.Py = probe_matrix(m, np.vstack([np.full_like(s, 1e-4), s, np.full_like(s, ZC)]))
        self.Pz = probe_matrix(m, np.vstack([np.full_like(s, 1e-4), np.zeros_like(s), ZC + s]))
        # lumped organoid volumes per vertex
        org_t = m.t[:, m.subdomains['org']]
        vol = np.abs(np.linalg.det(np.stack([m.p[:, org_t[i]] - m.p[:, org_t[0]] for i in (1, 2, 3)], 0)
                                   .transpose(2, 0, 1))) / 6
        w = np.zeros(m.nvertices)
        np.add.at(w, org_t.ravel(), np.repeat(vol[None] / 4, 4, 0).ravel())
        self.w = w
        self.wsum = w.sum()
        self.rows = []

    def __call__(self, t, c):
        on = self.w > 0
        self.rows.append((t, float((self.Pc @ c)[0]), float(c[on].min()),
                          float((self.w * c).sum() / self.wsum),
                          float(self.w[c < C_HYP].sum() / self.wsum)))


def slice_and_profiles(m, d, design, c, rec):
    res = dict(ts=np.array(rec.rows), prof_s=rec.prof_s, prof_y=rec.Py @ c, prof_z=rec.Pz @ c)
    y, z = slice_grid()
    Y, Z = np.meshgrid(y, z)
    mask = inside_mask(design, Y, Z, d)
    pts = np.vstack([np.full(mask.sum(), 1e-4), Y[mask], Z[mask]])
    vals = np.concatenate([probe_matrix(m, pts[:, i:i + 4000]) @ c for i in range(0, pts.shape[1], 4000)])
    C = np.full(Y.shape, np.nan)
    C[mask] = vals
    res.update(slice_y=y, slice_z=z, slice_c=C)
    return res


def oxygen_case(m, uv, d, design, dirichlet, c_in=None):
    rec = Recorder(m, d, design)
    c, times = fem.oxygen(m, uv, dirichlet=dirichlet, c_in=c_in, record=rec)
    return c, times, slice_and_profiles(m, d, design, c, rec)


def run_control(mode='gap'):
    """Static U-bottom well under a plate lid.
    'gap'    : lid with a small air gap -> weak supply through the top, flux K_LID (c0 - c) (thesis case)
    'sealed' : no oxygen through the top (lower bound)
    'open'   : free surface held at c0 (upper bound)"""
    for d in SIZES:
        t0 = time.time()
        msh, info = geom.build('control', d, path=os.path.join(MESHDIR, tag('control', d) + '.msh'))
        m = fem.load(msh)
        kw = dict(gap=dict(dirichlet=(), robin=('top', K_LID)), sealed=dict(dirichlet=()),
                  open=dict(dirichlet=('top',)))[mode]
        rec = Recorder(m, d, 'control')
        c, times = fem.oxygen(m, np.zeros((3, m.nvertices)), record=rec, **kw)
        res = slice_and_profiles(m, d, 'control', c, rec)
        name = dict(gap='control', sealed='controlsealed', open='controlopen')[mode]
        np.savez_compressed(os.path.join(OUT, 'o2_' + tag(name, d) + '.npz'), **res)
        print(name, d, 'centre 12 h', res['ts'][-1, 1], 'hyp', res['ts'][-1, 4], f'{time.time() - t0:.0f}s', flush=True)


def run_single(designs=DESIGNS):
    for design in designs:
        for d in SIZES:
            m = load_mesh(os.path.join(MESHDIR, tag(design, d) + '_mesh.npz'))
            uv = np.load(os.path.join(OUT, 'flow_' + tag(design, d) + '.npz'))['uvert']
            for v in VELS:
                t0 = time.time()
                fout = os.path.join(OUT, f'o2_{tag(design, d)}_v{v:.2e}.npz')
                if os.path.exists(fout):
                    continue
                c, times, res = oxygen_case(m, uv * (v / V_REF), d, design, dirichlet=('inlet',))
                res['c_out'] = fem.outlet_mixed_cup(m, uv, c)
                np.savez_compressed(os.path.join(OUT, f'o2_{tag(design, d)}_v{v:.2e}.npz'), **res)
                print(design, d, f'{v:.2e}', 'centre 12 h', round(res['ts'][-1, 1], 4),
                      'hyp frac', round(res['ts'][-1, 4], 3), f'{time.time() - t0:.0f}s', flush=True)


# ---------------------------------------------------------------------- chains
def tube1d(times, c_up, L_mm, v_mean, n=200):
    """1D advection-diffusion along a 1 mm connector (no uptake), implicit upwind.
    c_up: concentration entering (array on `times`); returns concentration leaving."""
    L = L_mm * 1e-3
    dx = L / n
    D = fem.D_MED
    c = np.full(n, fem.C0)
    out = [fem.C0]
    main = np.zeros(n); low = np.zeros(n - 1); up = np.zeros(n - 1)
    for k in range(1, len(times)):
        dt = times[k] - times[k - 1]
        a = D / dx ** 2
        b = v_mean / dx
        main[:] = 1 / dt + 2 * a + b
        low[:] = -(a + b)
        up[:] = -a
        main[-1] = 1 / dt + a + b                 # zero-gradient outflow
        A = sp.diags([low, main, up], [-1, 0, 1], format='csc')
        rhs = c / dt
        rhs[0] += (2 * a + b) * c_up[k]          # Dirichlet at the inlet face (half cell)
        A = A.tolil(); A[0, 0] = 1 / dt + 3 * a + b; A = A.tocsc()
        c = sp.linalg.spsolve(A, rhs)
        out.append(c[-1])
    return np.array(out)


def run_chain(v, designs=DESIGNS):
    for design in designs:
        for d in SIZES:
            if os.path.exists(os.path.join(OUT, f'chain_{tag(design, d)}_v{v:.0e}.npz')):
                continue
            m = load_mesh(os.path.join(MESHDIR, tag(design, d) + '_mesh.npz'))
            uv = np.load(os.path.join(OUT, 'flow_' + tag(design, d) + '.npz'))['uvert'] * (v / V_REF)
            fb_out = None
            wells = []
            cin_arr = None
            times = None
            for k in range(8):
                t0 = time.time()
                outc = []
                if cin_arr is None:
                    cin_fn = None
                else:
                    tt, cc = times, cin_arr
                    cin_fn = lambda t, tt=tt, cc=cc: float(np.interp(t, tt, cc))
                rec = Recorder(m, d, design)
                ts_out = []

                def record(t, c, rec=rec):
                    rec(t, c)
                    ts_out.append((t, fem.outlet_mixed_cup(m, uv, c)))
                c, times = fem.oxygen(m, uv, dirichlet=('inlet',), c_in=cin_fn, record=record)
                ts_out = np.array(ts_out)
                wells.append(dict(ts=np.array(rec.rows), prof_y=rec.Py @ c, prof_z=rec.Pz @ c,
                                  c_out=ts_out[:, 1], c_in=(np.full(len(times), fem.C0) if cin_arr is None
                                                            else cin_arr)))
                cin_arr = tube1d(times, ts_out[:, 1], CONNECTOR_MM[design], v)
                print(design, d, f'{v:.0e}', 'well', k + 1, 'centre', round(wells[-1]['ts'][-1, 1], 4),
                      'c_out', round(ts_out[-1, 1], 4), f'{time.time() - t0:.0f}s', flush=True)
            np.savez_compressed(os.path.join(OUT, f'chain_{tag(design, d)}_v{v:.0e}.npz'),
                                times=times, prof_s=rec.prof_s,
                                ts=np.array([w['ts'] for w in wells]),
                                prof_y=np.array([w['prof_y'] for w in wells]),
                                prof_z=np.array([w['prof_z'] for w in wells]),
                                c_out=np.array([w['c_out'] for w in wells]),
                                c_in=np.array([w['c_in'] for w in wells]))


if __name__ == '__main__':
    what = sys.argv[1]
    if what == 'flow':
        only = sys.argv[2:] or None
        for design in DESIGNS:
            for d in SIZES:
                if only and tag(design, d) not in only:
                    continue
                run_flow(design, d)
    elif what == 'ages':              # fluid age at the campaign velocities (flow already solved)
        for design in DESIGNS:
            for d in SIZES:
                f = os.path.join(OUT, 'flow_' + tag(design, d) + '.npz')
                z = dict(np.load(f))
                m = load_mesh(os.path.join(MESHDIR, tag(design, d) + '_mesh.npz'))
                z['ages'] = np.array([fem.age(m, z['uvert'] * (v / V_REF)) for v in VELS])
                z['vels'] = VELS
                np.savez_compressed(f, **z)
                print('ages', design, d, [round(float(a.max()) / 3600, 2) for a in z['ages']], flush=True)
    elif what == 'flowfine':          # mesh-convergence check of the shear stress
        run_flow('sph', 0.5, h_sph=0.018, h_bulk=0.24, suffix='_fine')
    elif what == 'control':
        for mode in sys.argv[2:] or ('gap',):
            run_control(mode)
    elif what == 'single':
        run_single(tuple(sys.argv[2:]) or DESIGNS)
    elif what == 'chain':
        run_chain(float(sys.argv[2]), tuple(sys.argv[3:]) or DESIGNS)
