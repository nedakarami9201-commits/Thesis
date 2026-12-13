"""Finite-element solvers for the Spheractor (scikit-fem).

Stokes flow  : Taylor-Hood P2-P1, MINRES with a block-diagonal preconditioner
               (smoothed-aggregation AMG on the viscous block, lumped pressure mass).
Oxygen       : P1 convection-diffusion with Michaelis-Menten uptake in the organoid,
               implicit Euler in time, uptake linearised about the previous step.
Units: SI (the gmsh mesh in mm is scaled by 1e-3 on loading).
"""
import numpy as np
import meshio
import scipy.sparse as sp
import scipy.sparse.linalg as spla
import pyamg
from skfem import (MeshTet, Basis, FacetBasis, ElementVector, ElementTetP2, ElementTetP1,
                   asm, condense, BilinearForm, LinearForm, solve)
from skfem.models.general import divergence
from skfem.helpers import dot, grad, ddot, sym_grad

MU = 6.9e-4          # Pa s
RHO = 993.0          # kg/m3
D_MED, D_ORG = 3e-9, 1.07e-9
VMAX, KM, C0 = 6.93e-3, 0.201, 0.2
S_CR = 1e-3          # mol/m3, uptake switched off below this (smoothed step)
TAGS = dict(inlet=11, outlet=12, sym=13, top=14, wall=15, sph=16)


def load(path):
    """MeshTet (m) with .subdomains {'fluid','org'} and .boundaries by tag name."""
    mm = meshio.read(path)
    p = mm.points.T * 1e-3
    tet = np.vstack([c.data for c in mm.cells if c.type == 'tetra']).T
    tri = np.vstack([c.data for c in mm.cells if c.type == 'triangle'])
    ptet = np.concatenate([d for c, d in zip(mm.cells, mm.cell_data['gmsh:physical']) if c.type == 'tetra'])
    ptri = np.concatenate([d for c, d in zip(mm.cells, mm.cell_data['gmsh:physical']) if c.type == 'triangle'])
    used = np.unique(tet)
    remap = -np.ones(p.shape[1], int); remap[used] = np.arange(len(used))
    m = MeshTet(p[:, used], remap[tet])
    key = {tuple(f): i for i, f in enumerate(np.sort(m.facets, axis=0).T)}
    tri = np.sort(remap[tri], axis=1)
    bnd = {}
    for name, tag in TAGS.items():
        sel = tri[ptri == tag]
        if len(sel):
            bnd[name] = np.array([key[tuple(f)] for f in sel])
    sub = dict(fluid=np.where(ptet == 1)[0], org=np.where(ptet == 2)[0])
    return m.with_subdomains(sub).with_boundaries(bnd)


def fluid_mesh(m):
    """Fluid-only sub-mesh with the boundaries carried over (spheroid = no-slip wall)."""
    el = m.subdomains['fluid']
    t = m.t[:, el]
    used = np.unique(t)
    remap = -np.ones(m.nvertices, int); remap[used] = np.arange(len(used))
    mf = MeshTet(m.p[:, used], remap[t])
    key = {tuple(f): i for i, f in enumerate(np.sort(mf.facets, axis=0).T)}
    bnd = {}
    for name, fac in m.boundaries.items():
        f = np.sort(remap[m.facets[:, fac]], axis=0).T
        ok = np.all(f >= 0, axis=1)
        bnd[name] = np.array([key[tuple(x)] for x in f[ok] if tuple(x) in key])
    return mf.with_boundaries(bnd), used


# ------------------------------------------------------------------ Stokes
@BilinearForm
def visc(u, v, w):
    return 2 * MU * ddot(sym_grad(u), sym_grad(v))


@BilinearForm
def pmass(p, q, w):
    return p * q


def stokes(mf, v_mean, r_in, y_axis_in=None, z_in=0.0, tol=1e-7, verbose=False):
    """Solve Stokes with a Poiseuille profile of mean velocity v_mean (towards -y) at the inlet.

    The system is assembled in scaled units (length in mm, velocity in units of v_mean,
    viscosity 1) so that all blocks are of order one; MINRES (block preconditioner: one AMG
    V-cycle on the viscous block, lumped pressure mass) is restarted until the true residual
    of the scaled system falls below `tol` relative to the right-hand side.
    Returns (basis_u, u [m/s], basis_p, p [Pa], info) with the bases on the SI mesh."""
    ms = MeshTet(mf.p * 1e3, mf.t)                       # mm
    eu, ep = ElementVector(ElementTetP2()), ElementTetP1()
    ubs, pbs = Basis(ms, eu, intorder=4), Basis(ms, ep, intorder=4)

    @BilinearForm
    def visc1(u, v, w):
        return 2 * ddot(sym_grad(u), sym_grad(v))
    A = asm(visc1, ubs)
    B = asm(divergence, ubs, pbs)
    Mp = asm(pmass, pbs)
    K = sp.bmat([[A, -B.T], [-B, None]], format='csr')
    nu, npr = A.shape[0], B.shape[0]
    x = np.zeros(nu + npr)
    Din = ubs.get_dofs(mf.boundaries['inlet'])
    D_all = np.concatenate([ubs.get_dofs(mf.boundaries[n]).all() for n in ('wall', 'sph', 'top', 'inlet')
                            if n in mf.boundaries])
    Dsym = ubs.get_dofs(mf.boundaries['sym']).all('u^1')
    iy = Din.all('u^2')
    X = ubs.doflocs[:, iy]
    rho2 = (X[0] ** 2 + (X[2] - z_in) ** 2) / r_in ** 2
    x[iy] = -2 * np.clip(1 - rho2, 0, None)
    D = np.unique(np.concatenate([D_all, Dsym]))
    Kc, rhs, xI, I = condense(K, np.zeros_like(x), x=x, D=D)
    Iu = I[I < nu]; Ip = I[I >= nu] - nu
    assert np.all(np.diff(I) > 0)
    Ac = A[Iu][:, Iu].tocsr()
    comp = np.zeros(len(Iu), int)
    for k, idx in enumerate(ubs.split_indices()):
        comp[np.isin(Iu, idx)] = k
    Bnull = np.zeros((len(Iu), 3)); Bnull[np.arange(len(Iu)), comp] = 1.0
    ml = pyamg.smoothed_aggregation_solver(Ac, B=Bnull, max_coarse=400, symmetry='symmetric')
    Pu = ml.aspreconditioner(cycle='V')
    Mpd = 1.0 / Mp.diagonal()[Ip]
    nIu = len(Iu)

    def prec(r):
        out = np.empty_like(r)
        out[:nIu] = Pu @ r[:nIu]
        out[nIu:] = Mpd * r[nIu:]
        return out
    P = spla.LinearOperator(Kc.shape, matvec=prec)
    sol = np.zeros(Kc.shape[0])
    it = [0]
    bn = np.linalg.norm(rhs)
    for rep in range(8):
        sol, flag = spla.minres(Kc, rhs, x0=sol, M=P, rtol=1e-12, maxiter=400,
                                callback=lambda xk: it.__setitem__(0, it[0] + 1))
        res = np.linalg.norm(rhs - Kc @ sol) / bn
        if verbose:
            print('  minres restart', rep, 'iters', it[0], 'rel. residual', res, flush=True)
        if res < tol:
            break
    x[I] = sol
    u = x[:nu] * v_mean
    p = x[nu:] * MU * v_mean / 1e-3
    ub, pb = Basis(mf, eu, intorder=4), Basis(mf, ep, intorder=4)
    return ub, u, pb, p, dict(iters=it[0], flag=flag, ndof=len(x), rel_res=float(res), restarts=rep)


def wall_shear(mf, ub, u, bname='sph'):
    """Tangential traction |tau_t| (Pa) at quadrature points of the spheroid facets.
    Returns facet centroids (m), mean |tau_t| per facet, facet areas."""
    fb = FacetBasis(mf, ub.elem, facets=mf.boundaries[bname], intorder=3)
    uu = fb.interpolate(u)
    G = uu.grad                                   # (3,3,nf,nq)
    S = MU * (G + np.transpose(G, (1, 0, 2, 3)))
    n = fb.normals                                # outward from fluid = into spheroid
    t = np.einsum('ijfq,jfq->ifq', S, n)
    tn = np.einsum('ifq,ifq->fq', t, n)
    tt = t - tn * n
    mag = np.sqrt(np.einsum('ifq,ifq->fq', tt, tt))
    w = fb.dx
    tau = (mag * w).sum(1) / w.sum(1)
    cen = mf.p[:, mf.facets[:, mf.boundaries[bname]]].mean(1)
    return cen, tau, w.sum(1)



def supg_tau(m, basis, ucoef, D=None):
    """SUPG parameter per element and quadrature point (P1, optimal 1D formula)."""
    D = D_MED if D is None else D
    el = basis.tind
    P = m.p[:, m.t[:, el]]                                   # (3, 4, nel)
    vol = np.abs(np.einsum('ij,ij->j', P[:, 1] - P[:, 0], np.cross(P[:, 2] - P[:, 0], P[:, 3] - P[:, 0], axis=0))) / 6
    h = (12 * vol / np.sqrt(2)) ** (1 / 3)                   # edge of the regular tet of equal volume
    umag = np.sqrt(sum(u.value ** 2 for u in ucoef)) + 1e-30
    Pe = np.maximum(umag * h[:, None] / (2 * D), 1e-8)
    return h[:, None] / (2 * umag) * (1 / np.tanh(Pe) - 1 / Pe)


# ------------------------------------------------------------------ oxygen
def oxygen(m, uvert, t_end=12 * 3600, dirichlet=('inlet',), c_in=None, nsteps=48, dt0=5.0,
           record=None, verbose=False, robin=None):
    """Transient O2.  uvert: (3, nvertices) velocity at mesh vertices (zero in organoid).
    c_in(t) -> inlet concentration (default C0).  record(t, c) called after each step.
    Returns c at t_end and list of times."""
    e = ElementTetP1()
    b = Basis(m, e, intorder=2)
    bf = Basis(m, e, elements=m.subdomains['fluid'], intorder=2)
    bo = Basis(m, e, elements=m.subdomains['org'], intorder=2)
    ucoef = [bf.interpolate(uvert[i]) for i in range(3)]

    @BilinearForm
    def diff(c, q, w):
        return dot(grad(c), grad(q))

    @BilinearForm
    def conv(c, q, w):
        return (w['ux'] * grad(c)[0] + w['uy'] * grad(c)[1] + w['uz'] * grad(c)[2]) * q

    @BilinearForm
    def mass(c, q, w):
        return c * q

    @BilinearForm
    def upt(c, q, w):
        return w['k'] * c * q
    @BilinearForm
    def s_conv(c, q, w):
        ug_c = w['ux'] * grad(c)[0] + w['uy'] * grad(c)[1] + w['uz'] * grad(c)[2]
        ug_q = w['ux'] * grad(q)[0] + w['uy'] * grad(q)[1] + w['uz'] * grad(q)[2]
        return w['tau'] * ug_c * ug_q

    @BilinearForm
    def s_mass(c, q, w):
        return w['tau'] * c * (w['ux'] * grad(q)[0] + w['uy'] * grad(q)[1] + w['uz'] * grad(q)[2])
    tau = supg_tau(m, bf, ucoef)
    kw = dict(ux=ucoef[0], uy=ucoef[1], uz=ucoef[2], tau=tau)
    Kd = D_MED * asm(diff, bf) + D_ORG * asm(diff, bo)
    f_rob = np.zeros(m.nvertices)
    if robin is not None:                     # flux k (c0 - c) through a boundary (lid with a gap)
        name, k_lid = robin
        fbr = FacetBasis(m, e, facets=m.boundaries[name], intorder=2)
        Kd = Kd + k_lid * asm(mass, fbr)
        f_rob = k_lid * C0 * asm(LinearForm(lambda q, w: q), fbr)
    Kc = asm(conv, bf, **kw) + asm(s_conv, bf, **kw)
    M = asm(mass, b) + asm(s_mass, bf, **kw)
    Dn = np.unique(np.concatenate([b.get_dofs(m.boundaries[n]).all() for n in dirichlet if n in m.boundaries]
                                 + [np.array([], dtype=int)])).astype(int)
    c = np.full(m.nvertices, C0)
    # geometric time steps
    r = 1.0
    if nsteps > 1:
        from scipy.optimize import brentq
        f = lambda q: dt0 * (q ** nsteps - 1) / (q - 1) - t_end
        r = brentq(f, 1.0001, 3.0)
    dts = dt0 * r ** np.arange(nsteps)
    dts *= t_end / dts.sum()
    t = 0.0
    times = [0.0]
    if record:
        record(0.0, c)
    for dt in dts:
        t += dt
        cin = C0 if c_in is None else c_in(t)
        c_old = c.copy()
        for it in range(2):                       # Picard on the uptake coefficient
            cs = np.clip(c, 0, None)
            step = 0.5 * (1 + np.tanh((cs - S_CR) / (0.25 * S_CR)))
            kvert = VMAX * step / (KM + cs)
            Ku = asm(upt, bo, k=bo.interpolate(kvert))
            A = M / dt + Kd + Kc + Ku
            rhs = M @ c_old / dt + f_rob
            x0 = np.zeros_like(c); x0[Dn] = cin
            c = solve(*condense(A.tocsc(), rhs, x=x0, D=Dn)) if len(Dn) else solve(A.tocsc(), rhs)
        times.append(t)
        if record:
            record(t, c)
    return c, np.array(times)


def vertex_velocity(m, mf, vmap, ub, u):
    """P2 velocity -> (3, m.nvertices) at vertices of the full mesh (zero in the organoid)."""
    uv = np.zeros((3, m.nvertices))
    nd = ub.nodal_dofs                      # (3, nverts_fluid)
    uv[:, vmap] = u[nd]
    org_only = np.setdiff1d(np.unique(m.t[:, m.subdomains['org']]), vmap)
    uv[:, org_only] = 0.0
    return uv


def outlet_mixed_cup(m, uvert, c, name='outlet'):
    """Flow-weighted mean concentration over a boundary."""
    fb = FacetBasis(m, ElementTetP1(), facets=m.boundaries[name], intorder=2)
    un = sum(fb.interpolate(uvert[i]).value * fb.normals[i] for i in range(3))
    cc = fb.interpolate(c).value
    return float((cc * un * fb.dx).sum() / (un * fb.dx).sum())


def age(m, uvert):
    """Steady mean age of the fluid (s): u.grad(a) - D lap(a) = 1 in the fluid, a=0 at the inlet.
    Diffusion D_MED keeps the problem well posed; the organoid is excluded (no flow there)."""
    e = ElementTetP1()
    bf = Basis(m, e, elements=m.subdomains['fluid'], intorder=2)
    ucoef = [bf.interpolate(uvert[i]) for i in range(3)]

    @BilinearForm
    def a_form(c, q, w):
        return (D_MED * dot(grad(c), grad(q))
                + (w['ux'] * grad(c)[0] + w['uy'] * grad(c)[1] + w['uz'] * grad(c)[2]) * q)

    @BilinearForm
    def s_form(c, q, w):
        ug_c = w['ux'] * grad(c)[0] + w['uy'] * grad(c)[1] + w['uz'] * grad(c)[2]
        ug_q = w['ux'] * grad(q)[0] + w['uy'] * grad(q)[1] + w['uz'] * grad(q)[2]
        return w['tau'] * ug_c * ug_q

    @LinearForm
    def l_form(q, w):
        return q + w['tau'] * (w['ux'] * grad(q)[0] + w['uy'] * grad(q)[1] + w['uz'] * grad(q)[2])
    kw = dict(ux=ucoef[0], uy=ucoef[1], uz=ucoef[2], tau=supg_tau(m, bf, ucoef))
    A = asm(a_form, bf, **kw) + asm(s_form, bf, **kw)
    b = asm(l_form, bf, **kw)
    fl_nodes = np.unique(m.t[:, m.subdomains['fluid']])
    inner = np.setdiff1d(np.arange(m.nvertices), fl_nodes)          # organoid-only vertices
    D = np.unique(np.concatenate([Basis(m, e).get_dofs(m.boundaries['inlet']).all(), inner]))
    a = solve(*condense(A.tocsc(), b, D=D))
    return a
