"""Verification of the oxygen solver against the analytic steady solution for a consuming
sphere (first-order uptake k1 = VMAX/KM, valid for c << KM) inside a ball of medium whose
outer surface is held at c0.  Writes cases/verify_o2.npz."""
import os
import tempfile
import sys
import numpy as np
import gmsh

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fem  # noqa: E402

RS, RO = 0.25, 3.0          # mm


def mesh(path, h_s=0.03, h_b=0.3):
    gmsh.initialize(); gmsh.option.setNumber('General.Terminal', 0)
    occ = gmsh.model.occ
    b = occ.addSphere(0, 0, 0, RO); s = occ.addSphere(0, 0, 0, RS)
    occ.fragment([(3, b)], [(3, s)]); occ.synchronize()
    vols = gmsh.model.getEntities(3)
    org = [v for v in vols if abs(occ.getMass(*v) - 4 / 3 * np.pi * RS ** 3) < 1e-4]
    flu = [v for v in vols if v not in org]
    gmsh.model.addPhysicalGroup(3, [v[1] for v in flu], 1)
    gmsh.model.addPhysicalGroup(3, [v[1] for v in org], 2)
    sb = gmsh.model.getBoundary(org, oriented=False)
    ob = [e for e in gmsh.model.getBoundary(vols, combined=True, oriented=False)]
    gmsh.model.addPhysicalGroup(2, [e[1] for e in ob], 14)
    gmsh.model.addPhysicalGroup(2, [e[1] for e in sb], 16)
    f = gmsh.model.mesh.field
    f.add('Distance', 1); f.setNumbers(1, 'SurfacesList', [e[1] for e in sb])
    f.add('Threshold', 2); f.setNumber(2, 'InField', 1)
    for k, v in dict(SizeMin=h_s, SizeMax=h_b, DistMin=0.05, DistMax=1.5).items():
        f.setNumber(2, k, v)
    f.setAsBackgroundMesh(2)
    for o in ('Mesh.MeshSizeExtendFromBoundary', 'Mesh.MeshSizeFromPoints', 'Mesh.MeshSizeFromCurvature'):
        gmsh.option.setNumber(o, 0)
    gmsh.model.mesh.generate(3)
    gmsh.option.setNumber('Mesh.MshFileVersion', 2.2)
    gmsh.write(path); gmsh.finalize()


def analytic(r_mm, k1):
    rs, ro = RS * 1e-3, RO * 1e-3
    phi = np.sqrt(k1 / fem.D_ORG)
    g = lambda r: np.sinh(phi * r) / r
    dg = lambda r: (phi * np.cosh(phi * r) * r - np.sinh(phi * r)) / r ** 2
    # unknowns A, alpha, beta
    M = np.array([[0, 1, 1 / ro],
                  [g(rs), -1, -1 / rs],
                  [fem.D_ORG * dg(rs), 0, fem.D_MED / rs ** 2]])
    A, al, be = np.linalg.solve(M, [fem.C0, 0, 0])
    r = np.asarray(r_mm) * 1e-3
    return np.where(r < rs, A * g(np.maximum(r, 1e-12)), al + be / np.maximum(r, 1e-12))


if __name__ == '__main__':
    k1 = fem.VMAX / fem.KM                  # 1/s, first-order limit of the real kinetics
    fem.KM, fem.VMAX, fem.S_CR = 1e4, k1 * 1e4, 1e-9
    out = {}
    for lab, hs, hb in (('coarse', 0.05, 0.4), ('medium', 0.03, 0.35), ('fine', 0.018, 0.35)):
        p = os.path.join(tempfile.gettempdir(), f'verify_{lab}.msh')
        mesh(p, hs, hb)
        m = fem.load(p)
        c, t = fem.oxygen(m, np.zeros((3, m.nvertices)), t_end=4e5, dirichlet=('top',), nsteps=16)
        from skfem import Basis, ElementTetP1
        r = np.linspace(0, 1.0, 101)
        P = Basis(m, ElementTetP1()).probes(np.vstack([r, 0 * r, 0 * r]) * 1e-3)
        cn = P @ c
        ca = analytic(r, k1)
        err = np.max(np.abs(cn - ca)) / fem.C0
        out[lab] = dict(r=r, num=cn, ana=ca, err=err, nvert=m.nvertices)
        print(lab, 'nvert', m.nvertices, 'centre num/ana', cn[0], ca[0], 'max err/c0', err, flush=True)
    np.savez(os.path.join(HERE, 'cases', 'verify_o2.npz'),
             **{f'{k}_{q}': v[q] for k, v in out.items() for q in ('r', 'num', 'ana', 'err', 'nvert')})
