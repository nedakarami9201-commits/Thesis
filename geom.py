"""Spheractor geometry (single well, half domain) built with gmsh/OpenCASCADE.

All dimensions in mm, taken from the SolidWorks STEP files of the thesis:
  well     : U-bottom (rational quadratic B-spline, lowest point z=-3.15) joined at
             z=0.0985 (r=3.0) to a conical wall widening to r=3.4 at the lid (z=7)
  spheroid : centre (0, 0, -2.14); radius 0.25 (0.5 mm) or 0.5 (1 mm)
  ports    : tubes along y.  Inlet on the +y side, outlet on the -y side.
     'sph'    Spheractor      inlet d=1 mm at z=0, outlet d=2 mm at z=5
     'same'   offset, equal   inlet d=1 mm at z=0, outlet d=1 mm at z=5
     'linear' commercial      inlet d=1 mm at z=5.031, outlet d=1 mm at z=5
     'control' static U-bottom well, no ports, open top
The well axis is moved to x=y=0 (STEP: x=y=6).  The mesh covers the half x>=0
(mirror symmetry about the plane through inlet, spheroid and outlet).
"""
import os
import tempfile
import numpy as np

Z_TOP, Z_JOIN, R_JOIN, R_TOP = 7.0, 0.0985, 3.0, 3.4
BOT_CTRL = (2.8344, -2.7581, 0.77268)        # conic control point and weight
Z_BOT = -3.15
SPH_C = (0.0, 0.0, -2.14)
PORTS = {
    'sph':    dict(zin=0.0,   rin=0.5, zout=5.0, rout=1.0),
    'same':   dict(zin=0.0,   rin=0.5, zout=5.0, rout=0.5),
    'linear': dict(zin=5.031, rin=0.5, zout=5.0, rout=0.5),
}
Y_IN, Y_OUT = 7.5, -7.5                       # tube ends (STEP: 13.5 and -1.5)


def wall_radius(z):
    z = np.asarray(z, float)
    return R_JOIN + (z - Z_JOIN) * (R_TOP - R_JOIN) / (Z_TOP - Z_JOIN)


def bottom_profile(n=200):
    """(r, z) of the rational quadratic U-bottom from the join down to the axis."""
    P0, P2 = np.array([R_JOIN, Z_JOIN]), np.array([0.0, Z_BOT])
    P1, w = np.array(BOT_CTRL[:2]), BOT_CTRL[2]
    t = np.linspace(0, 1, n)[:, None]
    b0, b1, b2 = (1 - t) ** 2, 2 * t * (1 - t) * w, t ** 2
    return (b0 * P0 + b1 * P1 + b2 * P2) / (b0 + b1 + b2)


def build(config, d_sph, h_sph=None, h_tube=0.12, h_bulk=0.32, half=True, path=None):
    """Mesh one well.  Returns path of the .msh file.
    Physical groups: volumes 1 fluid, 2 organoid; surfaces 11 inlet, 12 outlet,
    13 symmetry, 14 top, 15 walls, 16 spheroid surface."""
    import gmsh
    r_s = d_sph / 2
    if h_sph is None:
        h_sph = 0.03 if d_sph <= 0.5 else 0.045
    gmsh.initialize()
    gmsh.option.setNumber('General.Terminal', 0)
    occ = gmsh.model.occ
    # --- well: revolve the (r,z) profile about z
    p_ax_b = occ.addPoint(0, 0, Z_BOT)
    p_ctrl = occ.addPoint(BOT_CTRL[0], 0, BOT_CTRL[1])
    p_join = occ.addPoint(R_JOIN, 0, Z_JOIN)
    p_top = occ.addPoint(R_TOP, 0, Z_TOP)
    p_ax_t = occ.addPoint(0, 0, Z_TOP)
    c_bot = occ.addBSpline([p_join, p_ctrl, p_ax_b], degree=2, weights=[1.0, BOT_CTRL[2], 1.0])
    l_wall = occ.addLine(p_join, p_top)
    l_top = occ.addLine(p_top, p_ax_t)
    l_ax = occ.addLine(p_ax_t, p_ax_b)
    loop = occ.addCurveLoop([l_wall, l_top, l_ax, c_bot])
    surf = occ.addPlaneSurface([loop])
    well = occ.revolve([(2, surf)], 0, 0, 0, 0, 0, 1, 2 * np.pi)
    well = [e for e in well if e[0] == 3]
    parts = list(well)
    if config != 'control':
        P = PORTS[config]
        tin = occ.addCylinder(0, Y_IN, P['zin'], 0, -(Y_IN - 1.0), 0, P['rin'])
        tout = occ.addCylinder(0, Y_OUT, P['zout'], 0, (-1.0 - Y_OUT), 0, P['rout'])
        fused, _ = occ.fuse(parts, [(3, tin), (3, tout)])
        parts = fused
    sph = occ.addSphere(*SPH_C, r_s)
    out, _ = occ.fragment(parts, [(3, sph)])
    if half:
        box = occ.addBox(-10, -20, -10, 10, 40, 30)
        occ.cut(occ.getEntities(3), [(3, box)])
    occ.synchronize()
    vols = gmsh.model.getEntities(3)
    org = [v for v in vols if abs(occ.getMass(*v) - (4 / 3 * np.pi * r_s ** 3) / (2 if half else 1)) < 1e-3]
    flu = [v for v in vols if v not in org]
    gmsh.model.addPhysicalGroup(3, [v[1] for v in flu], 1)
    gmsh.model.addPhysicalGroup(3, [v[1] for v in org], 2)
    # --- classify boundary surfaces by their centre of mass
    groups = {11: [], 12: [], 13: [], 14: [], 15: [], 16: []}
    org_b = {s[1] for s in gmsh.model.getBoundary(org, oriented=False)}
    all_b = {s[1] for s in gmsh.model.getBoundary(vols, combined=False, oriented=False)}
    for s in sorted(all_b):
        cx, cy, cz = occ.getCenterOfMass(2, s)
        bb = gmsh.model.getBoundingBox(2, s)
        if s in org_b and not (half and abs(bb[0]) < 1e-4 and abs(bb[3]) < 1e-4):
            groups[16].append(s)
        elif half and abs(bb[0]) < 1e-4 and abs(bb[3]) < 1e-4:
            groups[13].append(s)
        elif abs(bb[1] - Y_IN) < 1e-6 and abs(bb[4] - Y_IN) < 1e-6:
            groups[11].append(s)
        elif abs(bb[1] - Y_OUT) < 1e-6 and abs(bb[4] - Y_OUT) < 1e-6:
            groups[12].append(s)
        elif abs(bb[2] - Z_TOP) < 1e-6 and abs(bb[5] - Z_TOP) < 1e-6:
            groups[14].append(s)
        else:
            groups[15].append(s)
    for k, v in groups.items():
        if v:
            gmsh.model.addPhysicalGroup(2, v, k)
    # --- size field: fine at the spheroid, medium in tubes, coarse in bulk
    f = gmsh.model.mesh.field
    f.add('Distance', 1); f.setNumbers(1, 'SurfacesList', groups[16]); f.setNumber(1, 'Sampling', 60)
    f.add('Threshold', 2); f.setNumber(2, 'InField', 1)
    f.setNumber(2, 'SizeMin', h_sph); f.setNumber(2, 'SizeMax', h_bulk)
    f.setNumber(2, 'DistMin', 0.05); f.setNumber(2, 'DistMax', 2.0)
    fields = [2]
    if config != 'control':
        P = PORTS[config]
        # tubes only (outside the well cone)
        f.add('Box', 4)
        for k, v in dict(VIn=h_tube, VOut=h_bulk, XMin=-1.2, XMax=1.2, YMin=2.4, YMax=Y_IN,
                         ZMin=P['zin'] - 0.7, ZMax=P['zin'] + 0.7, Thickness=0.3).items():
            f.setNumber(4, k, v)
        f.add('Box', 5)
        for k, v in dict(VIn=h_tube * P['rout'] / 0.5, VOut=h_bulk, XMin=-1.2, XMax=1.2, YMin=Y_OUT,
                         YMax=-2.4, ZMin=P['zout'] - 1.2, ZMax=P['zout'] + 1.2, Thickness=0.3).items():
            f.setNumber(5, k, v)
        fields += [4, 5]
    f.add('Min', 9); f.setNumbers(9, 'FieldsList', fields); f.setAsBackgroundMesh(9)
    for o in ('Mesh.MeshSizeExtendFromBoundary', 'Mesh.MeshSizeFromPoints', 'Mesh.MeshSizeFromCurvature'):
        gmsh.option.setNumber(o, 0)
    gmsh.option.setNumber('Mesh.Algorithm3D', 10)      # HXT
    gmsh.option.setNumber('Mesh.Optimize', 1)
    gmsh.model.mesh.generate(3)
    gmsh.option.setNumber('Mesh.MshFileVersion', 2.2)
    path = path or os.path.join(tempfile.gettempdir(), f'{config}_{d_sph}.msh')
    gmsh.write(path)
    info = dict(vol_fluid=sum(occ.getMass(*v) for v in flu), vol_org=sum(occ.getMass(*v) for v in org),
                ntet=len(gmsh.model.mesh.getElementsByType(4)[0]),
                groups={k: len(v) for k, v in groups.items()})
    gmsh.finalize()
    return path, info
