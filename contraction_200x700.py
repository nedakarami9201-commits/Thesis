"""
Impedance change of a beating (contracting) spheroid, global mode (thesis Chapter 3).

New script; the lead-field solver (leadfield_200x700.py) is used unchanged as a
stationary conduction solver. At 10 kHz the frequency-domain simulation gives a
phase of about -0.002 deg, so the stationary solution equals the 10 kHz impedance.

For each base diameter d0 (0.5-1.0 mm) the grid is built once, refined for d0,
and kept fixed while the spheroid shrinks isotropically by 1, 2 and 5 % of its
diameter (it stays resting on the substrate). The organoid volume fraction of
each cell is computed with 10 x 10 x 10 sub-samples, so that a diameter change
of a few micrometres changes the conductivity smoothly rather than cell by cell.

Electrodes: two 200 um x 700 um macroelectrodes (global mode), inner gap 1.75 mm
(optimal from the lead-field analysis) and 1.0 mm (fabricated). No double layer.

    python contraction_200x700.py          -> contraction_impedance.csv + fig16_contraction_impedance.png
    python contraction_200x700.py --plot   -> figure only, from an existing CSV
Needs numpy, scipy, pyamg, pandas, matplotlib; leadfield_200x700.py in the same folder.
"""
import sys, time
from pathlib import Path
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import leadfield_200x700 as lf

BASE_SIZES = [500, 600, 700, 800, 900, 1000]
CONTRACTION_PCT = [0.0, 1.0, 2.0, 5.0]
GAPS = [1750, 1000]
NSUB = 10


def fraction(m, d):
    """Organoid volume fraction per cell for a sphere of diameter d on the substrate."""
    r = d / 2; xn, yn, zn = m.xn, m.yn, m.zn
    f = np.zeros(m.shape)
    ix = np.where((xn[1:] > -r) & (xn[:-1] < r))[0]
    iy = np.where(yn[:-1] < r)[0]
    iz = np.where(zn[:-1] < 2 * r)[0]
    s = (np.arange(NSUB) + 0.5) / NSUB
    X = xn[ix][:, None] + m.dx[ix][:, None] * s
    Y = yn[iy][:, None] + m.dy[iy][:, None] * s
    Z = zn[iz][:, None] + m.dz[iz][:, None] * s
    for a, i in enumerate(ix):                      # loop over x to limit memory
        R2 = (X[a][None, None, :, None, None] ** 2 + Y[:, None, None, :, None] ** 2
              + (Z[None, :, None, None, :] - r) ** 2)
        f[i, iy[:, None], iz[None, :]] = (R2 <= r * r).mean(axis=(2, 3, 4))
    return f


def impedance(m, cov, f):
    m.f = f
    m.sig = f * lf.SIG_ORG + (1 - f) * lf.SIG_MED
    phi, I_in, I_out, it = m.solve(cov)
    return 1.0 / (2 * I_in), abs(I_in - I_out) / I_in      # V = 1 V; x2 half domain


def main():
    rows = []
    for gap in GAPS:
        for d0 in BASE_SIZES:
            m, cov = lf.build(d0, gap, 'global', hf=10.0)     # grid fixed for this d0
            t = time.time()
            Z0 = None
            for c in CONTRACTION_PCT:
                d = d0 * (1 - c / 100)
                Z, cons = impedance(m, cov, fraction(m, d))
                Z0 = Z if c == 0 else Z0
                rows.append(dict(gap_um=gap, d0_um=d0, contraction_pct=c, d_um=d, Z_ohm=Z,
                                 dZ_ohm=Z - Z0, dZ_pct=100 * (Z - Z0) / Z0, cells=m.N, cons_err=cons))
            print(f'gap {gap} d0 {d0}: {time.time()-t:.0f} s, Z0 {Z0:.2f} ohm, '
                  + ', '.join(f"{r['contraction_pct']:g}% -> {r['dZ_ohm']:+.3f} ohm" for r in rows[-3:]),
                  flush=True)
            pd.DataFrame(rows).to_csv(HERE / 'contraction_impedance.csv', index=False)


def plot():
    """Figure from contraction_impedance.csv -> fig16_contraction_impedance.png"""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 9, 'legend.fontsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
                         'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False,
                         'axes.titlelocation': 'left', 'savefig.dpi': 400, 'savefig.bbox': 'tight'})
    c = pd.read_csv(HERE / 'contraction_impedance.csv')
    fig, axs = plt.subplots(1, 2, figsize=(6.0, 2.5), constrained_layout=True)
    cols = [plt.cm.Blues(v) for v in np.linspace(0.4, 0.95, len(BASE_SIZES))]
    for d0, col in zip(BASE_SIZES, cols):
        s = c[(c.gap_um == 1750) & (c.d0_um == d0)]
        axs[0].plot(s.contraction_pct, s.dZ_ohm, '-o', ms=3, color=col, lw=1.2)
        axs[0].text(5.15, s.dZ_ohm.iloc[-1], f'{d0/1000:.1f} mm', fontsize=7, va='center', color=col)
    axs[0].set_xlabel('Contraction (% of diameter)'); axs[0].set_ylabel('Δ|Z| (Ω)')
    axs[0].set_title('Optimal gap (1.75 mm)'); axs[0].set_xlim(-0.2, 6.0)
    for gap, col, name in [(1000, '#1F77B4', 'fabricated, 1.0 mm'), (1750, '#7B3294', 'optimal, 1.75 mm')]:
        s = c[(c.gap_um == gap) & (c.contraction_pct == 2.0)]
        axs[1].plot(s.d0_um / 1000, s.dZ_pct, '-o', ms=3.5, color=col, label=name)
    axs[1].set_xlabel('Relaxed diameter (mm)'); axs[1].set_ylabel('Δ|Z| / |Z| (%)')
    axs[1].set_title('2 % contraction, both gaps'); axs[1].legend(loc='lower left')
    fig.savefig(HERE / 'fig16_contraction_impedance.png'); plt.close(fig)


if __name__ == '__main__':
    if '--plot' in sys.argv:
        plot()
    else:
        main(); plot()
