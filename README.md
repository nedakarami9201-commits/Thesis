# Chapter 3: lead-field design of a bifunctional microelectrode array

Simulations of a planar MEA with two 200 µm × 700 µm macroelectrodes and nine 30 µm
microelectrodes, sensing a 3D cardiac organoid. All problems are solved with a cell-centred
finite-volume method on a graded grid (NumPy, SciPy, PyAMG).

## Files

| File | Purpose |
|---|---|
| `leadfield_200x700.py` | Lead-field analysis (Helmholtz reciprocity): uniformity CV and sensitivity ratio S against electrode gap and organoid size; solver verification. Also provides the grid and geometry helpers used by the other scripts |
| `frequency_domain_200x700.py` | Impedance spectra (10 kHz – 10 MHz), potential and current density in global (macro–macro) and local (micro–macro) mode; optional double layer (20 µF/cm²) |
| `make_fd_figures.py` | Figures and one CSV per figure from the frequency-domain cases |
| `contraction_200x700.py` | Impedance change of a contracting organoid (1, 2 and 5 % isotropic shrinkage) |

## Model

| Item | Value |
|---|---|
| Well (medium) | 4 mm × 4 mm × 1.5 mm, σ = 1.5 S/m, εr = 80, insulating walls and top |
| Organoid | sphere resting on the substrate, 0.5–1.0 mm, σ = 0.1 S/m, εr = 50 |
| Macroelectrodes | 200 µm × 700 µm, inner gap 0.25–2.5 mm (fabricated: 1.0 mm) |
| Microelectrode | 30 µm |
| Uniformity criterion | CV ≤ 0.30 |

Only half of the domain is solved, using mirror symmetry.

## Run

```bash
python leadfield_200x700.py --quick        # one case, about 20 s: checks the installation
python leadfield_200x700.py                # gap sweep, verification and figures (about 10 min)
python frequency_domain_200x700.py         # all frequency-domain cases (about 1.5–2 h), resumable
python frequency_domain_200x700.py --only g1000_global_d500
python frequency_domain_200x700.py --part 1/2   # split the cases over machines
python make_fd_figures.py                  # figures into fd_figures/
python contraction_200x700.py              # contraction cases (about 30 min) + figure
python contraction_200x700.py --plot       # figure only, from the CSV
```

## Outputs (next to the scripts)

- `leadfield_sweep_200x700.csv`, `fig_leadfield_maps_200x700.png`, `fig_cv_s_vs_gap_200x700.png`,
  `fig_solver_verification_200x700.png` (spreading resistance of a disc against 1/(4σa),
  reciprocity against a direct simulation, grid independence)
- `fd_cases/*.npz` (one file per case) and `fd_figures/*.png|csv`
- `contraction_impedance.csv`, `fig16_contraction_impedance.png`

## Limits

Electrodes are ideal conductors unless the double layer is switched on; contraction is modelled as
uniform shrinkage; measurement noise is not simulated.
