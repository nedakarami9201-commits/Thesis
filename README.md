# Spheractor simulations (thesis Chapter 4)

Python re-implementation of the Spheractor flow, shear-stress and oxygen simulations:
single wells (static U-bottom control, Spheractor, offset ports with equal diameters,
commercial-style ports) and eight-well series chains.

## Files

| File | Purpose |
|---|---|
| `geom.py` | Builds the half-well geometry and tetrahedral mesh with Gmsh/OpenCASCADE. All dimensions come from the SolidWorks STEP files. |
| `fem.py` | Finite-element solvers (scikit-fem): Stokes flow (Taylor–Hood P2–P1, MINRES + AMG), wall shear stress, mean fluid age, and transient oxygen convection–diffusion with Michaelis–Menten uptake. |
| `run_sph.py` | The campaign: `flow`, `control`, `single [designs]`, `chain <velocity>`, `flowfine`. |
| `verify_o2.py` | Checks the oxygen solver against the analytical steady solution for a consuming sphere. |
| `make_sph_figures.py` | All figures (PNG) and their data tables (CSV). |

## Environment

Python ≥ 3.10 with `gmsh` (with OpenCASCADE), `scikit-fem`, `meshio`, `pyamg`, `numpy`, `scipy`, `matplotlib`, `pandas`.
With conda: `conda install -c conda-forge gmsh python-gmsh scikit-fem meshio pyamg numpy scipy matplotlib pandas`.

## Running

```bash
python run_sph.py flow          # 3 designs x 2 spheroid sizes (about 3-4 min each)
python run_sph.py flowfine      # finer mesh for the shear-stress convergence check
python run_sph.py control       # static well, oxygen over 12 h
python run_sph.py single        # 3 designs x 2 sizes x 5 inlet velocities
python run_sph.py chain 1e-5    # 8-well chains at one inlet velocity (repeat for 1e-6)
python verify_o2.py
python make_sph_figures.py fig_flow fig_shear fig_age fig_oxygen_fields fig_oxygen_time_profiles fig_config fig_chain_profiles fig_chain_summary fig_verification
```

Results are written to `cases/` (npz) and figures to `figs/`.

## Model summary

* Medium: ρ = 993 kg/m³, μ = 6.9e-4 Pa·s, D = 3e-9 m²/s. Organoid: D = 1.07e-9 m²/s,
  OCR·ρ = 6.93e-3 mol/m³/s, Km = 0.201 mol/m³ (Magliaro et al. 2019). c0 = 0.2 mol/m³.
* Mean inlet velocity 1e-7 to 1e-5 m/s in the 1 mm inlet (five log-spaced values),
  that is, 0.0047 to 0.47 µL/min.
* Stokes flow is linear: each geometry is solved once at 1e-5 m/s and scaled.
* Perfused wells are sealed by the lid; the static well is open to air (c = c0 at its surface).
  The 2 mm bottom opening for the MEA is closed.
* Eight-well chains: in series every well carries the same flow, so each well uses the flow field
  of the single well; the outlet concentration of well k is passed through a 1D model of
  the connector to the inlet of well k+1.
