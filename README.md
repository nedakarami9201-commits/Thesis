# PhD thesis code: cardiotoxicity in 3D cardioids

Analysis and simulation code for the PhD thesis of Neda Karami, Faculty of Electrical
Engineering and Information Technology, TU Wien.

| Folder | Thesis chapter | What it does |
|---|---|---|
| [`ch2_llsm/`](ch2_llsm) | Chapter 2: Lattice light-sheet microscopy of atrial cardioids | Action-potential analysis of FluoVolt recordings: beat detection, PCHIP diastolic baseline, ΔF/F, APD50/80/90, beating rate, quality rules, figures |
| [`ch3_leadfield/`](ch3_leadfield) | Chapter 3: Bifunctional microelectrode array | Lead-field (sensitivity) analysis with CV and S, frequency-domain impedance, potential and current density, contraction-induced impedance change; finite-volume solver |
| [`ch4_spheractor/`](ch4_spheractor) | Chapter 4: Spheractor perfusion bioreactor | Stokes flow, wall shear stress, mean fluid age and oxygen transport in single wells and eight-well chains; finite-element solver |

Each folder has its own README with the model, the commands and the outputs.

## Installation

Python 3.10 or newer.

```bash
git clone https://github.com/<user>/phd-thesis-code.git
cd phd-thesis-code
pip install -r requirements.txt            # Chapters 2 and 3
```

Chapter 4 also needs Gmsh with OpenCASCADE and scikit-fem. Conda is the easiest route:

```bash
conda install -c conda-forge gmsh python-gmsh scikit-fem meshio pyamg numpy scipy matplotlib pandas
```

## Quick start

```bash
# Chapter 2 (needs the exported LLSM traces, see ch2_llsm/README.md)
cd ch2_llsm && python run_llsm.py --data "path/to/Videos CSV" --out out

# Chapter 3
cd ch3_leadfield && python leadfield_200x700.py --quick     # one case, about 20 s

# Chapter 4
cd ch4_spheractor && python verify_o2.py                    # solver check against the analytical solution
```

## Data

The LLSM traces of Chapter 2 are not part of this repository. <!-- TODO: add a Zenodo DOI for the data -->
Chapters 3 and 4 need no input data: all geometry and material parameters are defined in the code.

## Use of AI tools

The code was written with the help of Claude (Anthropic), following the models, methods and
parameters defined by the author. All results were checked by the author.

## Citation

If you use this code, please cite the thesis (see `CITATION.cff`) and the related papers.

## Licence

MIT, see `LICENSE`.
