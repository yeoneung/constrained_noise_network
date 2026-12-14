# Entropic wall forces and elastic energy distribution in confined spring networks

**Junkee Jeon and Yeoneung Kim**

[Software version 1.1.0](pre/) · [Project repository](https://github.com/yeoneung/constrained_noise_network)

This repository contains the code, graph realizations, numerical results and seven figures for the manuscript. The calculations compare the force and stiffness at opposing stops with the distribution of elastic energy across individual springs.

[Figures](pre/figures/) · [Numerical data](pre/results/) · [Graph inputs](pre/graphs/) · [Methods and file guide](pre/README.md)

## Reproduce the results

From the repository root, create a Python 3.11 environment and check the saved data.

~~~sh
python3.11 -m venv pre/.venv
source pre/.venv/bin/activate
python -m pip install -r pre/requirements.txt
python pre/reproduce.py verify
~~~

The commands above use a shell on macOS or Linux. On Windows, create the environment with `py -3.11 -m venv pre\.venv` and activate it with `pre\.venv\Scripts\Activate.ps1` in PowerShell.

| Command | Result |
| --- | --- |
| `python pre/reproduce.py verify` | Check the saved calculations without resampling |
| `python pre/reproduce.py figures` | Draw all seven figures using saved data and the analytical response functions |
| `python pre/reproduce.py networks` | Repeat the comparison of 300 graphs and the sampling at finite temperature for Figure 6 |
| `python pre/reproduce.py all` | Rerun the quadrature, sampling and graph calculations, check the results and redraw all figures |

New calculations and figures are written under `pre/output/`. Each run replaces its own previous outputs. The supplied data and original PDFs remain unchanged. The scripts use a noninteractive Matplotlib backend and require no TeX installation.

## Numerical checks

At a resistance tolerance of 0.1%, 57 of 609 comparisons on the reference network give a ratio of at least two between the largest edge shares of the energy increase. The median fractions over 100 graphs in each ensemble are 10.8% for the model of Watts and Strogatz, 15.3% for connected graphs drawn from G(40,80), and 0.10% for random regular graphs of degree four.

[Figure 6](pre/figures/fig06_networks.pdf) also shows an independent finite temperature calculation for two selected contact pairs on the reference graph. The measured ratio of the largest local energy increments is 3.885 ± 0.011 at noise length 0.10. The comparison concerns the increase over the free mean on each edge.

## Provenance and citation

The [pre/](pre/) directory contains all files required to reproduce the current study. The [earlier snapshot](https://github.com/yeoneung/constrained_noise_network/tree/reproducibility-v1.0.0/reproducibility) preserves the original data and scripts used for the first five figures and the appendix. The present directory also includes the new network comparison. See [CITATION.cff](CITATION.cff) for author and software metadata. When reporting a reproduction, record the commit used.
