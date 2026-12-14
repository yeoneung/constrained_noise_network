# Numerical methods and files for version 1.1.0

All paths here are relative to this directory. The only inputs required for a full run are the pinned [Python packages](requirements.txt), source files, graph lists and saved reference data in this directory. Use `python reproduce.py verify` for a quick check or `python reproduce.py all` to repeat the experiments. Both commands use the paths of the scripts to locate files.

The verification step checks all archived graph inputs, numerical results and figure PDFs against [SHA256SUMS](SHA256SUMS) before testing the numerical identities. Text files use LF line endings for the checksum. The output folder is excluded.

## Figure index

| Paper | Calculation | Code in `src/` | Saved results |
| --- | --- | --- | --- |
| [Figure 1](figures/fig01_contacts.pdf) | Ten nodes, two contact locations | `fixed_graph_contacts.py` | [Edge estimates](results/fixed_graph_contacts.json), [CDFs](results/fixed_graph_cdf.csv) |
| [Figure 2](figures/fig02_regimes.pdf) | Three confinement regimes on a path with six nodes | `spatial.py`, `plot_regimes.py` | [Samples](results/schematic.npz) |
| [Figure 3](figures/fig03_response.pdf) | Contact density, second moment and variance | `core.py`, `plot_response.py` | Analytical expressions evaluated on a grid |
| [Figure 4](figures/fig04_wall.pdf) | Wall force and stiffness from finite differences and moments | `wall_response.py` | [Wall response](results/wall_response.csv), [virial checks](results/virial_check.csv) |
| [Figure 5](figures/fig05_spatial.pdf) | Pairwise displacement moments for a single contact pair | `spatial.py`, `samplers.py` | [Spatial moments](results/spatial.npz) |
| [Figure 6](figures/fig06_networks.pdf) | Similar resistances, graph statistics and finite temperature comparisons | `networks.py`, `plot_networks.py` | [Graph statistics](results/statistics.csv), [sampling estimates](results/mc.csv) |
| [Figure 7](figures/fig07_geometry.pdf) | Wall activation and coupled neutral directions | `geometry.py` | [Moments](results/activation_moments.csv), [mixture](results/neutral_mixture.csv), [summary](results/summary.json) |

`plot_results.py` draws Figures 1, 4, 5 and 7. Further checks for the appendix are in [activation_cdf.csv](results/activation_cdf.csv) and [neutral_fixed_polytope.csv](results/neutral_fixed_polytope.csv). The original manuscript PDFs are in `figures/`. Recreated figures appear in `output/figures/`. Matplotlib draws the labels for Figures 2 and 3 locally, so font metrics can differ from the typeset originals. The Figure 2 sample array was regenerated from the path experiment using seed 7.

## Graph calculations

Node labels in the files run from 0 to 39 for the networks in Figures 5 and 6. Each row of [reference_edges.txt](graphs/reference_edges.txt) specifies a unit spring. This is the graph generated with seed 7 for Figure 5. It is separate from the 300 graphs used to estimate ensemble medians. Each row of [graphs.txt](graphs/graphs.txt) gives the graph seed and two edge endpoints.

| Model | Seeds | Parameters |
| --- | --- | --- |
| Watts and Strogatz | 10000 through 10099 | Degree parameter 4 and rewiring probability 0.15 |
| Uniform G(40,80) | 20000 through 20099 | 40 nodes and 80 edges |
| Random regular | 30000 through 30099 | 40 nodes of degree 4 |

All graphs are connected. The generator discards disconnected draws. To regenerate only the 300 graph lists and graph statistics, use `python src/networks.py --generate --only graphs`. Compare `output/results/graphs.txt` to the supplied list. For ordinary reruns, the stored edge lists fix the realizations across software versions.

For each contact pair, the code grounds one node, solves the Laplacian system and computes the share of the increase in mean energy on each spring. The shares sum to one. [contacts.csv](results/contacts.csv) records the largest share and its edge for all 780 contact pairs on the reference graph. [comparisons.csv](results/comparisons.csv) retains comparisons within 1% resistance difference. The field `d` is the larger resistance divided by the smaller one, minus one. The field `ratio` is the larger maximum share divided by the smaller one.

In [statistics.csv](results/statistics.csv), `matched` counts comparisons with `d` at or below a cumulative tolerance, and `doubled` counts those with a ratio of at least two. The columns beginning with `nonadj` restrict both contact pairs to nonadjacent nodes. Each graph contributes one fraction to the median and interquartile range. The fields `d` and `tolerance` are fractions, so 0.001 denotes 0.1%.

## Finite temperature estimates

For Figure 6, contacts A = (5, 19) and B = (24, 26) attain the maximum ratio at a tolerance of 0.001 on the reference graph. Sampling uses 128 independent batches of 131072 draws per contact. The same draws are used across noise lengths within each contact. The two contacts use separate streams with seed components 14273, contact index and batch index.

- [mc.csv](results/mc.csv) gives F divided by the product of spring stiffness scale and noise length, stiffness K divided by the spring stiffness scale, and the normalized edge increment `delta`. The latter equals mean squared extension divided by squared noise length, minus free edge resistance. The suffix `_se` denotes one standard error over batches.
- [mc_batches.csv](results/mc_batches.csv) gives the per batch estimates, the summed slice weights divided by the noise length and the effective sample sizes.
- [mc_edges.csv](results/mc_edges.csv) lists the increments for all 80 edges at each noise length. Figure 6 uses the maximizing edges predicted by the limiting theory and propagates the independent standard errors through ratios of means.

## Numerical reproducibility

The saved estimates are those used in the manuscript. Figure 1 uses seed 20261129. Figure 5 uses stream 2 of the first three streams spawned from 20261029. Different eigenvector bases can change sampled values even at the same seed. Compare statistical estimates using the reported uncertainties. The checks in [check_results.py](src/check_results.py) also test the resistance counts, virial identity, force and stiffness quadratures, and selected moment identities. All simulations run locally on the CPU.

### Check in a clean Python 3.11 environment

With the versions in [requirements.txt](requirements.txt), regenerating the graphs recovered the supplied edge lists. All six CSV files for Figure 6 matched the archived tables exactly in the test run. The spatial moment arrays for Figure 5 also matched. Some Figure 1 estimates varied with the numerical environment. For the six contact and offset combinations, the largest change in the estimated peak increment was 0.84 times the quadrature sum of the two reported standard errors. This comparison describes numerical variation across runs with a common seed.

To inspect the differences, compare `results/fixed_graph_contacts.json` and `output/results/fixed_graph_contacts.json` after running `python reproduce.py all`. For each matching location and offset, the field `peak_edge_excess` contains the estimate, its batch standard error and the limiting value.
