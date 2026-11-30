# Reproducing the numerical results

This archive accompanies *When a noisy network just fits: Thermal onset of rigidity under geometric confinement* by Junkee Jeon and Yeoneung Kim. It contains the numerical code, stored outputs and the six figures used in the manuscript.

From the archive root, run these commands in Python 3.11:

```sh
python -m pip install -r code/requirements.txt
python code/experiments.py
python code/fixed_graph_contacts.py
python code/wall_response.py
python code/make_figures.py
```

The first three scripts write results to `code/results/` for the finite-box quadratures, fixed-graph comparison and wall response. The wall-response script saves both sides of the finite-box virial identity and their absolute residuals in `code/results/virial_check.csv` for four boxes on a three-node path. The fourth script redraws the fixed-graph, wall-response, crossover and spatial-response figures. The spatial-response figure uses the saved small-world rerun at `baseline/reproducibility/code/results/spatial.npz`, including all 780 estimates and the graph layout. The graph has 40 nodes, mean degree 4, rewiring probability 0.15, and graph seed 7. The fixed-graph results retain the full edge response vectors and numerical resistance and share checks for p = 2, 3, 5, 8. The regime figure uses the bundled PDF regenerated from the original six-node path experiment with updated regime labels. The single-contact response figure is the archived PDF. See `baseline/reproducibility/README.md` for the earlier scripts, inputs and reproduction commands.
