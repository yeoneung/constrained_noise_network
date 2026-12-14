"""Finite-box comparison of two contact locations on the same spring network."""

import csv
from dataclasses import dataclass
import json
from paths import RESULTS

import numpy as np
from scipy.integrate import quad
from scipy.stats import chi2, norm, rayleigh

SUMMARY = RESULTS / "fixed_graph_contacts.json"
CDF = RESULTS / "fixed_graph_cdf.csv"
EPSILON = 0.1
BATCHES = 12
DRAW_COUNT = 2**16
SEED = 20261129
CONTRAST_LEVEL = 1.5
OFFSETS = (-1.0, 0.0, 1.0)


@dataclass(frozen=True)
class Network:
    edges: np.ndarray
    paths: tuple
    leaves: tuple
    incidence: np.ndarray

    @property
    def n(self):
        return self.incidence.shape[1]

    @property
    def contact_pairs(self):
        return {"paths": (0, 1), "leaves": self.leaves}


def parallel_path_network(p):
    """p paths of 2p unit edges between 0 and 1, plus two leaves at 0."""
    if p < 2:
        raise ValueError("At least two paths are required")
    paths = tuple((0, *range(2 + k * (2 * p - 1), 2 + (k + 1) * (2 * p - 1)), 1) for k in range(p))
    first_leaf = 2 + p * (2 * p - 1)
    leaves = (first_leaf, first_leaf + 1)
    edges = np.array(
        [(i, j) for path in paths for i, j in zip(path, path[1:])] + [(0, v) for v in leaves]
    )
    incidence = np.zeros((len(edges), first_leaf + 2))
    incidence[np.arange(len(edges)), edges[:, 0]] = 1
    incidence[np.arange(len(edges)), edges[:, 1]] = -1
    return Network(edges, paths, leaves, incidence)


def gaussian_geometry(network):
    """Factor of the free Gaussian covariance and baseline edge variances."""
    laplacian = network.incidence.T @ network.incidence
    values, vectors = np.linalg.eigh(laplacian)
    factor = vectors[:, 1:] / np.sqrt(values[1:])
    return factor, np.sum((network.incidence @ factor) ** 2, axis=1)


def electrical_response(network, factor, pair):
    u, v = pair
    dipole = factor[u] - factor[v]
    resistance = dipole @ dipole
    current = network.incidence @ (factor @ dipole)
    shares = current**2 / resistance
    return float(resistance), shares


def cdf_counts(samples, weights, grid):
    # Bin i collects samples first visible in the CDF at grid[i].
    indices = np.searchsorted(grid, samples, side="left")
    return np.cumsum(np.bincount(indices, weights=weights, minlength=len(grid) + 1)[:-1])


def simulate(network, factor, baseline, contacts, z, rng):
    u, v = contacts
    resistance, shares = electrical_response(network, factor, contacts)
    lower = -np.ones(network.n)
    upper = np.ones(network.n)
    lower[u] = EPSILON * np.sqrt(resistance) * z
    upper[v] = 0
    energy_floor = max(0.0, z) ** 2
    z_mass = norm.pdf(z) - z * norm.sf(z)
    psi = norm.pdf(z) / z_mass
    above_floor_factor = psi - energy_floor

    s_grid = np.linspace(0, 4, 201)
    q_grid = np.linspace(0, 27, 271)
    s_cdf, q_cdf = np.zeros_like(s_grid), np.zeros_like(q_grid)
    total_weight, total_weight_sq = 0.0, 0.0
    batch_stats, batch_weights, batch_edges = [], [], []
    for _ in range(BATCHES):
        y = rng.standard_normal((DRAW_COUNT, network.n - 1)) @ factor.T
        high = np.min(upper - EPSILON * y, axis=1)
        low = np.max(lower - EPSILON * y, axis=1)
        weights = np.maximum(high - low, 0)
        mass = weights.sum()
        if not mass > 0:
            raise RuntimeError("Empty weighted Gaussian batch")
        contrast = (y[:, u] - y[:, v]) / np.sqrt(resistance)
        square = (y[:, network.edges[:, 0]] - y[:, network.edges[:, 1]]) ** 2
        above_floor = square.sum(axis=1) - energy_floor
        joint = (contrast <= CONTRAST_LEVEL) & (above_floor <= network.n)
        stats = np.column_stack((contrast, above_floor, joint))
        batch_stats.append(weights @ stats / mass)
        batch_edges.append(weights @ square / mass - baseline - energy_floor * shares)
        batch_weights.append(mass)
        total_weight += mass
        total_weight_sq += weights @ weights
        if z == 0:
            s_cdf += cdf_counts(contrast, weights, s_grid)
            q_cdf += cdf_counts(above_floor, weights, q_grid)

    statistics = np.average(batch_stats, weights=batch_weights, axis=0)
    errors = np.std(batch_stats, axis=0, ddof=1) / np.sqrt(BATCHES)
    edge_excess = np.average(batch_edges, weights=batch_weights, axis=0)
    edge_errors = np.std(batch_edges, axis=0, ddof=1) / np.sqrt(BATCHES)
    peak = int(np.argmax(shares))
    theory_peak = float(shares[peak] * above_floor_factor)
    mass_edge = edge_excess + baseline + energy_floor * shares
    joint_bound = network.n + energy_floor
    joint_lower = max(z, -np.sqrt(joint_bound))
    joint_upper = min(CONTRAST_LEVEL, np.sqrt(joint_bound))
    joint_limit = quad(
        lambda t: (t - z) * norm.pdf(t) * chi2.cdf(joint_bound - t * t, network.n - 2) / z_mass,
        joint_lower,
        joint_upper,
    )[0]
    theory = np.array([norm.sf(z) / z_mass, network.n - 1 + above_floor_factor, joint_limit])
    if np.any(np.abs(statistics - theory) > 6 * errors + 0.004):
        raise RuntimeError(
            f"Finite-domain statistics differ from their limits for {contacts}, z={z}"
        )
    if np.any(np.abs(edge_excess - above_floor_factor * shares) > 6 * edge_errors + 0.004):
        raise RuntimeError(f"Finite-domain edge response differs from theory for {contacts}, z={z}")

    record = {
        "contact_nodes": contacts,
        "z": z,
        "resistance": resistance,
        "effective_sample_size": float(total_weight**2 / total_weight_sq),
        "observables": {
            label: {"estimate": float(value), "batch_se": float(se), "limit": float(limit)}
            for label, value, se, limit in zip(
                ("mean_contrast", "mean_excess_energy", "joint_cdf"), statistics, errors, theory
            )
        },
        "edges": network.edges.tolist(),
        "theory_shares": shares.tolist(),
        "edge_excess_estimate": edge_excess.tolist(),
        "edge_excess_batch_se": edge_errors.tolist(),
        "peak_edge_excess": {
            "estimate": float(edge_excess[peak]),
            "batch_se": float(edge_errors[peak]),
            "limit": theory_peak,
        },
        "max_raw_edge_mean_square": float(mass_edge.max()),
    }
    curves = []
    if z == 0:
        s_cdf /= total_weight
        q_cdf /= total_weight
        for key, grid, observed, limit in (
            ("contrast", s_grid, s_cdf, rayleigh.cdf(s_grid)),
            ("energy", q_grid, q_cdf, chi2.cdf(q_grid, network.n)),
        ):
            record[f"{key}_cdf_max_error"] = float(np.max(np.abs(observed - limit)))
            if record[f"{key}_cdf_max_error"] > 0.012:
                raise RuntimeError(f"Unexpected {key} CDF deviation for {contacts}")
            curves.extend(
                {"observable": key, "threshold": value, "cdf": actual, "limit": expected}
                for value, actual, expected in zip(grid, observed, limit)
            )
    return record, curves


def check_graph_family():
    rows = []
    for p in (2, 3, 5, 8):
        network = parallel_path_network(p)
        factor, baseline = gaussian_geometry(network)
        r_paths, s_paths = electrical_response(network, factor, network.contact_pairs["paths"])
        r_leaves, s_leaves = electrical_response(network, factor, network.contact_pairs["leaves"])
        np.testing.assert_allclose(
            [r_paths, r_leaves, s_paths.sum(), s_leaves.sum()], [2, 2, 1, 1], rtol=0, atol=1e-10
        )
        np.testing.assert_allclose(
            s_paths, np.r_[np.full(2 * p * p, 1 / (2 * p * p)), 0, 0], rtol=0, atol=1e-10
        )
        np.testing.assert_allclose(
            s_leaves, np.r_[np.zeros(2 * p * p), 0.5, 0.5], rtol=0, atol=1e-10
        )
        np.testing.assert_allclose(
            [(baseline + s_paths).max(), (baseline + s_leaves).max()],
            [1.0, 1.5],
            rtol=0,
            atol=1e-10,
        )
        rows.append(
            {
                "paths": p,
                "nodes": network.n,
                "resistance": r_paths,
                "max_excess_share_ratio": float(s_leaves.max() / s_paths.max()),
            }
        )
    return rows


def main():
    RESULTS.mkdir(exist_ok=True)
    family = check_graph_family()
    network = parallel_path_network(2)
    factor, baseline = gaussian_geometry(network)
    cases = [(label, pair, z) for label, pair in network.contact_pairs.items() for z in OFFSETS]
    records, cdf_rows = [], []
    for (label, pair, z), seed in zip(cases, np.random.SeedSequence(SEED).spawn(len(cases))):
        record, curves = simulate(network, factor, baseline, pair, z, np.random.default_rng(seed))
        records.append({"location": label, **record})
        cdf_rows.extend({"location": label, **row} for row in curves)
    out = {
        "epsilon": EPSILON,
        "batches": BATCHES,
        "proposals_per_batch": DRAW_COUNT,
        "seed": SEED,
        "joint_cdf_thresholds": [CONTRAST_LEVEL, network.n],
        "family_checks": family,
        "cases": records,
    }
    SUMMARY.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    with CDF.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(cdf_rows[0]))
        writer.writeheader()
        writer.writerows(cdf_rows)
    for row in records:
        obs = row["observables"]
        peak = row["peak_edge_excess"]
        print(
            f'{row["location"]:6} z={row["z"]:+.0f}  ESS={row["effective_sample_size"]:.0f}'
            f'  peak={peak["estimate"]:.4f} +/- {peak["batch_se"]:.4f}'
            f'  joint={obs["joint_cdf"]["estimate"]:.4f}  limit={obs["joint_cdf"]["limit"]:.4f}'
        )
    print("Matched-resistance current shares and finite-box comparison passed.")


if __name__ == "__main__":
    main()
