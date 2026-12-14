"""Entropic wall forces and elastic energy distribution in confined spring networks
Junkee Jeon and Yeoneung Kim

Exact graph calculations and finite box sampling at zero clearance.
All contact and edge labels in the files are zero based.
"""

from paths import GRAPHS, RESULTS as OUT
import csv
import random
import argparse
import numpy as np

N = 40
PAIRS = np.array(np.triu_indices(N, 1)).T
THRESHOLDS = np.array([1, 2, 5, 10, 20, 50, 100]) / 10000.0
MODELS = ("WS", "Gnm", "regular")
BATCHES, DRAWS = 128, 2**17
EPS = np.array([0.10, 0.15, 0.20, 0.25, 0.30])
CONTACTS = ((5, 19), (24, 26))


def save(name, fields, rows):
    OUT.mkdir(exist_ok=True)
    with (OUT / name).open("w", newline="", encoding="ascii") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(fields.split())
        w.writerows(rows)


def sample_graph(model, seed):
    import networkx as nx

    rng = random.Random(seed)
    while True:
        if model == "WS":
            g = nx.watts_strogatz_graph(N, 4, 0.15, seed=rng)
        elif model == "Gnm":
            g = nx.gnm_random_graph(N, 80, seed=rng)
        elif model == "regular":
            g = nx.random_regular_graph(4, N, seed=rng)
        else:
            raise ValueError(model)
        if nx.is_connected(g):
            return np.array(sorted(tuple(sorted(e)) for e in g.edges()))


def geometry(edges):
    assert edges.shape == (80, 2)
    b = np.eye(N)[edges[:, 0]] - np.eye(N)[edges[:, 1]]
    lap = b.T @ b
    # Ground the last node. Differences are invariant under translation.
    g = np.zeros_like(lap)
    g[:-1, :-1] = np.linalg.inv(lap[:-1, :-1])
    u, v = PAIRS.T
    potentials = g[u] - g[v]
    idx = np.arange(len(u))
    r = potentials[idx, u] - potentials[idx, v]
    shares = (potentials @ b.T) ** 2 / r[:, None]
    np.testing.assert_allclose(shares.sum(axis=1), 1.0, rtol=1e-11)
    return b, lap, g, r, shares


def compare(edges, name, seed):
    _, lap, _, r, shares = geometry(edges)
    m = shares.max(axis=1)
    adjacent = lap[tuple(PAIRS.T)] < 0
    # Generate only candidate comparisons with d <= 1 percent.
    order = np.argsort(r, kind="stable")
    a = np.arange(len(r))
    counts = np.searchsorted(r[order], r[order] * (1 + THRESHOLDS[-1]), side="right") - a - 1
    left = np.repeat(a, counts)
    right = left + 1 + np.arange(len(left)) - np.repeat(counts.cumsum() - counts, counts)
    i, j = order[left], order[right]
    d = r[j] / r[i] - 1
    q = np.maximum(m[i], m[j]) / np.minimum(m[i], m[j])
    if name == "reference":
        save(
            "contacts.csv",
            "u v R peak_share peak_i peak_j",
            [(*p, x, y, *edges[e]) for p, x, y, e in zip(PAIRS, r, m, shares.argmax(axis=1))],
        )
        save(
            "comparisons.csv",
            "u1 v1 u2 v2 d ratio",
            [(*PAIRS[k], *PAIRS[l], x, y) for k, l, x, y in zip(i, j, d, q)],
        )
        best = q[d <= 0.001].max()
        # Allow for roundoff when different contacts attain the same maximum.
        winners = np.flatnonzero((d <= 0.001) & np.isclose(q, best, atol=0, rtol=1e-12))
        assert any({tuple(PAIRS[i[k]]), tuple(PAIRS[j[k]])} == set(CONTACTS) for k in winners)
    rows = []
    for t in THRESHOLDS:
        mask = d <= t
        # A control in which neither pair consists of adjacent nodes.
        nonadj = mask & ~adjacent[i] & ~adjacent[j]
        rows.append(
            (
                name,
                seed,
                t,
                mask.sum(),
                (mask & (q >= 2)).sum(),
                np.median(q[mask]),
                q[mask].max(),
                nonadj.sum(),
                (nonadj & (q >= 2)).sum(),
            )
        )
    return rows


def ensemble(regenerate):
    reference = np.loadtxt(GRAPHS / "reference_edges.txt", dtype=int)
    rows = compare(reference, "reference", 7)
    graphs = []
    raw = None if regenerate else np.loadtxt(GRAPHS / "graphs.txt", dtype=int)
    for block, model in enumerate(MODELS, 1):
        for seed in range(block * 10000, block * 10000 + 100):
            if regenerate:
                edges = sample_graph(model, seed)
            else:
                edges = raw[raw[:, 0] == seed, 1:]
            graphs.extend((seed, i, j) for i, j in edges)
            rows.extend(compare(edges, model, seed))
    if regenerate:
        np.savetxt(OUT / "graphs.txt", graphs, fmt="%d", header="seed i j")
    save(
        "statistics.csv",
        "model seed tolerance matched doubled median_ratio max_ratio nonadj_matched nonadj_doubled",
        rows,
    )
    for name in ("reference",) + MODELS:
        for t in THRESHOLDS[[0, 3, 6]]:
            vals = np.array([r[3:] for r in rows if r[0] == name and r[2] == t])
            frac = vals[:, 1] / vals[:, 0]
            print(
                name,
                t,
                "counts",
                vals[:, :2].sum(axis=0),
                "percentiles",
                np.percentile(100 * frac, [25, 50, 75]),
                "graphs with double",
                (frac > 0).sum(),
                "median max",
                np.median(vals[:, 3]),
                "nonadj median %",
                np.median(100 * vals[:, 5] / vals[:, 4]),
                flush=True,
            )


def monte_carlo():
    edges = np.loadtxt(GRAPHS / "reference_edges.txt", dtype=int)
    b, lap, g, r, shares = geometry(edges)
    baseline = np.einsum("ij,ij->i", b @ g, b)
    # Give the grounded Gaussian zero spatial mean to obtain gamma_C.
    factor = np.zeros((N, N - 1))
    factor[:-1] = np.linalg.cholesky(g[:-1, :-1])
    factor -= factor.mean(axis=0)
    np.testing.assert_allclose(factor.T @ lap @ factor, np.eye(N - 1), atol=1e-12)
    results, estimates, per_edge = [], [], []
    for ci, (u, v) in enumerate(CONTACTS):
        index = np.flatnonzero((PAIRS == (u, v)).all(axis=1))[0]
        peak = shares[index].argmax()
        limit = [np.sqrt(np.pi / (2 * r[index])), (np.pi / 2 - 1) / r[index], shares[index, peak]]
        samples = []
        for k in range(BATCHES):
            rng = np.random.default_rng([14273, ci, k])
            # The intervals are [0,1] at u, [-1,0] at v and [-1,1] elsewhere.
            # Reuse the free draws across eps, but not across contacts or batches.
            y = factor @ rng.standard_normal((N - 1, DRAWS))
            low = np.maximum(-y[u], -1 / EPS[:, None] - y.min(axis=0))
            high = np.minimum(-y[v], 1 / EPS[:, None] - y.max(axis=0))
            weights = np.maximum(high - low, 0.0)  # exact q_epsilon / epsilon
            mass = weights.sum(axis=1)
            assert np.all(mass > 0)
            ess = mass**2 / (weights**2).sum(axis=1)
            weights /= mass[:, None]
            force_sample = lap[u] @ y
            force = weights @ force_sample
            stiffness = lap[u, u] - (weights @ (force_sample**2) - force**2)
            delta = weights @ ((b @ y) ** 2).T - baseline
            samples.append(np.column_stack((force, stiffness, delta)))
            for t, eps in enumerate(EPS):
                estimates.append(
                    (u, v, k, eps, mass[t], ess[t], force[t], stiffness[t], delta[t, peak])
                )
        samples = np.array(samples)
        avg = samples.mean(axis=0)
        err = samples.std(axis=0, ddof=1) / np.sqrt(BATCHES)
        print(f"Contact {(u,v)} with R = {r[index]:.7f} and limiting peak share {limit[2]:.7f}")
        for t, eps in enumerate(EPS):
            for e, (i, j) in enumerate(edges):
                per_edge.append((u, v, eps, i, j, shares[index, e], avg[t, e + 2], err[t, e + 2]))
            row = [u, v, eps, *edges[peak]]
            for col, pred in zip([0, 1, 2 + peak], limit):
                row.extend([pred, avg[t, col], err[t, col]])
            row.append(int(avg[t, 2:].argmax() == peak))
            results.append(row)
            print(
                f"  epsilon {eps:.2f}    F {avg[t,0]:.6f}    K {avg[t,1]:.6f}    delta {avg[t,2+peak]:.6f}",
                flush=True,
            )
    save(
        "mc.csv",
        "u v epsilon i j F_limit F F_se K_limit K K_se delta_limit delta delta_se peak_confirmed",
        results,
    )
    save("mc_batches.csv", "u v batch epsilon weight_sum ess F K delta", estimates)
    save("mc_edges.csv", "u v epsilon i j share delta delta_se", per_edge)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--generate", action="store_true", help="regenerate graphs with NetworkX")
    parser.add_argument("--only", choices=("graphs", "mc"))
    args = parser.parse_args()
    if args.only != "mc":
        ensemble(args.generate)
    if args.only != "graphs":
        monte_carlo()
