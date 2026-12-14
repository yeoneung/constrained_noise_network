"""Samples for the three confinement regimes and the spatial response, Figs. 2 and 5."""

import argparse
import networkx as nx
import numpy as np
from core import graph_data, laplacian
from samplers import contact_is, ess_fraction
from paths import RESULTS, GRAPHS

SEED = 20261029
NS = 2**17


def contact_walls(N, u, v, eps, R, z, slack=1.0):
    lo = -slack * np.ones(N)
    hi = slack * np.ones(N)
    lo[u] = eps * np.sqrt(R) * z
    hi[v] = 0.0
    return lo, hi


def exp_spatial():
    """Small-world network, all-pair raw and centered excess at z = 0 and z = 1."""
    # Use the archived edges so both graph experiments use the same realization.
    G = nx.Graph()
    G.add_nodes_from(range(40))
    G.add_edges_from(np.loadtxt(GRAPHS / "reference_edges.txt", dtype=int))
    L = laplacian(G)
    N = L.shape[0]
    C, Rm = graph_data(L)
    u, v = np.unravel_index(np.argmax(Rm), Rm.shape)
    rng = np.random.default_rng(np.random.SeedSequence(SEED).spawn(3)[2])
    eps = 0.05
    out = dict(R=Rm, u=u, v=v, edges=np.array(list(G.edges())))
    for z in [0.0, 1.0]:
        lo, hi = contact_walls(N, u, v, eps, Rm[u, v], z)
        raws, cens = [], []
        for b in range(16):
            Y, w, R, h = contact_is(L, u, v, lo, hi, eps, z, NS, rng)
            m = w @ Y
            M2 = (Y * w[:, None]).T @ Y
            raw = np.diag(M2)[:, None] + np.diag(M2)[None, :] - 2 * M2
            cov = M2 - np.outer(m, m)
            cen = np.diag(cov)[:, None] + np.diag(cov)[None, :] - 2 * cov
            raws.append(raw)
            cens.append(cen)
        raws = np.array(raws)
        cens = np.array(cens)
        out[f"raw_mean_{z}"] = raws.mean(0)
        out[f"raw_se_{z}"] = raws.std(0, ddof=1) / 4
        out[f"cen_mean_{z}"] = cens.mean(0)
        out[f"cen_se_{z}"] = cens.std(0, ddof=1) / 4
        out["h"] = h
        print("spatial z", z, flush=True)
    pos = nx.kamada_kawai_layout(G)
    out["pos"] = np.array([pos[i] for i in range(N)])
    np.savez(RESULTS / "spatial.npz", **out)


def qp_min(L, lo, hi):
    x = np.clip(np.zeros(L.shape[0]), lo, hi)
    step = 1.0 / np.linalg.eigvalsh(L).max()
    for _ in range(500000):
        xn = np.clip(x - step * (L @ x), lo, hi)
        if np.max(np.abs(xn - x)) < 1e-15:
            break
        x = xn
    return x


def full_samples(L, lo, hi, eps, Y, w, rng, k):
    idx = rng.choice(len(w), size=k, p=w)
    Ys = Y[idx]
    up = np.min(hi[None, :] - eps * Ys, axis=1)
    dn = np.max(lo[None, :] - eps * Ys, axis=1)
    m = dn + rng.random(k) * (up - dn)
    return m[:, None] + eps * Ys


def exp_schematic():
    """Stationary samples per regime on a path of N = 6 for Figure 2."""
    N = 6
    L = laplacian(nx.path_graph(N))
    C, Rm = graph_data(L)
    rng = np.random.default_rng(7)
    eps = 0.06
    u, v = 1, 4
    R = Rm[u, v]
    base_lo = np.array([-0.55, -0.05, -0.35, -0.70, -0.20, -0.60])
    base_hi = np.array([0.85, 0.75, 0.85, 0.40, 0.55, 0.65])
    cfg = {"overlap": (-0.05, 0.55), "contact": (0.25, 0.25), "separated": (0.55, -0.05)}
    out = {}
    for k, (lu, rv) in cfg.items():
        lo_, hi_ = base_lo.copy(), base_hi.copy()
        lo_[u] = lu
        hi_[v] = rv
        z = (lu - rv) / (eps * np.sqrt(R))
        Y, w, R_, h = contact_is(L, u, v, lo_, hi_, eps, z, 2**18, rng)
        out[f"{k}_X"] = full_samples(L, lo_, hi_, eps, Y, w, rng, 40)
        out[f"{k}_lo"] = lo_
        out[f"{k}_hi"] = hi_
        out[f"{k}_xstar"] = qp_min(L, lo_, hi_)
        out[f"{k}_ess"] = ess_fraction(w)
    np.savez(RESULTS / "schematic.npz", **out)
    print("Effective sample fractions", {k: float(out[f"{k}_ess"]) for k in cfg}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--schematic-only", action="store_true")
    args = parser.parse_args()
    exp_schematic()
    if not args.schematic_only:
        exp_spatial()
