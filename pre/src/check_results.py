"""Check saved results or validate a fresh simulation against the reference data."""

import argparse
from hashlib import sha256
import json
import numpy as np
from paths import INPUT, SAVED, GRAPHS, ROOT


def verify_archive():
    """Match the source data and published figure files across line ending conventions."""
    manifest = (ROOT / "SHA256SUMS").read_text(encoding="ascii").splitlines()
    for line in manifest:
        digest, name = line.split("  ", 1)
        path = ROOT / name
        data = path.read_bytes()
        if path.suffix in {".csv", ".txt", ".json"}:
            data = data.replace(b"\r\n", b"\n")
        if sha256(data).hexdigest() != digest:
            raise ValueError(f"Archive checksum mismatch for {name}")
    print(f"Verified {len(manifest)} archived data and figure files.")


def table(name, directory=INPUT):
    return np.genfromtxt(
        directory / (name + ".csv"), names=True, delimiter=",", dtype=None, encoding="utf-8"
    )


def compare_networks():
    graphs = np.loadtxt(GRAPHS / "graphs.txt", dtype=int)
    np.testing.assert_equal(graphs.shape, (24000, 3))
    np.testing.assert_equal(np.unique(graphs[:, 0], return_counts=True)[1], np.full(300, 80))
    rows = table("statistics")
    np.testing.assert_equal(len(rows), 2107)
    ref = rows[(rows["model"] == "reference") & (rows["tolerance"] == 0.001)]
    np.testing.assert_equal(ref["matched"], [609])
    np.testing.assert_equal(ref["doubled"], [57])
    np.testing.assert_allclose(ref["max_ratio"], [3.87108679723745], atol=1e-10)
    if INPUT != SAVED:
        saved = table("statistics", SAVED)
        for key in rows.dtype.names:
            if rows[key].dtype.kind == "f":
                np.testing.assert_allclose(rows[key], saved[key], atol=1e-11)
            else:
                np.testing.assert_array_equal(rows[key], saved[key])
    for name, target in zip(("WS", "Gnm", "regular"), (10.75835, 15.25418, 0.09908)):
        subset = rows[(rows["model"] == name) & (rows["tolerance"] == 0.001)]
        np.testing.assert_equal(len(np.unique(subset["seed"])), 100)
        rate = np.median(100 * subset["doubled"] / subset["matched"])
        np.testing.assert_allclose(rate, target, atol=1e-5)
        control = np.median(100 * subset["nonadj_doubled"] / subset["nonadj_matched"])
        expected = {"WS": 10.26290, "Gnm": 5.80340, "regular": 0.10160}
        np.testing.assert_allclose(control, expected[name], atol=1e-5)
        print(f"{name} median at 0.1% tolerance = {rate:.4f}% (nonadjacent {control:.4f}%)")
    mc = table("mc")
    batches = table("mc_batches")
    edges = table("mc_edges")
    np.testing.assert_equal([len(mc), len(batches), len(edges)], [10, 1280, 800])
    for row in mc:

        def select(data):
            return data[
                (data["u"] == row["u"])
                & (data["v"] == row["v"])
                & (data["epsilon"] == row["epsilon"])
            ]

        batch, edge = select(batches), select(edges)
        np.testing.assert_equal(len(np.unique(batch["batch"])), 128)
        np.testing.assert_equal(len(edge), 80)
        best = edge[edge["delta"].argmax()]
        np.testing.assert_equal([best["i"], best["j"]], [row["i"], row["j"]])
        np.testing.assert_allclose(edge["share"].sum(), 1.0, atol=1e-11)
        for key in ("F", "K", "delta"):
            np.testing.assert_allclose(batch[key].mean(), row[key], atol=1e-11)
            se = batch[key].std(ddof=1) / np.sqrt(len(batch))
            np.testing.assert_allclose(se, row[key + "_se"], atol=1e-11)
    a, b = np.split(mc, 2)
    np.testing.assert_equal(a["v"], np.full(5, 19))
    np.testing.assert_equal(b["v"], np.full(5, 26))
    np.testing.assert_equal(a["u"], np.full(5, 5))
    np.testing.assert_equal(b["u"], np.full(5, 24))
    np.testing.assert_allclose(a["epsilon"], [0.1, 0.15, 0.2, 0.25, 0.3])
    if INPUT == SAVED:
        np.testing.assert_allclose(
            b["delta"][[0, -1]] / a["delta"][[0, -1]], [3.885, 3.741], atol=0.0005
        )
    np.testing.assert_equal(a["epsilon"], b["epsilon"])
    for key in ("F", "K", "delta"):
        val = b[key] / a[key]
        err = val * np.hypot(a[key + "_se"] / a[key], b[key + "_se"] / b[key])
        print(f"{key} ratio at noise length 0.10 = {val[0]:.5f} +/- {err[0]:.5f}")
        saved = table("mc", SAVED)
        scale = np.hypot(saved[key + "_se"], mc[key + "_se"])
        if np.any(np.abs(mc[key] - saved[key]) > 6 * scale):
            raise ValueError(f"Check simulation estimates for {key}")


def other_results():
    fixed = json.loads((INPUT / "fixed_graph_contacts.json").read_text())
    for row in fixed["family_checks"]:
        np.testing.assert_allclose(row["max_excess_share_ratio"], row["paths"] ** 2)
    for case in fixed["cases"]:
        peak = case["peak_edge_excess"]
        np.testing.assert_allclose(peak["estimate"], peak["limit"], atol=6 * peak["batch_se"])
    virial = table("virial_check")
    np.testing.assert_allclose(
        virial["volume_mean_q"], virial["wall_formula_q"], rtol=0, atol=1e-11
    )
    wall = table("wall_response")
    for key in ("force", "stiffness"):
        np.testing.assert_allclose(
            wall[key], wall["partition_derivative_" + key], rtol=0, atol=2e-7
        )
    with np.load(INPUT / "spatial.npz") as z:
        np.testing.assert_array_equal(z["edges"], np.loadtxt(GRAPHS / "reference_edges.txt"))
        np.testing.assert_allclose(z["R"].max(), 1.79216862, atol=1e-7)
        for gap in ("0.0", "1.0"):
            for kind in ("raw", "cen"):
                a = z[kind + "_mean_" + gap]
                np.testing.assert_allclose(a, a.T, atol=1e-10)
    with np.load(INPUT / "schematic.npz") as d:
        for name in ("overlap", "contact", "separated"):
            x = d[name + "_X"]
            if not np.all((x >= d[name + "_lo"] - 1e-12) & (x <= d[name + "_hi"] + 1e-12)):
                raise ValueError("Sample outside its intervals")
    summary = json.loads((INPUT / "summary.json").read_text())
    if summary["coupled_neutral_mixture_max_error"] > 1e-9:
        raise ValueError("Check the mixture quadrature")
    print("Contact shares, wall response, virial identity, spatial inputs and geometry passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--networks-only", action="store_true")
    args = parser.parse_args()
    if INPUT == SAVED:
        verify_archive()
    compare_networks()
    if not args.networks_only:
        other_results()
    print("Checked", INPUT)
